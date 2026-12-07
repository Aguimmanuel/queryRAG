from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from queryrag.attribution import EmbedFn, attribute_citations
from queryrag.schemas import AnswerResponse, Citation

INSUFFICIENT_EVIDENCE_MESSAGE = (
    "Insufficient evidence in the indexed documents to answer that."
)
ABSTAIN_TOKEN = "INSUFFICIENT_EVIDENCE"


class GenerationProviderError(RuntimeError):
    """Raised when an external text-generation provider fails."""


class ProviderRateLimitError(GenerationProviderError):
    """The provider kept answering "too many requests" (HTTP 429), even after retries.

    V0 shares one free-tier API key between all visitors, so this is expected
    under load. The API turns it into a friendly "wait a minute" message.
    """


class TextGenerator(Protocol):
    def generate(self, prompt: str) -> str: ...


@dataclass(frozen=True)
class Evidence:
    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    text: str
    distance: float
    # The chunk's stored embedding, reused to attach citations. None when the
    # evidence did not come from the database (then the text is embedded).
    embedding: tuple[float, ...] | None = None


def filter_relevant_evidence(
    evidence: Sequence[Evidence],
    max_distance: float,
) -> list[Evidence]:
    return [item for item in evidence if item.distance <= max_distance]


def build_grounded_prompt(
    query: str,
    evidence: Sequence[Evidence],
) -> str:
    # No [n] instructions here on purpose: asking the model for markers made it
    # refuse answerable questions. queryrag.attribution adds them afterwards.
    context = "\n\n".join(
        (f"Source: {item.filename}, page {item.page_number}\nEvidence: {item.text}")
        for item in evidence
    )

    return f"""You answer questions using only the evidence below.

Rules:
- Use only facts that are stated in the evidence.
- The evidence may use different words than the question. If it contains
  the information needed to answer, answer the question.
- Do not use outside knowledge, even if you know the answer.
- If the evidence does not contain the information needed to answer,
  reply with exactly {ABSTAIN_TOKEN} and nothing else.
- Do not invent facts.
- Start with the answer; avoid filler openings such as "Based on the provided evidence."
- Be concise: include only details needed to answer, and do not repeat the question
  or restate the same point in a second list or summary.
- Use a short paragraph for a simple question. Use bullets only when the question
  asks for several distinct items or steps; do not repeat the list in prose.
- Use simple Markdown formatting only when it improves clarity. Avoid headings for
  a one-sentence answer.

User question:
{query}

Evidence:
{context}
"""


def is_abstention_reply(answer: str) -> bool:
    return ABSTAIN_TOKEN in answer.upper()


def insufficient_evidence_response(query: str) -> AnswerResponse:
    return AnswerResponse(
        query=query,
        answer=INSUFFICIENT_EVIDENCE_MESSAGE,
        citations=[],
        grounded=False,
        insufficient_evidence=True,
    )


def generate_grounded_answer(
    query: str,
    evidence: Sequence[Evidence],
    generator: TextGenerator,
    embed: EmbedFn,
) -> AnswerResponse:
    """Ask the model, then attach [n] citations to its answer in code.

    ``embed`` is the embedding function used to match answer sentences to
    evidence (the app passes ``embed_texts``; tests pass a fake).
    """
    if not evidence:
        return insufficient_evidence_response(query)

    prompt = build_grounded_prompt(query, evidence)
    answer = generator.generate(prompt)

    if is_abstention_reply(answer):
        return insufficient_evidence_response(query)

    stored = [e.embedding for e in evidence if e.embedding is not None]
    evidence_vectors: Sequence[Sequence[float]] = (
        stored if len(stored) == len(evidence) else embed([e.text for e in evidence])
    )
    answer, cited = attribute_citations(
        answer, query, [e.text for e in evidence], evidence_vectors, embed
    )

    # Only the evidence the answer points at; "number" matches its [n] marker.
    citations = [
        Citation(
            number=number,
            document_id=evidence[position].document_id,
            filename=evidence[position].filename,
            page_number=evidence[position].page_number,
            chunk_index=evidence[position].chunk_index,
            distance=evidence[position].distance,
            text=evidence[position].text,
        )
        for number, position in enumerate(cited, start=1)
    ]

    return AnswerResponse(
        query=query,
        answer=answer,
        citations=citations,
        grounded=True,
        insufficient_evidence=False,
    )
