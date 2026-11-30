import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from queryrag.schemas import AnswerResponse, Citation

INSUFFICIENT_EVIDENCE_MESSAGE = (
    "Insufficient evidence in the indexed documents to answer that."
)
ABSTAIN_TOKEN = "INSUFFICIENT_EVIDENCE"

# A citation marker: [2], or a list such as [1, 3], with any space before it.
CITATION_MARKER = re.compile(r"(\s*)\[(\d+(?:\s*,\s*\d+)*)\]")

logger = logging.getLogger("queryrag.generation")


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


def filter_relevant_evidence(
    evidence: Sequence[Evidence],
    max_distance: float,
) -> list[Evidence]:
    return [item for item in evidence if item.distance <= max_distance]


def build_grounded_prompt(
    query: str,
    evidence: Sequence[Evidence],
) -> str:
    # Number the evidence from 1, so the model can point at it with [n].
    context = "\n\n".join(
        f"[{number}] Source: {item.filename}, page {item.page_number}\n{item.text}"
        for number, item in enumerate(evidence, start=1)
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
- After each sentence that uses the evidence, cite it with the evidence
  number in square brackets, for example [1] or [1][3]. Cite only the
  numbers shown below.

User question:
{query}

Evidence:
{context}
"""


def normalize_citation_markers(
    answer: str, evidence_count: int
) -> tuple[str, list[int]]:
    """Clean the model's [n] markers and return the numbers it really cited.

    - "[1, 3]" becomes "[1][3]", so the frontend handles one simple format.
    - Numbers that don't exist (e.g. [7] with 5 pieces of evidence) are
      removed, so the answer never links to a source that isn't there.

    Returns the cleaned answer and the cited numbers, sorted and unique.
    """
    cited: set[int] = set()

    def replace(match: re.Match[str]) -> str:
        space, numbers = match.group(1), match.group(2)
        valid = [
            number
            for number in (int(part) for part in numbers.split(","))
            if 1 <= number <= evidence_count
        ]
        cited.update(valid)

        if not valid:
            return ""  # drop the marker and the space before it

        # Keep at most one space before the marker ("text [1]", not "text  [1]").
        return (" " if space else "") + "".join(f"[{number}]" for number in valid)

    cleaned = CITATION_MARKER.sub(replace, answer).strip()

    return cleaned, sorted(cited)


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
) -> AnswerResponse:
    if not evidence:
        return insufficient_evidence_response(query)

    prompt = build_grounded_prompt(query, evidence)
    answer = generator.generate(prompt)

    if is_abstention_reply(answer):
        return insufficient_evidence_response(query)

    answer, cited_numbers = normalize_citation_markers(answer, len(evidence))

    if not cited_numbers:
        # The model answered but forgot the markers. Show every source it was
        # given rather than none, and log it so the eval can catch a trend.
        logger.warning("Answer has no valid [n] citation markers")
        cited_numbers = list(range(1, len(evidence) + 1))

    # Only the evidence the answer points at; "number" matches its [n] marker.
    citations = [
        Citation(
            number=number,
            document_id=evidence[number - 1].document_id,
            filename=evidence[number - 1].filename,
            page_number=evidence[number - 1].page_number,
            chunk_index=evidence[number - 1].chunk_index,
            distance=evidence[number - 1].distance,
            text=evidence[number - 1].text,
        )
        for number in cited_numbers
    ]

    return AnswerResponse(
        query=query,
        answer=answer,
        citations=citations,
        grounded=True,
        insufficient_evidence=False,
    )
