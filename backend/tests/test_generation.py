from dataclasses import replace
from uuid import uuid4

from queryrag.generation import (
    ABSTAIN_TOKEN,
    INSUFFICIENT_EVIDENCE_MESSAGE,
    Evidence,
    build_grounded_prompt,
    filter_relevant_evidence,
    generate_grounded_answer,
)


def same_vector(texts: list[str]) -> list[list[float]]:
    """Fake embedder: every text matches every other text perfectly."""
    return [[1.0, 0.0] for _ in texts]


class FakeGenerator:
    def __init__(self, reply: str = "QueryRAG preserves page provenance.") -> None:
        self.reply = reply
        self.received_prompt = ""

    def generate(self, prompt: str) -> str:
        self.received_prompt = prompt
        return self.reply


def test_generation_returns_grounded_answer_with_citation() -> None:
    generator = FakeGenerator()
    document_id = str(uuid4())

    evidence = [
        Evidence(
            document_id=document_id,
            filename="sample.pdf",
            page_number=1,
            chunk_index=0,
            text=(
                "The system preserves document and page provenance "
                "so users can inspect the evidence."
            ),
            distance=0.19,
        )
    ]

    response = generate_grounded_answer(
        "What does QueryRAG preserve?",
        evidence,
        generator,
        same_vector,
    )

    assert response.grounded is True
    assert response.insufficient_evidence is False
    assert response.answer == "QueryRAG preserves page provenance [1]."
    assert len(response.citations) == 1
    assert response.citations[0].number == 1
    assert response.citations[0].filename == "sample.pdf"
    assert response.citations[0].page_number == 1
    assert "What does QueryRAG preserve?" in generator.received_prompt


def test_generation_refuses_to_invent_without_evidence() -> None:
    generator = FakeGenerator()

    response = generate_grounded_answer(
        "What is the weather on Mars today?",
        [],
        generator,
        same_vector,
    )

    assert response.grounded is False
    assert response.insufficient_evidence is True
    assert response.citations == []
    assert "insufficient evidence" in response.answer.lower()


def make_evidence(distance: float) -> Evidence:
    return Evidence(
        document_id=str(uuid4()),
        filename="sample.pdf",
        page_number=1,
        chunk_index=0,
        text="Some evidence.",
        distance=distance,
    )


def test_filter_keeps_only_evidence_within_max_distance() -> None:
    evidence = [make_evidence(0.2), make_evidence(0.5), make_evidence(0.7)]

    relevant = filter_relevant_evidence(evidence, max_distance=0.5)

    assert [item.distance for item in relevant] == [0.2, 0.5]


class AbstainingGenerator:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls = 0

    def generate(self, prompt: str) -> str:
        self.calls += 1
        return self.reply


def test_model_abstention_sets_insufficient_evidence_flags() -> None:
    generator = AbstainingGenerator(ABSTAIN_TOKEN)

    response = generate_grounded_answer(
        "What is the maximum liability?",
        [make_evidence(0.3)],
        generator,
        same_vector,
    )

    assert generator.calls == 1
    assert response.grounded is False
    assert response.insufficient_evidence is True
    assert response.citations == []
    assert response.answer == INSUFFICIENT_EVIDENCE_MESSAGE


def test_abstention_token_is_detected_inside_a_longer_reply() -> None:
    generator = AbstainingGenerator("insufficient_evidence.")

    response = generate_grounded_answer(
        "What fees apply?",
        [make_evidence(0.3)],
        generator,
        same_vector,
    )

    assert response.insufficient_evidence is True


def test_prompt_forbids_outside_knowledge_and_names_the_token() -> None:
    prompt = build_grounded_prompt("Question?", [make_evidence(0.2)])

    assert "outside knowledge" in prompt
    assert ABSTAIN_TOKEN in prompt


def test_prompt_prefers_direct_concise_answers_without_repeated_lists() -> None:
    prompt = build_grounded_prompt("Question?", [make_evidence(0.2)])

    assert "Start with the answer" in prompt
    assert "do not repeat the question" in prompt
    assert "Use bullets only when the question" in prompt
    assert "simple Markdown formatting" in prompt


# --- Citations attached in code -----------------------------------------------


def make_page(page_number: int) -> Evidence:
    return Evidence(
        document_id=str(uuid4()),
        filename="sample.pdf",
        page_number=page_number,
        chunk_index=0,
        text=f"Evidence from page {page_number}.",
        distance=0.2,
    )


THREE_PAGES = [make_page(4), make_page(8), make_page(13)]


def page_embed(texts: list[str]) -> list[list[float]]:
    """Fake embedder: a text matches the evidence whose page number it mentions."""
    return [[float(str(page) in t) for page in (4, 8, 13)] + [0.01] for t in texts]


def test_prompt_does_not_ask_the_model_for_markers() -> None:
    # Measured: asking for [n] made the model refuse answerable questions.
    prompt = build_grounded_prompt("Question?", THREE_PAGES)

    assert "square brackets" not in prompt
    assert "Source: sample.pdf, page 4" in prompt


def test_answer_gets_markers_and_only_cited_sources_are_returned() -> None:
    generator = FakeGenerator("Page 13 says 60 days. Page 4 lists the fees.")

    response = generate_grounded_answer("Q?", THREE_PAGES, generator, page_embed)

    assert response.answer == "Page 13 says 60 days [1]. Page 4 lists the fees [2]."
    assert [(c.number, c.page_number) for c in response.citations] == [(1, 13), (2, 4)]


def test_stored_chunk_vectors_are_reused_and_only_sentences_are_embedded() -> None:
    embedded: list[str] = []

    def recording_embed(texts: list[str]) -> list[list[float]]:
        embedded.extend(texts)
        return page_embed(texts)

    stored = [
        replace(page, embedding=tuple(page_embed([page.text])[0]))
        for page in THREE_PAGES
    ]
    generator = FakeGenerator("Page 8 has it.")

    response = generate_grounded_answer("Q?", stored, generator, recording_embed)

    assert embedded == ["Page 8 has it."]
    assert [c.page_number for c in response.citations] == [8]


def test_no_matching_sentence_cites_the_top_search_result() -> None:
    # Stored vectors point away from the answer, and no words are shared.
    unrelated = [replace(page, embedding=(0.0, 1.0)) for page in THREE_PAGES]
    generator = FakeGenerator("Report within 60 days.")

    response = generate_grounded_answer("Q?", unrelated, generator, same_vector)

    assert response.answer == "Report within 60 days [1]."
    assert [(c.number, c.page_number) for c in response.citations] == [(1, 4)]
    assert response.grounded is True
