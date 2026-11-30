from uuid import uuid4

from queryrag.generation import (
    ABSTAIN_TOKEN,
    INSUFFICIENT_EVIDENCE_MESSAGE,
    Evidence,
    build_grounded_prompt,
    filter_relevant_evidence,
    generate_grounded_answer,
    normalize_citation_markers,
)


class FakeGenerator:
    def __init__(self, reply: str = "QueryRAG preserves page provenance [1].") -> None:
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
    )

    assert response.insufficient_evidence is True


def test_prompt_forbids_outside_knowledge_and_names_the_token() -> None:
    prompt = build_grounded_prompt("Question?", [make_evidence(0.2)])

    assert "outside knowledge" in prompt
    assert ABSTAIN_TOKEN in prompt


# --- Numbered citations [n] ----------------------------------------------------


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


def test_prompt_numbers_the_evidence_and_asks_for_markers() -> None:
    prompt = build_grounded_prompt("Question?", THREE_PAGES)

    assert "[1] Source: sample.pdf, page 4" in prompt
    assert "[3] Source: sample.pdf, page 13" in prompt
    assert "square brackets" in prompt


def test_only_cited_evidence_is_returned_with_its_number() -> None:
    generator = FakeGenerator("Report within 60 days [3]. Fees vary [1].")

    response = generate_grounded_answer("Q?", THREE_PAGES, generator)

    assert [(c.number, c.page_number) for c in response.citations] == [(1, 4), (3, 13)]


def test_no_markers_falls_back_to_all_evidence() -> None:
    generator = FakeGenerator("Report within 60 days.")

    response = generate_grounded_answer("Q?", THREE_PAGES, generator)

    assert [c.number for c in response.citations] == [1, 2, 3]
    assert response.grounded is True


def test_list_markers_are_split() -> None:
    assert normalize_citation_markers("Yes [1, 3].", 3) == ("Yes [1][3].", [1, 3])


def test_markers_for_missing_evidence_are_removed() -> None:
    assert normalize_citation_markers("Yes [2]. No [7].", 3) == ("Yes [2]. No.", [2])


def test_mixed_list_keeps_only_valid_numbers() -> None:
    assert normalize_citation_markers("Yes [0, 2, 9].", 3) == ("Yes [2].", [2])


def test_repeated_markers_are_cited_once() -> None:
    assert normalize_citation_markers("A [2]. B [2][1].", 3) == (
        "A [2]. B [2][1].",
        [1, 2],
    )


def test_text_without_markers_is_unchanged() -> None:
    answer = "Section 1005.2(i) defines it."

    assert normalize_citation_markers(answer, 3) == (answer, [])
