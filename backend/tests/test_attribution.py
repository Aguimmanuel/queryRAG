"""Unit tests for attaching [n] markers in code.

Fake embedders keep similarity predictable, so no model is downloaded.
"""

from queryrag.attribution import (
    attribute_citations,
    insert_marker,
    key_words,
    needs_marker,
    word_overlap,
)

KEYWORDS = ["fee", "days", "pin", "merchant"]


def keyword_embed(texts: list[str]) -> list[list[float]]:
    """Meaning = keyword counts. The last 0.01 keeps every vector non-zero."""
    return [[t.lower().count(k) for k in KEYWORDS] + [0.01] for t in texts]


def flat_embed(texts: list[str]) -> list[list[float]]:
    """Every text means the same, so only the exact words decide."""
    return [[1.0, 0.0] for _ in texts]


EVIDENCE = [
    "A fee may be charged for each transfer. The fee must be disclosed.",
    "You have 60 days to report the error. Days count from the statement.",
    "Writing your PIN on the card is not negligence under the rule.",
]


def attribute(
    answer: str, question: str = "Q?", evidence: list[str] = EVIDENCE, embed=None
) -> tuple[str, list[int]]:
    embed = embed or keyword_embed
    return attribute_citations(answer, question, evidence, embed(evidence), embed)


def test_each_sentence_gets_the_marker_of_its_source() -> None:
    answer, cited = attribute("You have 60 days to report. A fee may apply.")

    assert answer == "You have 60 days to report [1]. A fee may apply [2]."
    # [1] is evidence position 1 (days), [2] is position 0 (fee).
    assert cited == [1, 0]


def test_same_source_twice_keeps_the_same_number() -> None:
    answer, cited = attribute("The fee is shown. The fee is fixed.")

    assert answer == "The fee is shown [1]. The fee is fixed [1]."
    assert cited == [0]


def test_exact_words_pick_the_source_that_states_the_fact() -> None:
    # Like eval q05: only one source says "three business days".
    evidence = [
        "Report the error within 60 days of the statement.",
        "Report the results within three business days after the investigation.",
    ]

    answer, cited = attribute(
        "Within three business days.", evidence=evidence, embed=flat_embed
    )

    assert answer == "Within three business days [1]."
    assert cited == [1]


def test_short_answer_is_read_with_the_question() -> None:
    # Like eval q07: both sources mention the case, only one is about the question.
    evidence = [
        "Slow investigations were cited in 2019-BCFP-0001.",
        "In 2019-BCFP-0001 requiring a merchant contact first was a violation.",
    ]

    answer, cited = attribute(
        "2019-BCFP-0001",
        question="Which case found requiring merchant contact a violation?",
        evidence=evidence,
        embed=flat_embed,
    )

    assert answer == "2019-BCFP-0001 [1]"
    assert cited == [1]


def test_sentence_unrelated_to_every_source_gets_no_marker() -> None:
    answer, cited = attribute("Yes. A fee applies.")

    assert answer == "Yes. A fee applies [1]."
    assert cited == [0]


def test_nothing_matching_cites_the_top_search_result() -> None:
    assert attribute("Nothing related.") == ("Nothing related [1].", [0])


def test_list_items_get_markers_and_the_intro_does_not() -> None:
    answer, _ = attribute("These apply:\n- A fee; or\n- A PIN rule.")

    assert answer == "These apply:\n- A fee [1]; or\n- A PIN rule [2]."


def test_identifiers_with_dots_are_not_split() -> None:
    answer, _ = attribute("Section 1005.2(i) sets the fee.")

    assert answer == "Section 1005.2(i) sets the fee [1]."


def test_no_evidence_leaves_the_answer_unchanged() -> None:
    assert attribute_citations("A fee.", "Q?", [], [], keyword_embed) == (
        "A fee.",
        [],
    )


def test_marker_goes_before_the_final_punctuation() -> None:
    assert insert_marker("Is it free?", 2) == "Is it free [2]?"
    assert insert_marker("No full stop", 1) == "No full stop [1]"
    assert insert_marker("Done.  ", 3) == "Done [3].  "
    assert insert_marker("- A balance inquiry;", 1) == "- A balance inquiry [1];"
    assert insert_marker("- Tax records; or", 1) == "- Tax records [1]; or"


def test_needs_marker_skips_list_intros_and_empty_bits() -> None:
    assert needs_marker("They include:") is False
    assert needs_marker(" - ") is False
    assert needs_marker("A fee applies.") is True


def test_key_words_keep_identifiers_and_drop_common_words() -> None:
    assert key_words("The Bureau cited 2019-BCFP-0001 under 1005.2(i).") == {
        "bureau",
        "cited",
        "2019-bcfp-0001",
        "1005.2",
    }
    assert word_overlap({"fee", "days"}, {"fee", "card"}) == 0.5
    assert word_overlap(set(), {"fee"}) == 0.0
