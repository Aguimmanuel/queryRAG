from queryrag.ingestion.cleaning import clean_page_text


def test_underline_tags_are_removed_and_words_kept() -> None:
    assert clean_page_text("See <u>Electronic Fund Transfers</u> FAQs") == (
        "See Electronic Fund Transfers FAQs"
    )


def test_identifier_split_by_a_line_break_is_rejoined() -> None:
    # The real page 14 text of the CFPB FAQ (eval question q07).
    assert clean_page_text("in 2019- <u>BCFP-0001, the Bureau found") == (
        "in 2019-BCFP-0001, the Bureau found"
    )


def test_identifier_split_across_lines_is_rejoined() -> None:
    assert clean_page_text("case 2019-\nBCFP-0001") == "case 2019-BCFP-0001"


def test_footnote_markers_are_removed() -> None:
    assert clean_page_text("Transfers FAQs<sup>1</sup> The questions") == (
        "Transfers FAQs The questions"
    )


def test_lowercase_hyphen_phrases_are_left_alone() -> None:
    text = "pre- and post-dated transfers"

    assert clean_page_text(text) == text


def test_markdown_lists_and_bold_are_left_alone() -> None:
    text = "**Answer:** Yes.\n- First item\n- Second item"

    assert clean_page_text(text) == text
