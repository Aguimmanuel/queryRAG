"""Remove PDF-to-Markdown noise from page text before it is chunked.

pymupdf4llm keeps some visual formatting as HTML tags. The model then sees
``2019- <u>BCFP-0001`` instead of ``2019-BCFP-0001``: an underline tag plus an
identifier split where the PDF broke the line. That made the model unsure the
identifier was there at all (eval q07, 2026-11-30).

The rules are deliberately narrow, so normal text is never changed.
"""

import re

# Footnote markers such as "FAQs<sup>1</sup>": the number means nothing alone.
FOOTNOTE_MARK = re.compile(r"<sup>[^<]{0,6}</sup>")

# Visual-only tags. The words inside them are kept.
INLINE_TAG = re.compile(r"</?(?:u|b|i|em|strong|sub|sup)>")

# "2019- BCFP-0001" -> "2019-BCFP-0001". Only between capitals or digits, so a
# phrase like "pre- and post-dated" is left alone.
SPLIT_IDENTIFIER = re.compile(r"(?<=[A-Z0-9])-\s+(?=[A-Z0-9])")


def clean_page_text(text: str) -> str:
    text = FOOTNOTE_MARK.sub("", text)
    text = INLINE_TAG.sub("", text)  # before the next rule: "2019- <u>BCFP"
    return SPLIT_IDENTIFIER.sub("-", text)
