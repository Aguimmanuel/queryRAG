"""Attach [n] citation markers to an answer in code, after the model answers.

Why not ask the model to write the markers? We measured it (2026-11-30, eval
q07, 6 tries per prompt): with the plain prompt Gemini answered 6/6; any
prompt that also asked for [n] markers made it refuse 2-3 times out of 6.
So the model only decides WHAT to answer (or to abstain), and this module
decides WHICH evidence each sentence came from.

How: every answer sentence is scored against every evidence chunk with two
signals, like hybrid search:

- meaning: cosine similarity of embeddings (the same local model used for
  search; chunk vectors are reused from the database, so only the short
  answer sentences are embedded and there is no extra API call);
- exact words: the share of the sentence's key words found in the chunk.
  Embeddings blur exact facts: "Within three business days." scored a
  page that never says "three business days" slightly higher than the page
  that does (eval q05).

A very short answer ("Yes.", "2019-BCFP-0001") means little on its own: it is
the answer to the question, so the question's key words count for it too.
The sentence gets the marker of the best-scoring chunk.
"""

import logging
import math
import re
from collections.abc import Callable, Sequence

logger = logging.getLogger("queryrag.attribution")

EmbedFn = Callable[[list[str]], list[list[float]]]

# Below this score a sentence gets no marker. Real answer sentences scored
# 1.0 or more against their source on the eval set (cosine 0.6-0.9 plus word
# overlap); this only filters sentences unrelated to every source.
MIN_SCORE = 0.5

# A sentence with fewer key words than this is read together with the question.
SHORT_ANSWER_WORDS = 4

# Sentence boundaries: whitespace after . ! ? or a line break. The brackets
# make re.split keep the separators, so the answer can be rebuilt exactly.
SEPARATOR = re.compile(r"((?<=[.!?])[ \t]+|\n+)")
# Where the marker goes: before the final punctuation, and before a list
# item's trailing "; or" / ", and" ("purposes; or" -> "purposes [1]; or").
MARKER_POSITION = re.compile(r"(?:[.!?;,]+|[;,]\s+(?:and|or))$")
HAS_WORDS = re.compile(r"[A-Za-z0-9]{2,}")
# Words, numbers and identifiers such as "2019-bcfp-0001" or "1005.2".
WORD = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")
# Common words that say nothing about which source a sentence came from.
STOPWORDS = frozenset(
    """
    the and for are was were that this with from have has had not but its any
    all can may must such into than then when which who what will would does
    did been being their there they them about after before under over also
    only other each your you our provided evidence according based following
    """.split()
)


def needs_marker(sentence: str) -> bool:
    """Skip empty bits and list introductions such as "They include:"."""
    text = sentence.strip()

    return bool(HAS_WORDS.search(text)) and not text.endswith(":")


def insert_marker(sentence: str, number: int) -> str:
    """ "It is free." -> "It is free [2]." (marker before the final punctuation)."""
    body = sentence.rstrip()
    trailing_space = sentence[len(body) :]
    end = MARKER_POSITION.search(body)

    if end:
        body = f"{body[: end.start()]} [{number}]{body[end.start() :]}"
    else:
        body = f"{body} [{number}]"

    return body + trailing_space


def key_words(text: str) -> set[str]:
    """Lower-cased words of 3+ characters, without common stopwords."""
    return {
        word
        for word in WORD.findall(text.lower())
        if len(word) >= 3 and word not in STOPWORDS
    }


def word_overlap(words: set[str], chunk_words: set[str]) -> float:
    """Share of ``words`` that appear in the chunk (0.0-1.0)."""
    return len(words & chunk_words) / len(words) if words else 0.0


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norms = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))

    return dot / norms if norms else 0.0


def attribute_citations(
    answer: str,
    question: str,
    evidence_texts: Sequence[str],
    evidence_vectors: Sequence[Sequence[float]],
    embed: EmbedFn,
    min_score: float = MIN_SCORE,
) -> tuple[str, list[int]]:
    """Add [n] markers to ``answer``.

    ``evidence_texts`` and ``evidence_vectors`` describe the same chunks, in
    search order (nearest first). Returns the marked answer and the cited
    evidence positions (0-based), in the order they first appear. The first
    source cited becomes [1], the next new one [2], and so on.
    """
    if not evidence_texts:
        return answer, []

    parts = SEPARATOR.split(answer)  # even indexes: text, odd: separators
    slots = [i for i in range(0, len(parts), 2) if needs_marker(parts[i])]
    chunk_words = [key_words(text) for text in evidence_texts]
    question_words = key_words(question)
    cited: list[int] = []

    # One embedding call for all sentences; evidence vectors are reused.
    sentence_vectors = embed([parts[i].strip() for i in slots]) if slots else []

    for slot, sentence_vector in zip(slots, sentence_vectors, strict=True):
        words = key_words(parts[slot])

        if len(words) < SHORT_ANSWER_WORDS:
            words |= question_words

        scores = [
            cosine_similarity(sentence_vector, vector) + word_overlap(words, chunk)
            for vector, chunk in zip(evidence_vectors, chunk_words, strict=True)
        ]
        best = max(range(len(scores)), key=scores.__getitem__)

        if scores[best] < min_score:
            continue

        if best not in cited:
            cited.append(best)

        parts[slot] = insert_marker(parts[slot], cited.index(best) + 1)

    if not cited:
        # No sentence scored well. Cite the search's top result for the
        # question rather than nothing, and log it so it can be tracked.
        logger.info("No answer sentence matched the evidence; citing the top result")

        return insert_marker(answer, 1), [0]

    return "".join(parts), cited
