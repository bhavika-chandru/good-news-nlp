"""Clickbait and informativeness checks for rewritten headlines (used in rewriter v2 and the demo)."""

from __future__ import annotations

import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
TEMPLATES = re.compile(
    r"won'?t believe|can'?t believe|you won'?t|will (shock|stun|amaze|blow|leave|make) you|"
    r"leave you (speechless|stunned)|find out|what happen(s|ed) (next|when)|must[- ]read|watch now|"
    r"you need to (see|watch|know)|(read|click) (this|here|now)|this is why|the reason (will|is)|"
    r"(will|could) change (your|everything)|forever\b|click to|see what|"
    r"you('ll| will| might| may) be (surprised|inspired|amazed|shocked|moved)|you might click", re.I)
EXTRA_STOP = {"just", "really", "new", "like", "make", "makes", "know", "need", "want", "will", "things",
              "thing", "people", "time", "today", "here", "reader", "readers", "story", "video", "watch"}


def content_words(text: object) -> set[str]:
    """Meaningful words (4+ letters or numbers, no stop words), lower-cased, curly quotes normalised."""
    toks = re.findall(r"[a-z0-9']+", str(text).lower().replace("’", "'"))
    return {t.strip("'") for t in toks if (len(t) >= 4 or t.isdigit())
            and t not in ENGLISH_STOP_WORDS and t not in EXTRA_STOP}


def overlap(headline: str, story: str, original: str) -> tuple[int, int]:
    """(shared, total): content words of the headline that also appear in the story or original, and all of them."""
    h = content_words(headline)
    return len(h & (content_words(story) | content_words(original))), len(h)


def you_count(h: str) -> int:
    """How often the headline addresses the reader (you, your, you're, you'll)."""
    return len(re.findall(r"\byou(r|'re|'ll)?\b", str(h).lower().replace("’", "'")))


def is_template(h: str) -> bool:
    """True if the headline contains a known clickbait template phrase."""
    return bool(TEMPLATES.search(str(h).replace("’", "'")))


def informative(h: str, story: str, original: str, min_shared: int = 2) -> bool:
    """Rewriter v2 filter: shares >= min_shared content words, no template, at most one "you"."""
    shared, _ = overlap(h, story, original)
    return shared >= min_shared and not is_template(h) and you_count(h) <= 1
