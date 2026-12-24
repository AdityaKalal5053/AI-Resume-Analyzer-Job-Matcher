"""Text normalization and cleaning utilities for parsed resume text."""

from __future__ import annotations

import re
import unicodedata

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
_BULLET_LINE_RE = re.compile(r"^[\s]*[•▪◦●▸►◆■‣∙–—*]\s+")
_DEHYPHEN_RE = re.compile(r"([A-Za-z]{2,})-\n([a-z]{2,})")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_BLANK_RE = re.compile(r"\n{3,}")


def clean_resume_text(raw_text: str) -> str:
    """Normalize extracted resume text while preserving meaningful line structure.

    Operations:
    - Unicode NFKC normalization and removal of zero-width control chars.
    - Consistent newlines, smart quote/dash simplification, and bullet markers.
    - Careful de-hyphenation of wrapped lowercase word breaks across line endings.
    - Redundant horizontal whitespace and blank-line collapsing.
    """
    if not raw_text:
        return ""

    text = unicodedata.normalize("NFKC", raw_text)
    text = _ZERO_WIDTH_RE.sub("", text)
    text = text.replace("\u00a0", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Normalize common typographic quotes and dashes
    text = text.translate(
        str.maketrans(
            {
                "\u2018": "'",
                "\u2019": "'",
                "\u201c": '"',
                "\u201d": '"',
                "\u2013": "-",
                "\u2014": "-",
            }
        )
    )

    # Rejoin words broken across lines with a trailing hyphen (e.g., "devel-\nopment")
    text = _DEHYPHEN_RE.sub(r"\1\2", text)

    cleaned_lines: list[str] = []
    for line in text.split("\n"):
        if _BULLET_LINE_RE.match(line):
            line = _BULLET_LINE_RE.sub("- ", line)
        line = _MULTI_SPACE_RE.sub(" ", line).strip()
        cleaned_lines.append(line)

    result = "\n".join(cleaned_lines)
    result = _MULTI_BLANK_RE.sub("\n\n", result)
    return result.strip()
