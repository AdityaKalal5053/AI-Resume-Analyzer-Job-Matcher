"""Section-aware education level and field-of-study extraction."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

DegreeLevel = Literal["phd", "masters", "bachelors", "associate", "diploma", "high_school"]

DEGREE_RANK_ORDER: tuple[DegreeLevel, ...] = (
    "phd",
    "masters",
    "bachelors",
    "associate",
    "diploma",
    "high_school",
)

_FIELD_STOPWORDS = re.compile(
    r"\s*(?:[|\n,;()\[\]]|\b(?:from|at|with|gpa|cgpa|class|graduat|expected|minor|honors|cum|20\d{2}|19\d{2})\b)",
    re.IGNORECASE,
)

# Case-insensitive unambiguous degree phrases.
_GENERAL_DEGREE_PATTERNS: tuple[tuple[DegreeLevel, re.Pattern[str]], ...] = (
    (
        "phd",
        re.compile(
            r"\b(?:ph\.?\s?d\.?|doctor\s+of\s+philosophy|doctorate|d\.?\s?phil\.?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "masters",
        re.compile(
            r"\b(?:master(?:'s|s)?\s+of\s+(?:science|technology|engineering|arts|business\s+administration|"
            r"computer\s+applications|data\s+science|analytics|information\s+systems|public\s+health|"
            r"finance|education|laws)|master(?:'s|s)?\s+(?:degree|or\s+(?:ph\.?d\.?|doctorate)|/)|"
            r"m\.?\s?tech\.?|m\.?\s?sc\.?|m\.?\s?eng\.?|m\.?\s?com\.?|mba|mca|post[- ]?graduate\s+degree)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "bachelors",
        re.compile(
            r"\b(?:bachelor(?:'s|s)?\s+of\s+(?:science|technology|engineering|arts|business\s+administration|"
            r"computer\s+applications|computer\s+science|information\s+technology|commerce|fine\s+arts|"
            r"economics|education|laws)|bachelor(?:'s|s)?\s+(?:degree|or\s+master(?:'s|s)?|or\s+equivalent|/)|"
            r"b\.?\s?tech\.?|b\.?\s?sc\.?|b\.?\s?eng\.?|b\.?\s?com\.?|bba|bca|undergraduate\s+degree)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "associate",
        re.compile(
            r"\b(?:associate(?:'s|s)?\s+of\s+(?:science|arts|applied\s+science)|"
            r"associate(?:'s|s)?\s+degree|a\.?\s?a\.?\s?s\.?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "diploma",
        re.compile(
            r"\b(?:post[- ]?graduate\s+diploma|pg\s+diploma|pgdm|advanced\s+diploma|"
            r"associate\s+diploma|diploma\s+in\s+[a-z]|diploma\b(?!\s*(?:of\s+high\s+school)))",
            re.IGNORECASE,
        ),
    ),
    (
        "high_school",
        re.compile(
            r"\b(?:high\s+school\s+diploma|high\s+school|secondary\s+school|"
            r"higher\s+secondary|senior\s+secondary|matriculation|ged\b)\b",
            re.IGNORECASE,
        ),
    ),
)

# Guarded short uppercase abbreviations (must NOT match MS Office/Excel, verb "be", BA analyst, etc.).
_NON_DEGREE_MS_FOLLOW = re.compile(
    r"^\s*(?:office|excel|word|powerpoint|outlook|access|project|teams|visio|sql|azure|"
    r"windows|dynamics|sharepoint|dos|bi|fabric|copilot|exchange|server)\b",
    re.IGNORECASE,
)

_GUARDED_ABBREV_PATTERNS: tuple[tuple[DegreeLevel, re.Pattern[str]], ...] = (
    # Dotted forms are unambiguous when uppercase.
    ("masters", re.compile(r"(?<![A-Za-z])M\.S\.(?![A-Za-z])")),
    ("masters", re.compile(r"(?<![A-Za-z])M\.A\.(?![A-Za-z])")),
    ("bachelors", re.compile(r"(?<![A-Za-z])B\.E\.(?![A-Za-z])")),
    ("bachelors", re.compile(r"(?<![A-Za-z])B\.S\.(?![A-Za-z])")),
    ("bachelors", re.compile(r"(?<![A-Za-z])B\.A\.(?![A-Za-z])")),
    # Undotted MS / BE require explicit uppercase + degree context ("in <field>" or "degree").
    ("masters", re.compile(r"(?<![A-Za-z])MS(?=\s+(?:in|degree)\b)")),
    ("bachelors", re.compile(r"(?<![A-Za-z])BE(?=\s+(?:in|degree)\b)")),
    ("bachelors", re.compile(r"(?<![A-Za-z])BS(?=\s+(?:in|degree)\b)")),
    ("bachelors", re.compile(r"(?<![A-Za-z])BA(?=\s+(?:in|degree)\b)")),
    ("masters", re.compile(r"(?<![A-Za-z])MA(?=\s+(?:in|degree)\b)")),
)

_FIELD_AFTER_IN_RE = re.compile(
    r"^\s*(?:in|of)\s+(?P<field>[A-Za-z][A-Za-z0-9 &/\-]{1,60})",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class EducationRecord:
    """Single extracted degree mention with optional field of study."""

    level: DegreeLevel
    matched_surface: str
    field_of_study: str | None = None
    section: str = "education"


def _extract_field_after(text: str, end_pos: int) -> str | None:
    tail = text[end_pos : end_pos + 80]
    match = _FIELD_AFTER_IN_RE.match(tail)
    if not match:
        return None
    raw_field = match.group("field")
    cleaned = _FIELD_STOPWORDS.split(raw_field)[0].strip(" .,-–—:/")
    if len(cleaned) < 2:
        return None
    return cleaned


def _is_false_positive_diploma(text: str, start: int) -> bool:
    prefix = text[max(0, start - 20) : start].lower()
    return "high school" in prefix


def _is_false_positive_ms(text: str, end: int) -> bool:
    return bool(_NON_DEGREE_MS_FOLLOW.match(text[end : end + 24]))


def extract_education(
    text: str,
    sections: Mapping[str, str] | None = None,
) -> list[EducationRecord]:
    """Extract education records section-aware (education section first, full-text fallback)."""
    if sections and sections.get("education", "").strip():
        target_text = sections["education"]
        section_name = "education"
    else:
        target_text = text
        section_name = "full_text"

    if not target_text or not target_text.strip():
        return []

    records: list[EducationRecord] = []
    seen_keys: set[tuple[str, str | None]] = set()

    for level, pattern in (*_GENERAL_DEGREE_PATTERNS, *_GUARDED_ABBREV_PATTERNS):
        for match in pattern.finditer(target_text):
            surface = match.group(0).strip()
            if level == "diploma" and _is_false_positive_diploma(target_text, match.start()):
                continue
            if surface.upper().replace(".", "") == "MS" and _is_false_positive_ms(
                target_text, match.end()
            ):
                continue

            field_of_study = _extract_field_after(target_text, match.end())
            key = (level, field_of_study.lower() if field_of_study else None)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            records.append(
                EducationRecord(
                    level=level,
                    matched_surface=surface,
                    field_of_study=field_of_study,
                    section=section_name,
                )
            )

    rank_map = {lvl: idx for idx, lvl in enumerate(DEGREE_RANK_ORDER)}
    records.sort(key=lambda r: (rank_map[r.level], r.matched_surface.lower()))
    return records


def extract_education_levels(
    text: str,
    sections: Mapping[str, str] | None = None,
) -> list[str]:
    """Return deduplicated canonical degree levels ordered highest to lowest."""
    records = extract_education(text, sections=sections)
    found = {rec.level for rec in records}
    return [lvl for lvl in DEGREE_RANK_ORDER if lvl in found]
