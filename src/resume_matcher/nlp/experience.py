"""Section-aware experience extraction with date-range interval merging."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from typing import Literal

_MONTH_LOOKUP: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

_MONTH_PATTERN = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
_PRESENT_PATTERN = r"(?:present|current|currently|till\s+date|to\s+date|now|ongoing)"
_SEP_PATTERN = r"(?:\s*(?:[-–—]|to|until|through)\s*)"

_TOKEN_PATTERN = (
    rf"(?:"
    rf"{_MONTH_PATTERN}\.?\s*,?\s*(?:19|20)\d{{2}}|"
    rf"(?:0?[1-9]|1[0-2])\s*/\s*(?:19|20)\d{{2}}|"
    rf"(?:19|20)\d{{2}}-(?:0?[1-9]|1[0-2])|"
    rf"(?:19|20)\d{{2}}"
    rf")"
)

_RANGE_START_RE = re.compile(
    rf"(?<!\d)(?P<start>{_TOKEN_PATTERN})"
    rf"{_SEP_PATTERN}"
    rf"(?P<end>{_PRESENT_PATTERN}|{_TOKEN_PATTERN})(?!\d)",
    re.IGNORECASE,
)

_EXPLICIT_CLAIM_RE = re.compile(
    r"(?<!\d)(?P<years>\d{1,2}(?:\.\d{1,2})?)\s*\+?\s*(?:years?|yrs?)\s*"
    r"(?:of\s+)?(?:[a-z]+\s+){0,3}?(?:experience|exp)\b",
    re.IGNORECASE,
)

_FRESHER_RE = re.compile(
    r"\b(?:0\s+years?\s+(?:of\s+)?(?:full[- ]time|professional|work)?\s*experience|"
    r"no\s+prior\s+experience|entry[- ]level\s+fresher)\b",
    re.IGNORECASE,
)

_JD_MIN_EXP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:experience\s+required|required\s+experience|minimum\s+experience|min\.?\s+experience)"
        r"\s*[:\-]?\s*(?P<min>\d{1,2}(?:\.\d+)?)(?:\s*(?:[-–—]|to)\s*\d{1,2}(?:\.\d+)?)?\s*\+?\s*(?:years?|yrs?)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:minimum(?:\s+of)?|at\s+least|min\.?)\s*(?P<min>\d{1,2}(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?<!\d)(?P<min>\d{1,2}(?:\.\d+)?)\s*(?:[-–—]|to)\s*\d{1,2}(?:\.\d+)?\s*(?:years?|yrs?)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?<!\d)(?P<min>\d{1,2}(?:\.\d+)?)\s*\+\s*(?:years?|yrs?)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?<!\d)(?P<min>\d{1,2}(?:\.\d+)?)\s*(?:years?|yrs?)\s*(?:of\s+)?(?:[a-z]+\s+){0,3}?experience",
        re.IGNORECASE,
    ),
)

_MIN_VALID_YEAR = 1950


@dataclass(frozen=True)
class ExperienceInterval:
    """Inclusive month-index interval representing a parsed employment span."""

    start_year: int
    start_month: int
    end_year: int
    end_month: int
    raw_text: str

    @property
    def start_index(self) -> int:
        return self.start_year * 12 + (self.start_month - 1)

    @property
    def end_index(self) -> int:
        return self.end_year * 12 + (self.end_month - 1)


@dataclass(frozen=True)
class ExperienceEstimate:
    """Structured output of resume experience estimation."""

    years: float | None
    months: int | None
    source: Literal["date_ranges", "explicit_claim", "none"]
    intervals: tuple[ExperienceInterval, ...] = ()
    merged_intervals: tuple[tuple[int, int], ...] = ()
    reference_date: date | None = None


def _parse_endpoint(raw: str, *, is_end: bool, ref_date: date) -> tuple[int, int, bool] | None:
    """Parse a date token returning (year, month, is_year_only)."""
    cleaned = raw.strip().lower()
    if not cleaned:
        return None

    if is_end and re.fullmatch(_PRESENT_PATTERN, cleaned, re.IGNORECASE):
        return ref_date.year, ref_date.month, False

    m_mon = re.fullmatch(
        rf"(?P<mon>{_MONTH_PATTERN})\.?\s*,?\s*(?P<yr>(?:19|20)\d{{2}})",
        cleaned,
        re.IGNORECASE,
    )
    if m_mon:
        month = _MONTH_LOOKUP[m_mon.group("mon").lower()]
        year = int(m_mon.group("yr"))
        return year, month, False

    m_num = re.fullmatch(r"(?P<mo>0?[1-9]|1[0-2])\s*/\s*(?P<yr>(?:19|20)\d{2})", cleaned)
    if m_num:
        return int(m_num.group("yr")), int(m_num.group("mo")), False

    m_iso = re.fullmatch(r"(?P<yr>(?:19|20)\d{2})-(?P<mo>0?[1-9]|1[0-2])", cleaned)
    if m_iso:
        return int(m_iso.group("yr")), int(m_iso.group("mo")), False

    m_yr = re.fullmatch(r"(?P<yr>(?:19|20)\d{2})", cleaned)
    if m_yr:
        return int(m_yr.group("yr")), 1, True

    return None


def parse_experience_intervals(
    experience_text: str,
    *,
    reference_date: date | None = None,
) -> list[ExperienceInterval]:
    """Parse employment date ranges from an experience section string."""
    if not experience_text or not experience_text.strip():
        return []

    ref = reference_date if reference_date is not None else date.today()
    max_year = ref.year + 1
    intervals: list[ExperienceInterval] = []

    for match in _RANGE_START_RE.finditer(experience_text):
        start_tok = _parse_endpoint(match.group("start"), is_end=False, ref_date=ref)
        end_tok = _parse_endpoint(match.group("end"), is_end=True, ref_date=ref)
        if start_tok is None or end_tok is None:
            continue

        s_year, s_month, s_year_only = start_tok
        e_year, e_month, e_year_only = end_tok

        if s_year < _MIN_VALID_YEAR or s_year > max_year:
            continue
        if e_year < _MIN_VALID_YEAR or e_year > max_year:
            continue

        # Year-only span (e.g. "2019 - 2022"): treat as exact (e_year - s_year) years
        # via [Jan s_year, Dec (e_year - 1)] rather than inflating by an extra year.
        if s_year_only and e_year_only:
            if e_year > s_year:
                e_year -= 1
                e_month = 12
            else:
                # Same-year range like "2021 - 2021": count conservatively as 6 months.
                s_month = 1
                e_month = 6
        elif e_year_only and not s_year_only:
            e_month = 12

        # Clamp future end dates (other than year-only normalized above) to reference_date.
        if (e_year, e_month) > (ref.year, ref.month):
            e_year, e_month = ref.year, ref.month

        if (s_year, s_month) > (e_year, e_month):
            continue

        intervals.append(
            ExperienceInterval(
                start_year=s_year,
                start_month=s_month,
                end_year=e_year,
                end_month=e_month,
                raw_text=match.group(0).strip(),
            )
        )

    return intervals


def merge_month_intervals(intervals: list[ExperienceInterval]) -> list[tuple[int, int]]:
    """Merge overlapping or contiguous inclusive month-index intervals."""
    if not intervals:
        return []

    spans = sorted((iv.start_index, iv.end_index) for iv in intervals)
    merged: list[tuple[int, int]] = [spans[0]]
    for start, end in spans[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end + 1:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _extract_explicit_years(text: str) -> float | None:
    """Extract an explicit experience claim (e.g. '3.5 years of experience')."""
    if not text or not text.strip():
        return None
    values = [float(m.group("years")) for m in _EXPLICIT_CLAIM_RE.finditer(text)]
    plausible = [v for v in values if 0.0 <= v <= 50.0]
    if plausible:
        return max(plausible)
    if _FRESHER_RE.search(text):
        return 0.0
    return None


def estimate_experience(
    text: str = "",
    sections: Mapping[str, str] | None = None,
    *,
    reference_date: date | None = None,
) -> ExperienceEstimate:
    """Estimate total years of experience from the experience section only.

    Never scans education, certification, or project sections for date ranges.
    Falls back to explicit experience claims in summary/header/experience text
    when no valid experience date ranges are found.
    """
    ref = reference_date if reference_date is not None else date.today()
    exp_text = sections.get("experience", "") if sections else ""

    if exp_text.strip():
        intervals = parse_experience_intervals(exp_text, reference_date=ref)
        if intervals:
            merged = merge_month_intervals(intervals)
            total_months = sum(end - start + 1 for start, end in merged)
            return ExperienceEstimate(
                years=round(total_months / 12.0, 2),
                months=total_months,
                source="date_ranges",
                intervals=tuple(intervals),
                merged_intervals=tuple(merged),
                reference_date=ref,
            )

    # Explicit experience claim fallback (excluding education/certifications/projects).
    claim_sources: list[str] = []
    if sections:
        for key in ("experience", "summary", "header"):
            if sections.get(key):
                claim_sources.append(sections[key])
        if not claim_sources and "full_text" in sections:
            claim_sources.append(sections["full_text"])
    elif text:
        claim_sources.append(text)

    for chunk in claim_sources:
        claimed = _extract_explicit_years(chunk)
        if claimed is not None:
            return ExperienceEstimate(
                years=round(claimed, 2),
                months=round(claimed * 12),
                source="explicit_claim",
                reference_date=ref,
            )

    return ExperienceEstimate(
        years=None,
        months=None,
        source="none",
        reference_date=ref,
    )


def parse_jd_min_experience(jd_text: str) -> float | None:
    """Extract minimum required years of experience from a job description."""
    if not jd_text or not jd_text.strip():
        return None
    for pattern in _JD_MIN_EXP_PATTERNS:
        match = pattern.search(jd_text)
        if match:
            value = float(match.group("min"))
            if 0.0 <= value <= 30.0:
                return value
    return None
