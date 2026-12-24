"""Idempotent PII detection, redaction, and external-LLM input sanitization.

Privacy guarantee:
- Matched raw PII values are never logged, stored in RedactionResult, or echoed
  in error messages. Only aggregate counts and category names are returned.
- Regex rules carefully guard against redacting years, dates, percentages, and
  ordinary numeric values as phone numbers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Ordered rules: profile URLs and labels MUST run before generic URLs so profile
# links are consistently classified as [PROFILE_URL] rather than [URL].
_PROFILE_URL_RE = re.compile(
    r"(?:https?://)?(?:www\.)?"
    r"(?:(?:linkedin|github)(?:\.[a-z0-9\-]+)*\.(?:com|org|net|io)/(?:in/)?|"
    r"portfolio(?:\.[a-z0-9\-]+)*\.(?:com|org|net|io)/)"
    r"[A-Za-z0-9._\-/%?=&#]+",
    re.IGNORECASE,
)
_PROFILE_LABEL_RE = re.compile(
    r"(\b(?:linkedin|github|portfolio)\s*[:\-]\s*)(?!\[PROFILE_URL\]|\[URL\])(\S+)",
    re.IGNORECASE,
)
_URL_RE = re.compile(
    r"(?<!\[)(?:https?://|www\.)[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=%]+",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
)
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_DOB_VALUE_RE = re.compile(
    r"\b(?:date\s+of\s+birth|d\.?\s*o\.?\s*b\.?|birth\s*date)\s*[:\-]?\s*"
    r"(?:\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}|\d{4}[/\-.]\d{1,2}[/\-.]\d{1,2}|"
    r"[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}|\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4})",
    re.IGNORECASE,
)
_LABELED_NAME_RE = re.compile(
    r"(?im)^([ \t]*(?:full[ \t]+|candidate[ \t]+)?name[ \t]*[:\-][ \t]*)([^\n\r]{2,80})$"
)

# Phone patterns (carefully constrained to avoid years like 2021-2024, dates, or plain counts):
# 1. Explicit Indian mobile/phone with +91, 91 prefix, or leading 0 + 10 digits starting [6-9]
# 2. Standalone 10-digit Indian mobile starting [6-9] with clear separator or standalone boundary
# 3. US/Canada/generic international phone with +country code (including fictional +1-555-0199)
# 4. US 10-digit phone with area code in parens or standard 3-3-4 separators
_PHONE_RE = re.compile(
    r"(?<![\w/.,])"
    r"(?:"
    # +91 / 91 / 0 prefixed Indian mobile (10 digits starting 6-9, optional single space/hyphen)
    r"(?:\+91[\s.\-]?|(?<!\d)91[\s.\-]|(?<!\d)0[\s.\-]?)[6-9]\d{4}[\s.\-]?\d{5}"
    r"|"
    # +1 or other country code with explicit separators (handles +1-555-0199 and +44 20 7946 0958)
    r"\+\d{1,3}[\s.\-](?:\(\d{1,4}\)[\s.\-]?|\d{1,4}[\s.\-])\d{3,4}(?:[\s.\-]\d{3,4})?"
    r"|"
    # US/CA 10-digit (555) 123-4567 or 555-123-4567 or 555.123.4567
    r"(?:\(\d{3}\)[\s.\-]?|\d{3}[\s.\-])\d{3}[\s.\-]\d{4}"
    r"|"
    # Standalone 10-digit Indian mobile starting with 6-9 (not adjacent to digits or currency/decimal)
    r"(?<![\d₹$€£])[6-9]\d{9}(?![\d%])"
    r")"
    r"(?![\w/])"
)

_ADDRESS_RE = re.compile(
    r"\b\d{1,5}\s+[A-Za-z0-9.'\-]+(?:\s+[A-Za-z0-9.'\-]+){0,2}\s+"
    r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Drive|Dr|Lane|Ln|Court|Ct|Way|Parkway|Pkwy)\.?"
    r"(?:,\s*(?:Apt|Suite|Ste|Unit|Floor|Fl)\.?\s*[A-Za-z0-9\-]+)?"
    r"\b",
    re.IGNORECASE,
)

_CONTROL_CHARS_KEEP_WS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@dataclass(frozen=True)
class RedactionResult:
    """Safe redaction output containing only counts and redacted text (no raw PII)."""

    redacted_text: str = field(repr=False)
    total_replacements: int = 0
    counts_by_type: dict[str, int] = field(default_factory=dict)


def _strip_trailing_url_punct(match: re.Match[str], token: str) -> str:
    raw = match.group(0)
    trailing = ""
    while raw and raw[-1] in ".,;:)>]":
        trailing = raw[-1] + trailing
        raw = raw[:-1]
    return f"{token}{trailing}"


def _is_date_or_range_false_positive(candidate: str) -> bool:
    """Guard against accidental matching of year ranges or numeric dates."""
    stripped = candidate.strip()
    # Simple year ranges such as 2020-2024 or 1998 - 2002
    if re.fullmatch(r"(?:19|20)\d{2}[\s.\-](?:19|20)\d{2}", stripped):
        return True
    # Date-like yyyy-mm-dd / dd-mm-yyyy
    if re.fullmatch(r"(?:19|20)\d{2}[\s.\-]\d{2}[\s.\-]\d{2}", stripped):
        return True
    if re.fullmatch(r"\d{2}[\s.\-]\d{2}[\s.\-](?:19|20)\d{2}", stripped):
        return True
    return False


def redact_pii(text: str) -> RedactionResult:
    """Detect and redact PII idempotently without exposing matched values."""
    if not text:
        return RedactionResult(redacted_text="", total_replacements=0, counts_by_type={})

    current = text
    counts: dict[str, int] = {}

    def _apply(label: str, pattern: re.Pattern[str], repl: object) -> None:
        nonlocal current
        current, n = pattern.subn(repl, current)
        if n:
            counts[label] = counts.get(label, 0) + n

    # 1. Profile URLs before generic URLs
    _apply("profile_url", _PROFILE_URL_RE, lambda m: _strip_trailing_url_punct(m, "[PROFILE_URL]"))

    # 2. Labeled profile entries (preserves label, masks value)
    _apply("profile_label", _PROFILE_LABEL_RE, r"\1[PROFILE_URL]")

    # 3. Remaining generic URLs
    _apply("url", _URL_RE, lambda m: _strip_trailing_url_punct(m, "[URL]"))

    # 4. Emails
    _apply("email", _EMAIL_RE, "[EMAIL]")

    # 5. SSN patterns
    _apply("ssn", _SSN_RE, "[SSN_REDACTED]")

    # 6. Date of birth values
    _apply("dob_with_value", _DOB_VALUE_RE, "[DOB_REDACTED]")

    # 7. Explicitly labeled candidate name headers (callback avoids backtracking on [REDACTED_NAME])
    name_hits = 0

    def _name_sub(match: re.Match[str]) -> str:
        nonlocal name_hits
        if match.group(2).strip() == "[REDACTED_NAME]":
            return match.group(0)
        name_hits += 1
        return f"{match.group(1)}[REDACTED_NAME]"

    current = _LABELED_NAME_RE.sub(_name_sub, current)
    if name_hits:
        counts["labeled_name"] = name_hits

    # 8. Phone numbers (Indian, US, international) with false-positive guard
    phone_hits = 0

    def _phone_sub(match: re.Match[str]) -> str:
        nonlocal phone_hits
        val = match.group(0)
        if _is_date_or_range_false_positive(val):
            return val
        phone_hits += 1
        return "[PHONE]"

    current = _PHONE_RE.sub(_phone_sub, current)
    if phone_hits:
        counts["phone"] = phone_hits

    # 9. Street addresses
    _apply("street_address", _ADDRESS_RE, "[ADDRESS]")

    return RedactionResult(
        redacted_text=current,
        total_replacements=sum(counts.values()),
        counts_by_type=dict(sorted(counts.items())),
    )


def detect_pii_counts(text: str) -> dict[str, int]:
    """Return aggregate count of detectable PII occurrences per type (no raw values)."""
    return redact_pii(text).counts_by_type


def sanitize_for_external_llm(text: str, max_chars: int = 12000) -> str:
    """Strip unsafe control chars, redact PII, and enforce length cap before LLM calls."""
    if not text:
        return ""
    cleaned = _CONTROL_CHARS_KEEP_WS_RE.sub("", text)
    redacted = redact_pii(cleaned).redacted_text
    if max_chars > 0 and len(redacted) > max_chars:
        return redacted[:max_chars]
    return redacted
