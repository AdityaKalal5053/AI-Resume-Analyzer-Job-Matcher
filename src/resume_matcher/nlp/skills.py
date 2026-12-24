"""Deterministic, punctuation-aware, section-aware skill extraction."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import spacy
from rapidfuzz import fuzz
from spacy.language import Language

from resume_matcher.nlp.taxonomy import (
    SkillSurfacePattern,
    SkillTaxonomy,
    get_default_taxonomy,
)
from resume_matcher.schemas import SkillType

SkillMatchType = Literal["exact_canonical", "exact_alias", "fuzzy"]

DEFAULT_FUZZY_THRESHOLD = 92.0
MIN_FUZZY_PHRASE_LEN = 8

_MATCH_TYPE_PRIORITY: dict[SkillMatchType, int] = {
    "exact_canonical": 3,
    "exact_alias": 2,
    "fuzzy": 1,
}

# JD heading detectors used to split required vs preferred vs general text.
_JD_REQUIRED_HEADINGS = (
    "required skills",
    "required qualifications",
    "requirements",
    "must have",
    "must-have",
    "core requirements",
    "minimum qualifications",
    "essential skills",
    "what you bring",
    "what you'll bring",
)
_JD_PREFERRED_HEADINGS = (
    "preferred skills",
    "preferred qualifications",
    "preferred",
    "nice to have",
    "nice-to-have",
    "bonus",
    "bonus skills",
    "good to have",
    "plus",
    "desirable",
    "optional skills",
)
_JD_OTHER_HEADINGS = (
    "about the role",
    "about us",
    "overview",
    "role overview",
    "responsibilities",
    "key responsibilities",
    "what you'll do",
    "what you will do",
    "education",
    "qualifications",
    "benefits",
    "compensation",
    "equal opportunity",
)

_HEADING_DECORATION_RE = re.compile(r"^[\s\-_=*~#*•:]+|[\s\-_=*~#*•:]+$")


@dataclass(frozen=True)
class ExtractedSkillMatch:
    """Extracted canonical skill with provenance and match metadata."""

    skill_id: str
    canonical_name: str
    display_name: str
    skill_type: SkillType
    matched_surface: str
    match_type: SkillMatchType
    sections_found: tuple[str, ...]
    confidence: float
    count: int = 1


@dataclass(frozen=True)
class _CompiledRule:
    pattern: SkillSurfacePattern
    regex: re.Pattern[str]


@lru_cache(maxsize=1)
def get_blank_nlp() -> Language:
    """Return a cached spaCy blank English pipeline (no statistical model download)."""
    return spacy.blank("en")


def _surface_to_regex_body(surface: str) -> str:
    """Escape a skill surface while allowing flexible internal whitespace."""
    parts = [re.escape(part) for part in surface.split()]
    return r"\s+".join(parts)


def _compile_pattern_regex(pattern: SkillSurfacePattern) -> re.Pattern[str]:
    """Build a punctuation-aware boundary regex for a taxonomy surface."""
    body = _surface_to_regex_body(pattern.surface)
    lower_surface = pattern.surface.lower()

    # Left boundary: forbid preceding word characters (and +/-/# for short tokens)
    # so e.g. ".NET" does not match "example.net" and "C" does not match "A/C++".
    if lower_surface in {"c", "r"}:
        left = r"(?<![A-Za-z0-9_+#.\-/])"
        right = r"(?![A-Za-z0-9_+#/\-])"
    else:
        left = r"(?<![A-Za-z0-9_+#])"
        right = r"(?![A-Za-z0-9_+#])"

    # Special guard: avoid matching plain "c" / "node" / "go" inside dotted identifiers
    # when the surface itself does not contain a dot.
    if lower_surface in {"node", "express", "next", "vue"}:
        right = r"(?![A-Za-z0-9_+#]|\.[A-Za-z])"

    flags = 0 if pattern.case_sensitive else re.IGNORECASE
    return re.compile(f"{left}{body}{right}", flags)


@lru_cache(maxsize=4)
def _compile_rules_for_patterns(
    patterns: tuple[SkillSurfacePattern, ...],
) -> tuple[_CompiledRule, ...]:
    """Cache compiled boundary-aware regex rules for a taxonomy pattern tuple."""
    return tuple(
        _CompiledRule(pattern=p, regex=_compile_pattern_regex(p))
        for p in patterns
    )


def _overlaps_any(start: int, end: int, occupied: list[tuple[int, int]]) -> bool:
    for occ_start, occ_end in occupied:
        if start < occ_end and occ_start < end:
            return True
    return False


def _token_spans_blank_spacy(text: str) -> list[tuple[str, int, int]]:
    """Tokenize text with spaCy blank('en') returning (text, start, end) spans."""
    doc = get_blank_nlp()(text)
    return [(tok.text, tok.idx, tok.idx + len(tok.text)) for tok in doc if not tok.is_space]


def _scan_text_exact(
    text: str,
    rules: tuple[_CompiledRule, ...],
) -> tuple[list[tuple[SkillSurfacePattern, str, int, int]], list[tuple[int, int]]]:
    """Run deterministic longest-phrase-first non-overlapping exact matching."""
    matches: list[tuple[SkillSurfacePattern, str, int, int]] = []
    occupied: list[tuple[int, int]] = []

    for rule in rules:
        for hit in rule.regex.finditer(text):
            start, end = hit.span()
            if _overlaps_any(start, end, occupied):
                continue
            occupied.append((start, end))
            matches.append((rule.pattern, hit.group(0), start, end))

    return matches, occupied


def _scan_text_fuzzy(
    text: str,
    taxonomy: SkillTaxonomy,
    occupied: list[tuple[int, int]],
    already_found_ids: set[str],
    fuzzy_threshold: float,
) -> list[tuple[SkillSurfacePattern, str, float, int, int]]:
    """Conservative RapidFuzz fallback for long, unguarded multi-char phrases only."""
    eligible = [
        p
        for p in taxonomy.patterns
        if (
            not p.exact_match_only
            and not p.case_sensitive
            and p.char_len >= MIN_FUZZY_PHRASE_LEN
            and p.skill_id not in already_found_ids
            and not any(ch in p.surface for ch in "+#/.")
        )
    ]
    if not eligible:
        return []

    tokens = _token_spans_blank_spacy(text)
    if not tokens:
        return []

    by_token_count: dict[int, list[SkillSurfacePattern]] = {}
    for pat in eligible:
        by_token_count.setdefault(pat.token_count, []).append(pat)

    hits: list[tuple[SkillSurfacePattern, str, float, int, int]] = []
    new_occupied = list(occupied)

    for n_tok, pats in sorted(by_token_count.items(), key=lambda kv: -kv[0]):
        if n_tok > len(tokens):
            continue
        target_pairs = [(p, p.surface.lower()) for p in pats]
        for idx in range(len(tokens) - n_tok + 1):
            start = tokens[idx][1]
            end = tokens[idx + n_tok - 1][2]
            if _overlaps_any(start, end, new_occupied):
                continue
            candidate = text[start:end]
            cand_lower = " ".join(candidate.lower().split())
            if len(cand_lower) < MIN_FUZZY_PHRASE_LEN - 1:
                continue

            best_score = 0.0
            best_pat: SkillSurfacePattern | None = None
            for pat, pat_lower in target_pairs:
                if abs(len(cand_lower) - len(pat_lower)) > 2:
                    continue
                if pat.skill_id in already_found_ids:
                    continue
                score = fuzz.ratio(cand_lower, pat_lower)
                if score >= fuzzy_threshold and score > best_score:
                    best_score = score
                    best_pat = pat

            if best_pat is not None:
                hits.append((best_pat, candidate, best_score / 100.0, start, end))
                new_occupied.append((start, end))
                already_found_ids.add(best_pat.skill_id)

    return hits


def extract_skills(
    text: str,
    sections: Mapping[str, str] | None = None,
    *,
    taxonomy: SkillTaxonomy | None = None,
    enable_fuzzy: bool = False,
    fuzzy_threshold: float = DEFAULT_FUZZY_THRESHOLD,
) -> list[ExtractedSkillMatch]:
    """Extract canonical skills with match metadata from text or segmented sections.

    When `sections` is provided and non-empty, each section is scanned separately
    so `sections_found` records every section where a canonical skill appears.
    """
    tax = taxonomy if taxonomy is not None else get_default_taxonomy()
    rules = _compile_rules_for_patterns(tax.patterns)

    scan_units: list[tuple[str, str]]
    if sections:
        scan_units = [(sec, body) for sec, body in sections.items() if body and body.strip()]
    else:
        scan_units = [("full_text", text)] if text and text.strip() else []

    if not scan_units:
        return []

    aggregated: dict[str, dict[str, object]] = {}

    def _record(
        pattern: SkillSurfacePattern,
        surface: str,
        match_type: SkillMatchType,
        confidence: float,
        section_name: str,
    ) -> None:
        existing = aggregated.get(pattern.skill_id)
        if existing is None:
            aggregated[pattern.skill_id] = {
                "skill_id": pattern.skill_id,
                "canonical_name": pattern.canonical_name,
                "display_name": pattern.display_name,
                "skill_type": pattern.skill_type,
                "matched_surface": surface,
                "match_type": match_type,
                "sections_found": {section_name},
                "confidence": confidence,
                "count": 1,
            }
            return

        existing_sections = existing["sections_found"]
        assert isinstance(existing_sections, set)
        existing_sections.add(section_name)
        existing["count"] = int(existing["count"]) + 1  # type: ignore[arg-type]

        cur_type = existing["match_type"]
        assert isinstance(cur_type, str)
        cur_conf = float(existing["confidence"])  # type: ignore[arg-type]
        if (
            _MATCH_TYPE_PRIORITY[match_type] > _MATCH_TYPE_PRIORITY[cur_type]  # type: ignore[index]
            or (
                _MATCH_TYPE_PRIORITY[match_type] == _MATCH_TYPE_PRIORITY[cur_type]  # type: ignore[index]
                and confidence > cur_conf
            )
        ):
            existing["matched_surface"] = surface
            existing["match_type"] = match_type
            existing["confidence"] = confidence

    for section_name, body in scan_units:
        exact_hits, occupied = _scan_text_exact(body, rules)
        found_ids_in_section: set[str] = set()

        for pattern, surface, _, _ in exact_hits:
            found_ids_in_section.add(pattern.skill_id)
            match_type: SkillMatchType = (
                "exact_canonical" if pattern.is_canonical else "exact_alias"
            )
            confidence = 1.0 if pattern.is_canonical else 0.98
            _record(pattern, surface, match_type, confidence, section_name)

        if enable_fuzzy:
            fuzzy_hits = _scan_text_fuzzy(
                body,
                tax,
                occupied,
                already_found_ids=found_ids_in_section,
                fuzzy_threshold=max(fuzzy_threshold, DEFAULT_FUZZY_THRESHOLD),
            )
            for pattern, surface, conf, _, _ in fuzzy_hits:
                _record(pattern, surface, "fuzzy", round(conf, 4), section_name)

    results = [
        ExtractedSkillMatch(
            skill_id=str(item["skill_id"]),
            canonical_name=str(item["canonical_name"]),
            display_name=str(item["display_name"]),
            skill_type=item["skill_type"],  # type: ignore[arg-type]
            matched_surface=str(item["matched_surface"]),
            match_type=item["match_type"],  # type: ignore[arg-type]
            sections_found=tuple(sorted(item["sections_found"])),  # type: ignore[arg-type]
            confidence=float(item["confidence"]),  # type: ignore[arg-type]
            count=int(item["count"]),  # type: ignore[arg-type]
        )
        for item in aggregated.values()
    ]
    results.sort(key=lambda m: (m.canonical_name, m.skill_id))
    return results


def _classify_jd_heading(line: str) -> str | None:
    stripped = line.strip()
    if not stripped or len(stripped) > 60:
        return None
    normalized = _HEADING_DECORATION_RE.sub("", stripped).strip().lower()
    normalized = " ".join(normalized.split())
    if normalized in _JD_REQUIRED_HEADINGS:
        return "required"
    if normalized in _JD_PREFERRED_HEADINGS:
        return "preferred"
    if normalized in _JD_OTHER_HEADINGS:
        return "general"
    return None


def split_jd_sections(jd_text: str) -> tuple[str, str, str]:
    """Split a job description into (required_text, preferred_text, general_text)."""
    buckets: dict[str, list[str]] = {"required": [], "preferred": [], "general": []}
    current = "general"

    for raw_line in jd_text.splitlines():
        heading_kind = _classify_jd_heading(raw_line)
        if heading_kind is not None:
            current = heading_kind
            continue
        buckets[current].append(raw_line)

    return (
        "\n".join(buckets["required"]).strip(),
        "\n".join(buckets["preferred"]).strip(),
        "\n".join(buckets["general"]).strip(),
    )


def extract_jd_skills(
    jd_text: str,
    *,
    taxonomy: SkillTaxonomy | None = None,
    enable_fuzzy: bool = False,
) -> tuple[list[str], list[str], list[str]]:
    """Extract (required_skills, preferred_skills, all_skills) canonical names from a JD."""
    req_text, pref_text, gen_text = split_jd_sections(jd_text)
    tax = taxonomy if taxonomy is not None else get_default_taxonomy()

    req_matches = (
        extract_skills(req_text, taxonomy=tax, enable_fuzzy=enable_fuzzy) if req_text else []
    )
    pref_matches = (
        extract_skills(pref_text, taxonomy=tax, enable_fuzzy=enable_fuzzy) if pref_text else []
    )
    gen_matches = (
        extract_skills(gen_text, taxonomy=tax, enable_fuzzy=enable_fuzzy) if gen_text else []
    )

    required = [m.canonical_name for m in req_matches]
    required_set = set(required)
    preferred = [m.canonical_name for m in pref_matches if m.canonical_name not in required_set]
    all_skills = sorted({*required, *preferred, *(m.canonical_name for m in gen_matches)})
    return required, preferred, all_skills
