"""Scoring, weight normalization, evidence extraction, and explainability utilities."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from resume_matcher.config import DEFAULT_MATCH_WEIGHTS
from resume_matcher.embeddings.encoder import EmbeddingEncoder, cosine_similarity_matrix
from resume_matcher.matching.skill_gap import SkillGapDetail
from resume_matcher.schemas import JobSpec, ParsedResume

MissingExperiencePolicy = Literal["neutral", "renormalize", "zero"]

_BULLET_PREFIX_RE = re.compile(r"^\s*[-•*]\s+")
_MIN_SNIPPET_CHARS = 25
_MAX_RESUME_SNIPPETS = 40
_MAX_JD_SNIPPETS = 20
_EVIDENCE_SECTION_PRIORITY = ("experience", "projects", "summary", "skills", "full_text")


def clamp_score(value: float) -> float:
    """Validate and clamp a score to a finite float in [0.0, 100.0]."""
    if not isinstance(value, int | float) or not math.isfinite(float(value)):
        raise ValueError(f"Score must be finite, got {value!r}")
    return float(max(0.0, min(100.0, float(value))))


def validate_weights(weights: Mapping[str, float] | None = None) -> dict[str, float]:
    """Validate non-negative finite weights and normalize them to sum to 1.0."""
    source = dict(DEFAULT_MATCH_WEIGHTS) if weights is None else dict(weights)
    if not source:
        raise ValueError("Weights mapping must not be empty.")

    cleaned: dict[str, float] = {}
    for key, raw in source.items():
        val = float(raw)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"Weight for {key!r} must be finite and >= 0, got {raw!r}")
        cleaned[str(key)] = val

    total = sum(cleaned.values())
    if total <= 0.0:
        raise ValueError("Sum of weights must be > 0.")
    return {k: v / total for k, v in cleaned.items()}


def renormalize_active_weights(
    weights: Mapping[str, float],
    active_keys: Sequence[str],
) -> dict[str, float]:
    """Redistribute weights proportionally across active keys; inactive keys become 0.0."""
    base = validate_weights(weights)
    active_set = {k for k in active_keys if k in base and base[k] > 0.0}
    if not active_set:
        return {k: 0.0 for k in base}

    active_sum = sum(base[k] for k in active_set)
    return {k: (base[k] / active_sum if k in active_set else 0.0) for k in base}


def lexical_similarity(resume_text: str, jd_text: str) -> float:
    """Compute pair-local TF-IDF cosine similarity (0-100) with zero corpus leakage."""
    res_clean = resume_text.strip()
    jd_clean = jd_text.strip()
    if not res_clean or not jd_clean:
        return 0.0

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        stop_words="english",
    )
    try:
        tfidf = vectorizer.fit_transform([res_clean, jd_clean])
    except ValueError:
        return 0.0

    sim = float(cosine_similarity(tfidf[0:1], tfidf[1:2])[0, 0])
    if not math.isfinite(sim):
        return 0.0
    return round(clamp_score(sim * 100.0), 2)


def score_experience_relevance(
    resume_years: float | None,
    jd_min_years: float | None,
    *,
    missing_policy: MissingExperiencePolicy = "neutral",
) -> tuple[float | None, str]:
    """Compare estimated resume experience against JD minimum without inventing values.

    Returns (score_or_none, explanation_note). `None` signals renormalize policy.
    """
    if jd_min_years is None:
        return None, "No minimum experience specified in JD; experience weight redistributed."

    if jd_min_years < 0.0 or not math.isfinite(jd_min_years):
        raise ValueError(f"jd_min_years must be finite and >= 0, got {jd_min_years!r}")

    if resume_years is None:
        if missing_policy == "renormalize":
            return None, (
                "Resume experience could not be reliably estimated; "
                "experience weight redistributed (human review recommended)."
            )
        if missing_policy == "zero":
            return 0.0, (
                "Resume experience could not be reliably estimated; "
                "assigned 0.0 per strict policy (human review recommended)."
            )
        return 50.0, (
            "Resume experience could not be reliably estimated; "
            "neutral 50.0 assigned without inventing years (human review recommended)."
        )

    if resume_years < 0.0 or not math.isfinite(resume_years):
        raise ValueError(f"resume_years must be finite and >= 0, got {resume_years!r}")

    if jd_min_years == 0.0:
        return 100.0, f"JD requires 0+ years; estimated {resume_years:.1f} years meets requirement."

    if resume_years >= jd_min_years:
        extra = resume_years - jd_min_years
        if extra >= 5.0:
            return 100.0, (
                f"Estimated {resume_years:.1f} years exceeds JD minimum ({jd_min_years:.1f}+ yrs) "
                f"by {extra:.1f} years (verify role-level fit during human review)."
            )
        return 100.0, (
            f"Estimated {resume_years:.1f} years meets JD minimum ({jd_min_years:.1f}+ yrs)."
        )

    ratio_score = clamp_score((resume_years / jd_min_years) * 100.0)
    gap = jd_min_years - resume_years
    return round(ratio_score, 2), (
        f"Estimated {resume_years:.1f} years vs JD minimum {jd_min_years:.1f}+ yrs "
        f"({gap:.1f}-year gap; ratio score {ratio_score:.1f}/100)."
    )


def compute_hybrid_score(
    scores: Mapping[str, float],
    weights: Mapping[str, float],
) -> float:
    """Compute weighted hybrid score clamped strictly to [0.0, 100.0]."""
    total = 0.0
    for key, weight in weights.items():
        if weight <= 0.0:
            continue
        score = clamp_score(scores.get(key, 0.0))
        total += weight * score
    return round(clamp_score(total), 2)


def _split_evidence_snippets(text: str, *, max_items: int) -> list[str]:
    snippets: list[str] = []
    seen: set[str] = set()
    for raw_line in text.splitlines():
        cleaned = _BULLET_PREFIX_RE.sub("", raw_line).strip()
        cleaned = " ".join(cleaned.split())
        if len(cleaned) < _MIN_SNIPPET_CHARS:
            continue
        # Skip banner/disclaimer markers or pure headings.
        if cleaned.startswith("[SYNTHETIC") or (cleaned.isupper() and len(cleaned) <= 45):
            continue
        lower = cleaned.lower()
        if lower in seen:
            continue
        seen.add(lower)
        snippets.append(cleaned[:240])
        if len(snippets) >= max_items:
            break
    return snippets


def extract_evidence_pairs(
    parsed: ParsedResume,
    job_spec: JobSpec,
    *,
    encoder: EmbeddingEncoder | None = None,
    top_k: int = 5,
) -> list[dict[str, str | float]]:
    """Return strongest resume-snippet <-> JD-snippet pairs (semantic or lexical fallback)."""
    if top_k <= 0:
        return []

    resume_items: list[tuple[str, str]] = []
    if parsed.sections:
        for sec in _EVIDENCE_SECTION_PRIORITY:
            body = parsed.sections.get(sec, "")
            if not body:
                continue
            for snip in _split_evidence_snippets(body, max_items=_MAX_RESUME_SNIPPETS - len(resume_items)):
                resume_items.append((sec, snip))
            if len(resume_items) >= _MAX_RESUME_SNIPPETS:
                break
    if not resume_items and parsed.clean_text:
        resume_items = [
            ("full_text", snip)
            for snip in _split_evidence_snippets(parsed.clean_text, max_items=_MAX_RESUME_SNIPPETS)
        ]

    jd_snippets = _split_evidence_snippets(job_spec.clean_text, max_items=_MAX_JD_SNIPPETS)
    if not resume_items or not jd_snippets:
        return []

    res_texts = [snip for _, snip in resume_items]
    method: str
    if encoder is not None:
        res_vecs = encoder.encode_texts(res_texts)
        jd_vecs = encoder.encode_texts(jd_snippets)
        sim_matrix = cosine_similarity_matrix(res_vecs, jd_vecs)
        method = "semantic"
    else:
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        try:
            all_tfidf = vectorizer.fit_transform(res_texts + jd_snippets)
        except ValueError:
            return []
        sim_matrix = cosine_similarity(
            all_tfidf[: len(res_texts)],
            all_tfidf[len(res_texts) :],
        )
        method = "lexical"

    # Rank globally highest pairs while preferring distinct resume snippets.
    flat_order = np.argsort(sim_matrix.ravel())[::-1]
    n_jd = len(jd_snippets)
    used_res: set[int] = set()
    pairs: list[dict[str, str | float]] = []

    for flat_idx in flat_order:
        r_idx = int(flat_idx // n_jd)
        j_idx = int(flat_idx % n_jd)
        sim = float(sim_matrix[r_idx, j_idx])
        if not math.isfinite(sim) or sim <= 0.0:
            break
        if r_idx in used_res:
            continue
        used_res.add(r_idx)
        section_name, res_snip = resume_items[r_idx]
        pairs.append(
            {
                "resume_snippet": res_snip,
                "jd_snippet": jd_snippets[j_idx],
                "section": section_name,
                "similarity": round(float(np.clip(sim, 0.0, 1.0)), 4),
                "method": method,
            }
        )
        if len(pairs) >= top_k:
            break

    return pairs


def _alignment_band(score: float) -> str:
    if score >= 75.0:
        return "Strong alignment"
    if score >= 55.0:
        return "Moderate alignment"
    if score >= 35.0:
        return "Partial / weak alignment"
    return "Low alignment"


def build_match_notes(
    *,
    overall_score: float,
    component_scores: Mapping[str, float],
    weights_used: Mapping[str, float],
    skill_detail: SkillGapDetail,
    experience_note: str,
    extra_notes: Sequence[str] = (),
    has_role_prediction: bool = False,
) -> list[str]:
    """Build deterministic plain-English explanations for human-in-the-loop review."""
    notes: list[str] = [
        (
            f"{_alignment_band(overall_score)} ({overall_score:.1f}/100) — "
            "decision-support indicator only; never used for automated hiring or rejection."
        )
    ]

    active = [(k, component_scores[k]) for k, w in weights_used.items() if w > 0.0]
    if active:
        strongest_k, strongest_v = max(active, key=lambda kv: kv[1])
        weakest_k, weakest_v = min(active, key=lambda kv: kv[1])
        notes.append(
            f"Strongest driver: {strongest_k} ({strongest_v:.1f}/100); "
            f"weakest driver: {weakest_k} ({weakest_v:.1f}/100)."
        )

    req_matched = len(skill_detail.matched_required)
    req_total = req_matched + len(skill_detail.missing_required)
    pref_matched = len(skill_detail.matched_preferred)
    pref_total = pref_matched + len(skill_detail.missing_preferred)
    if req_total > 0 or pref_total > 0:
        parts: list[str] = []
        if req_total > 0:
            parts.append(f"required {req_matched}/{req_total}")
        if pref_total > 0:
            parts.append(f"preferred {pref_matched}/{pref_total}")
        notes.append(f"Skill coverage: {', '.join(parts)}.")
    elif skill_detail.matched_general or skill_detail.missing_general:
        gen_m = len(skill_detail.matched_general)
        gen_t = gen_m + len(skill_detail.missing_general)
        notes.append(f"General skill coverage: {gen_m}/{gen_t}.")

    if skill_detail.missing_required:
        preview = ", ".join(skill_detail.missing_required[:5])
        suffix = "..." if len(skill_detail.missing_required) > 5 else ""
        notes.append(f"Missing required skills: {preview}{suffix}.")

    if experience_note:
        notes.append(experience_note)

    notes.extend(extra_notes)

    if has_role_prediction:
        notes.append(
            "Predicted role categories are auxiliary ML context only and do not affect the match score."
        )

    return notes
