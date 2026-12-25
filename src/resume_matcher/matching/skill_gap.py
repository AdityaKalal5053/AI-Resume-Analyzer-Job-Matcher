"""Tiered exact and optional semantic skill-gap analysis with provenance."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from resume_matcher.embeddings.encoder import EmbeddingEncoder, cosine_similarity_matrix
from resume_matcher.nlp.skills import ExtractedSkillMatch
from resume_matcher.nlp.taxonomy import SkillTaxonomy, get_default_taxonomy
from resume_matcher.schemas import JobSpec, SkillGapResult, SkillMatch, SkillTier

DEFAULT_SEMANTIC_SKILL_THRESHOLD = 0.72
DEFAULT_SEMANTIC_CREDIT_FACTOR = 0.70

TIER_WEIGHTS: dict[SkillTier, float] = {
    "required": 2.0,
    "preferred": 1.0,
    "general": 0.5,
}


@dataclass(frozen=True)
class SkillGapDetail:
    """Rich skill-gap breakdown wrapping schemas.SkillGapResult without schema changes."""

    result: SkillGapResult
    matched_required: tuple[str, ...]
    missing_required: tuple[str, ...]
    matched_preferred: tuple[str, ...]
    missing_preferred: tuple[str, ...]
    matched_general: tuple[str, ...]
    missing_general: tuple[str, ...]
    skill_categories: dict[str, str]
    resume_evidence_sections: dict[str, tuple[str, ...]]


def _dedupe_canonical(skills: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for raw in skills:
        cleaned = " ".join(str(raw).strip().lower().split())
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        ordered.append(cleaned)
    return ordered


def _resolve_jd_tiers(job_spec: JobSpec) -> list[tuple[str, SkillTier]]:
    """Build deduplicated (canonical_skill, tier) pairs with required > preferred > general."""
    required = _dedupe_canonical(job_spec.required_skills)
    required_set = set(required)
    preferred = [s for s in _dedupe_canonical(job_spec.preferred_skills) if s not in required_set]
    assigned = required_set | set(preferred)

    pairs: list[tuple[str, SkillTier]] = [(s, "required") for s in required]
    pairs.extend((s, "preferred") for s in preferred)

    # Fallback to general tier only when neither required nor preferred is populated,
    # or include extra unassigned all_skills as general context.
    if not pairs:
        general = [s for s in _dedupe_canonical(job_spec.all_skills) if s not in assigned]
        pairs.extend((s, "general") for s in general)
    return pairs


def _lookup_skill_category(skill: str, taxonomy: SkillTaxonomy) -> str:
    entry = taxonomy.get(skill)
    return entry.skill_type if entry is not None else "unknown"


def _clamp_score(value: float) -> float:
    if not np.isfinite(value):
        return 0.0
    return float(np.clip(value, 0.0, 100.0))


def analyze_skill_gap(
    resume_skills: Sequence[str],
    job_spec: JobSpec,
    *,
    skill_matches: Sequence[ExtractedSkillMatch] = (),
    encoder: EmbeddingEncoder | None = None,
    taxonomy: SkillTaxonomy | None = None,
    semantic_threshold: float = DEFAULT_SEMANTIC_SKILL_THRESHOLD,
    semantic_credit_factor: float = DEFAULT_SEMANTIC_CREDIT_FACTOR,
) -> tuple[float, SkillGapDetail, list[str]]:
    """Compute tiered exact + optional semantic skill overlap and gap provenance.

    Exact matches always take priority over semantic matches. Semantic matches
    require cosine similarity >= semantic_threshold (default 0.72) and receive
    discounted credit (`semantic_credit_factor * similarity`).
    """
    if not (0.0 <= semantic_threshold <= 1.0):
        raise ValueError(f"semantic_threshold must be in [0, 1], got {semantic_threshold}")
    if not (0.0 <= semantic_credit_factor <= 1.0):
        raise ValueError(
            f"semantic_credit_factor must be in [0, 1], got {semantic_credit_factor}"
        )

    tax = taxonomy if taxonomy is not None else get_default_taxonomy()
    notes: list[str] = []

    res_unique = _dedupe_canonical(resume_skills)
    res_set = set(res_unique)

    # Map canonical resume skills to sections where evidence was found.
    evidence_by_skill: dict[str, tuple[str, ...]] = {}
    for item in skill_matches:
        key = item.canonical_name.strip().lower()
        if key:
            evidence_by_skill[key] = item.sections_found

    jd_pairs = _resolve_jd_tiers(job_spec)
    if not jd_pairs:
        empty_result = SkillGapResult()
        detail = SkillGapDetail(
            result=empty_result,
            matched_required=(),
            missing_required=(),
            matched_preferred=(),
            missing_preferred=(),
            matched_general=(),
            missing_general=(),
            skill_categories={},
            resume_evidence_sections={},
        )
        notes.append("No taxonomy skills detected in job description; skill overlap score set to 0.0.")
        return 0.0, detail, notes

    exact_matches: list[SkillMatch] = []
    semantic_matches: list[SkillMatch] = []
    unmatched_jd: list[tuple[str, SkillTier]] = []
    matched_res_exact: set[str] = set()

    for jd_skill, tier in jd_pairs:
        if jd_skill in res_set:
            exact_matches.append(
                SkillMatch(
                    jd_skill=jd_skill,
                    resume_skill=jd_skill,
                    similarity=1.0,
                    match_type="exact",
                    tier=tier,
                )
            )
            matched_res_exact.add(jd_skill)
        else:
            unmatched_jd.append((jd_skill, tier))

    # Optional semantic matching strictly for unmatched JD skills vs unmatched resume skills.
    # Global greedy 1-to-1 assignment prevents one resume skill from satisfying multiple JD skills.
    remaining_res = [s for s in res_unique if s not in matched_res_exact]
    still_missing: list[tuple[str, SkillTier]] = []
    if encoder is not None and unmatched_jd and remaining_res:
        jd_texts = [s for s, _ in unmatched_jd]
        jd_vecs = encoder.encode_texts(jd_texts)
        res_vecs = encoder.encode_texts(remaining_res)
        sim_matrix = cosine_similarity_matrix(jd_vecs, res_vecs)

        candidates: list[tuple[float, int, int]] = []
        for row_idx in range(len(unmatched_jd)):
            for col_idx in range(len(remaining_res)):
                sim = float(sim_matrix[row_idx, col_idx])
                if np.isfinite(sim) and sim >= semantic_threshold:
                    candidates.append((sim, row_idx, col_idx))
        candidates.sort(key=lambda item: (-item[0], item[1], item[2]))

        used_jd: set[int] = set()
        used_res: set[int] = set()
        for best_sim, row_idx, col_idx in candidates:
            if row_idx in used_jd or col_idx in used_res:
                continue
            used_jd.add(row_idx)
            used_res.add(col_idx)
            jd_skill, tier = unmatched_jd[row_idx]
            semantic_matches.append(
                SkillMatch(
                    jd_skill=jd_skill,
                    resume_skill=remaining_res[col_idx],
                    similarity=round(float(np.clip(best_sim, 0.0, 1.0)), 4),
                    match_type="semantic",
                    tier=tier,
                )
            )
        semantic_matches.sort(key=lambda m: (m.tier, m.jd_skill))
        still_missing = [
            item for row_idx, item in enumerate(unmatched_jd) if row_idx not in used_jd
        ]
    else:
        still_missing = unmatched_jd

    # Compute tiered weighted credit score (0-100).
    total_weight = sum(TIER_WEIGHTS[tier] for _, tier in jd_pairs)
    earned_credit = sum(TIER_WEIGHTS[m.tier] * 1.0 for m in exact_matches)
    earned_credit += sum(
        TIER_WEIGHTS[m.tier] * semantic_credit_factor * m.similarity for m in semantic_matches
    )
    skill_score = _clamp_score((earned_credit / total_weight) * 100.0) if total_weight > 0 else 0.0

    matched_req = sorted(
        m.jd_skill for m in (*exact_matches, *semantic_matches) if m.tier == "required"
    )
    matched_pref = sorted(
        m.jd_skill for m in (*exact_matches, *semantic_matches) if m.tier == "preferred"
    )
    matched_gen = sorted(
        m.jd_skill for m in (*exact_matches, *semantic_matches) if m.tier == "general"
    )
    missing_req = sorted(s for s, t in still_missing if t == "required")
    missing_pref = sorted(s for s, t in still_missing if t == "preferred")
    missing_gen = sorted(s for s, t in still_missing if t == "general")

    all_jd_skills = [s for s, _ in jd_pairs]
    skill_categories = {s: _lookup_skill_category(s, tax) for s in all_jd_skills}
    resume_evidence_sections = {
        m.jd_skill: evidence_by_skill.get(m.resume_skill, ())
        for m in (*exact_matches, *semantic_matches)
    }

    gap_result = SkillGapResult(
        exact_matches=exact_matches,
        semantic_matches=semantic_matches,
        missing_required=missing_req,
        missing_preferred=missing_pref,
        missing_general=missing_gen,
    )
    detail = SkillGapDetail(
        result=gap_result,
        matched_required=tuple(matched_req),
        missing_required=tuple(missing_req),
        matched_preferred=tuple(matched_pref),
        missing_preferred=tuple(missing_pref),
        matched_general=tuple(matched_gen),
        missing_general=tuple(missing_gen),
        skill_categories=skill_categories,
        resume_evidence_sections=resume_evidence_sections,
    )

    if semantic_matches:
        notes.append(
            f"{len(semantic_matches)} JD skill(s) aligned semantically "
            f"(threshold >= {semantic_threshold:.2f}, discounted credit factor {semantic_credit_factor:.2f})."
        )
    return round(skill_score, 2), detail, notes
