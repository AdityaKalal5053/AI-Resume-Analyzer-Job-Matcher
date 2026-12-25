"""Lexical, semantic, skill-gap, and hybrid resume–JD matching engines."""

from resume_matcher.matching.engine import (
    match_resume_to_job,
    match_resume_to_job_detailed,
    rank_resumes,
)
from resume_matcher.matching.scoring import (
    MissingExperiencePolicy,
    build_match_notes,
    clamp_score,
    compute_hybrid_score,
    extract_evidence_pairs,
    lexical_similarity,
    renormalize_active_weights,
    score_experience_relevance,
    validate_weights,
)
from resume_matcher.matching.skill_gap import (
    DEFAULT_SEMANTIC_CREDIT_FACTOR,
    DEFAULT_SEMANTIC_SKILL_THRESHOLD,
    TIER_WEIGHTS,
    SkillGapDetail,
    analyze_skill_gap,
)

__all__ = [
    "DEFAULT_SEMANTIC_CREDIT_FACTOR",
    "DEFAULT_SEMANTIC_SKILL_THRESHOLD",
    "TIER_WEIGHTS",
    "MissingExperiencePolicy",
    "SkillGapDetail",
    "analyze_skill_gap",
    "build_match_notes",
    "clamp_score",
    "compute_hybrid_score",
    "extract_evidence_pairs",
    "lexical_similarity",
    "match_resume_to_job",
    "match_resume_to_job_detailed",
    "rank_resumes",
    "renormalize_active_weights",
    "score_experience_relevance",
    "validate_weights",
]
