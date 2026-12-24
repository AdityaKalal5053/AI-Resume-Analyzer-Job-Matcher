"""Typed Pydantic v2 data schemas shared across pipeline modules."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SkillTier = Literal["required", "preferred", "general"]
SkillType = Literal["technical", "soft", "tool", "domain"]


class ParsedResume(BaseModel):
    """Structured representation of a parsed and cleaned resume."""

    source_filename: str = ""
    file_type: str = ""
    page_count: int = Field(default=0, ge=0)
    raw_text: str = ""
    clean_text: str = ""
    redacted_text: str = ""
    sections: dict[str, str] = Field(default_factory=dict)
    extracted_skills: list[str] = Field(default_factory=list)
    estimated_years_experience: float | None = Field(default=None, ge=0.0)
    education_levels: list[str] = Field(default_factory=list)
    word_count: int = Field(default=0, ge=0)
    parse_warnings: list[str] = Field(default_factory=list)
    pii_redacted: bool = False


class JobSpec(BaseModel):
    """Structured representation of a target job description."""

    title: str = ""
    company: str = ""
    raw_text: str = ""
    clean_text: str = ""
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    all_skills: list[str] = Field(default_factory=list)
    min_years_experience: float | None = Field(default=None, ge=0.0)
    education_requirements: list[str] = Field(default_factory=list)


class SkillMatch(BaseModel):
    """Represents an exact or semantically related skill alignment."""

    jd_skill: str
    resume_skill: str
    similarity: float = Field(ge=0.0, le=1.0)
    match_type: Literal["exact", "semantic"]
    tier: SkillTier = "general"


class SkillGapResult(BaseModel):
    """Categorized skill alignment and gap analysis output."""

    exact_matches: list[SkillMatch] = Field(default_factory=list)
    semantic_matches: list[SkillMatch] = Field(default_factory=list)
    missing_required: list[str] = Field(default_factory=list)
    missing_preferred: list[str] = Field(default_factory=list)
    missing_general: list[str] = Field(default_factory=list)


class ATSCheckItem(BaseModel):
    """Single transparent ATS-readiness heuristic check."""

    name: str
    category: str
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    weight: float = Field(ge=0.0, le=1.0)
    detail: str = ""
    recommendation: str = ""


class ATSReport(BaseModel):
    """Overall ATS-readiness heuristic assessment (not a proprietary vendor score)."""

    overall_score: float = Field(ge=0.0, le=100.0)
    category_scores: dict[str, float] = Field(default_factory=dict)
    checks: list[ATSCheckItem] = Field(default_factory=list)
    disclaimer: str = (
        "Heuristic ATS-readiness indicator based on common parsing practices, "
        "not a proprietary vendor ATS score."
    )


class MatchResult(BaseModel):
    """Explainable hybrid job-matching result for a resume–JD pair."""

    overall_score: float = Field(ge=0.0, le=100.0)
    semantic_score: float = Field(ge=0.0, le=100.0)
    skill_score: float = Field(ge=0.0, le=100.0)
    lexical_score: float = Field(ge=0.0, le=100.0)
    experience_score: float = Field(ge=0.0, le=100.0)
    weights_used: dict[str, float] = Field(default_factory=dict)
    predicted_role_categories: list[tuple[str, float]] = Field(default_factory=list)
    skill_gap: SkillGapResult = Field(default_factory=SkillGapResult)
    ats_report: ATSReport | None = None
    top_evidence_pairs: list[dict[str, str | float]] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
