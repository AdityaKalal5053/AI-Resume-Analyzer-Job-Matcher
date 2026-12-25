"""End-to-end explainable hybrid resume-to-job matching orchestrator."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from resume_matcher.ats.checker import evaluate_ats_readiness
from resume_matcher.embeddings.encoder import EmbeddingEncoder, cosine_similarity_vectors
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
    SkillGapDetail,
    analyze_skill_gap,
)
from resume_matcher.ml.classifier import RoleClassifier
from resume_matcher.nlp.profile import EnrichedResumeProfile, build_enriched_profile
from resume_matcher.nlp.taxonomy import SkillTaxonomy, get_default_taxonomy
from resume_matcher.schemas import JobSpec, MatchResult, ParsedResume


def _resolve_profile(
    parsed: ParsedResume,
    profile: EnrichedResumeProfile | None,
    taxonomy: SkillTaxonomy,
) -> EnrichedResumeProfile:
    # Always build provenance when callers do not supply an EnrichedResumeProfile,
    # since ParsedResume alone does not retain per-skill section evidence.
    return profile if profile is not None else build_enriched_profile(parsed, taxonomy=taxonomy)


def match_resume_to_job_detailed(
    parsed: ParsedResume,
    job_spec: JobSpec,
    *,
    profile: EnrichedResumeProfile | None = None,
    encoder: EmbeddingEncoder | None = None,
    role_classifier: RoleClassifier | None = None,
    taxonomy: SkillTaxonomy | None = None,
    weights: Mapping[str, float] | None = None,
    ats_weights: Mapping[str, float] | None = None,
    renormalize_missing: bool = True,
    missing_experience_policy: MissingExperiencePolicy = "neutral",
    semantic_skill_threshold: float = DEFAULT_SEMANTIC_SKILL_THRESHOLD,
    semantic_credit_factor: float = DEFAULT_SEMANTIC_CREDIT_FACTOR,
    include_ats: bool = True,
    top_evidence_k: int = 5,
) -> tuple[MatchResult, SkillGapDetail]:
    """Match a parsed resume against a JobSpec and return (MatchResult, SkillGapDetail).

    Runs strictly in memory using `clean_text` and `sections`. Never produces
    automated accept/reject decisions; intended strictly as decision support.
    """
    tax = taxonomy if taxonomy is not None else get_default_taxonomy()
    base_weights = validate_weights(weights)
    enriched = _resolve_profile(parsed, profile, tax)
    resume_obj = enriched.parsed_resume
    res_text = resume_obj.clean_text or resume_obj.raw_text
    jd_text = job_spec.clean_text or job_spec.raw_text

    extra_notes: list[str] = []

    # 1. Semantic similarity (optional CPU MiniLM encoder; strictly clamped [0, 100]).
    semantic_active = True
    if encoder is None:
        semantic_score = 0.0
        semantic_active = False
        extra_notes.append(
            "Semantic embedding encoder not provided; running offline without dense semantic score."
        )
    elif not res_text.strip() or not jd_text.strip():
        semantic_score = 0.0
        semantic_active = not renormalize_missing
        extra_notes.append("Blank resume or JD text; semantic similarity set to 0.0.")
    else:
        res_vec, jd_vec = encoder.encode_documents([res_text, jd_text])
        cos_sim = cosine_similarity_vectors(res_vec, jd_vec)
        semantic_score = round(clamp_score(max(0.0, cos_sim) * 100.0), 2)

    # 2. Skill overlap & gap analysis (exact priority, optional semantic fallback >= 0.72).
    skill_score, skill_detail, skill_notes = analyze_skill_gap(
        resume_obj.extracted_skills,
        job_spec,
        skill_matches=enriched.skill_matches,
        encoder=encoder,
        taxonomy=tax,
        semantic_threshold=semantic_skill_threshold,
        semantic_credit_factor=semantic_credit_factor,
    )
    skill_active = bool(skill_detail.skill_categories)
    if not skill_active and renormalize_missing:
        extra_notes.append(
            "No taxonomy skills detected in job description; skill weight redistributed."
        )
    else:
        extra_notes.extend(skill_notes)

    # 3. Lexical similarity (pair-local TF-IDF cosine, zero corpus leakage).
    lex_score = lexical_similarity(res_text, jd_text)

    # 4. Experience relevance (never fabricates missing resume years).
    exp_score_raw, exp_note = score_experience_relevance(
        resume_obj.estimated_years_experience,
        job_spec.min_years_experience,
        missing_policy=missing_experience_policy,
    )
    experience_active = exp_score_raw is not None
    exp_score = clamp_score(exp_score_raw) if exp_score_raw is not None else 0.0

    # Determine effective weights transparently.
    if renormalize_missing:
        active_keys: list[str] = ["lexical"]
        if skill_active:
            active_keys.append("skill")
        if semantic_active:
            active_keys.append("semantic")
        if experience_active:
            active_keys.append("experience")
        weights_used = renormalize_active_weights(base_weights, active_keys)
    else:
        weights_used = base_weights

    component_scores = {
        "semantic": semantic_score,
        "skill": skill_score,
        "lexical": lex_score,
        "experience": round(exp_score, 2),
    }
    overall_score = compute_hybrid_score(component_scores, weights_used)

    # 5. Optional auxiliary ML role prediction (never alters score or gates candidates).
    predicted_roles: list[tuple[str, float]] = []
    if role_classifier is not None and res_text.strip():
        predicted_roles = role_classifier.predict_top_k(res_text, k=3)

    # 6. Evidence pairs & transparent notes.
    evidence_pairs = extract_evidence_pairs(
        resume_obj,
        job_spec,
        encoder=encoder,
        top_k=top_evidence_k,
    )
    notes = build_match_notes(
        overall_score=overall_score,
        component_scores=component_scores,
        weights_used=weights_used,
        skill_detail=skill_detail,
        experience_note=exp_note,
        extra_notes=extra_notes,
        has_role_prediction=bool(predicted_roles),
    )

    # 7. Optional transparent heuristic ATS-readiness report.
    ats_report = None
    if include_ats:
        ats_report = evaluate_ats_readiness(
            resume_obj,
            job_spec=job_spec,
            skill_gap=skill_detail.result,
            lexical_score=lex_score,
            weights=ats_weights,
            semantic_credit_factor=semantic_credit_factor,
        )

    result = MatchResult(
        overall_score=overall_score,
        semantic_score=semantic_score,
        skill_score=skill_score,
        lexical_score=lex_score,
        experience_score=round(exp_score, 2),
        weights_used={k: round(v, 4) for k, v in weights_used.items()},
        predicted_role_categories=predicted_roles,
        skill_gap=skill_detail.result,
        ats_report=ats_report,
        top_evidence_pairs=evidence_pairs,
        notes=notes,
    )
    return result, skill_detail


def match_resume_to_job(
    parsed: ParsedResume,
    job_spec: JobSpec,
    *,
    profile: EnrichedResumeProfile | None = None,
    encoder: EmbeddingEncoder | None = None,
    role_classifier: RoleClassifier | None = None,
    taxonomy: SkillTaxonomy | None = None,
    weights: Mapping[str, float] | None = None,
    ats_weights: Mapping[str, float] | None = None,
    renormalize_missing: bool = True,
    missing_experience_policy: MissingExperiencePolicy = "neutral",
    semantic_skill_threshold: float = DEFAULT_SEMANTIC_SKILL_THRESHOLD,
    semantic_credit_factor: float = DEFAULT_SEMANTIC_CREDIT_FACTOR,
    include_ats: bool = True,
    top_evidence_k: int = 5,
) -> MatchResult:
    """Match a parsed resume against a structured JobSpec with full explainability."""
    result, _ = match_resume_to_job_detailed(
        parsed,
        job_spec,
        profile=profile,
        encoder=encoder,
        role_classifier=role_classifier,
        taxonomy=taxonomy,
        weights=weights,
        ats_weights=ats_weights,
        renormalize_missing=renormalize_missing,
        missing_experience_policy=missing_experience_policy,
        semantic_skill_threshold=semantic_skill_threshold,
        semantic_credit_factor=semantic_credit_factor,
        include_ats=include_ats,
        top_evidence_k=top_evidence_k,
    )
    return result


def rank_resumes(
    resumes: Sequence[ParsedResume],
    job_spec: JobSpec,
    *,
    encoder: EmbeddingEncoder | None = None,
    role_classifier: RoleClassifier | None = None,
    taxonomy: SkillTaxonomy | None = None,
    weights: Mapping[str, float] | None = None,
    ats_weights: Mapping[str, float] | None = None,
    renormalize_missing: bool = True,
    missing_experience_policy: MissingExperiencePolicy = "neutral",
    include_ats: bool = True,
) -> list[tuple[int, MatchResult]]:
    """Rank multiple parsed resumes deterministically for human-in-the-loop review.

    Returns (original_index, MatchResult) sorted by overall_score desc, skill_score desc,
    source_filename asc, original_index asc.
    """
    scored: list[tuple[int, MatchResult]] = []
    for idx, parsed in enumerate(resumes):
        result = match_resume_to_job(
            parsed,
            job_spec,
            encoder=encoder,
            role_classifier=role_classifier,
            taxonomy=taxonomy,
            weights=weights,
            ats_weights=ats_weights,
            renormalize_missing=renormalize_missing,
            missing_experience_policy=missing_experience_policy,
            include_ats=include_ats,
        )
        scored.append((idx, result))

    scored.sort(
        key=lambda item: (
            -item[1].overall_score,
            -item[1].skill_score,
            resumes[item[0]].source_filename.lower(),
            item[0],
        )
    )
    return scored
