"""Deterministic offline unit and integration tests for Phase 4 matching and ATS."""

from __future__ import annotations

import hashlib
import math
from datetime import date

import numpy as np
import pytest

from resume_matcher.ats import ATS_DISCLAIMER, evaluate_ats_readiness
from resume_matcher.config import SAMPLES_DIR
from resume_matcher.embeddings import DEFAULT_EMBEDDING_DIM, EmbeddingEncoder
from resume_matcher.matching import (
    analyze_skill_gap,
    clamp_score,
    compute_hybrid_score,
    extract_evidence_pairs,
    lexical_similarity,
    match_resume_to_job,
    rank_resumes,
    renormalize_active_weights,
    score_experience_relevance,
    validate_weights,
)
from resume_matcher.nlp import build_enriched_profile, enrich_parsed_resume, parse_job_description
from resume_matcher.parsers import parse_resume_file
from resume_matcher.schemas import JobSpec, ParsedResume


class _FakeSemanticBackend:
    """Offline encoder fake giving deterministic domain/skill vectors."""

    def encode(self, sentences: list[str], **kwargs: object) -> np.ndarray:
        rows: list[np.ndarray] = []
        for text in sentences:
            vec = np.zeros((DEFAULT_EMBEDDING_DIM,), dtype=np.float32)
            lower = text.lower()
            if any(k in lower for k in ("python", "scikit-learn", "machine learning", "pytorch", "ml")):
                vec[0] += 3.0
            if any(k in lower for k in ("postgresql", "postgres", "sql", "database")):
                vec[1] += 3.0
            if any(k in lower for k in ("marketing", "brand", "campaign", "seo")):
                vec[2] += 4.0
            if any(k in lower for k in ("kubernetes", "k8s", "docker")):
                vec[3] += 3.0
            digest = hashlib.sha256(lower.encode("utf-8")).digest()
            for i in range(4, 12):
                vec[i] = (digest[i] / 255.0) * 0.05
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec /= norm
            rows.append(vec)
        return np.vstack(rows)


def _make_fake_encoder() -> EmbeddingEncoder:
    return EmbeddingEncoder(
        model_name="all-MiniLM-L6-v2",
        model_loader=lambda *args: _FakeSemanticBackend(),
    )


class _FakeRoleClassifier:
    def predict_top_k(self, text: str, k: int = 3) -> list[tuple[str, float]]:
        return [("INFORMATION-TECHNOLOGY", 0.72), ("ENGINEERING", 0.18), ("CONSULTANT", 0.06)][:k]


def test_weight_validation_renormalization_and_clamp() -> None:
    w = validate_weights()
    assert pytest.approx(sum(w.values()), abs=1e-9) == 1.0
    assert set(w) == {"semantic", "skill", "lexical", "experience"}

    scaled = validate_weights({"semantic": 4, "skill": 3, "lexical": 1.5, "experience": 1.5})
    assert scaled["semantic"] == pytest.approx(0.40)
    assert scaled["skill"] == pytest.approx(0.30)

    renorm = renormalize_active_weights(w, ["skill", "lexical"])
    assert renorm["semantic"] == 0.0
    assert renorm["experience"] == 0.0
    assert renorm["skill"] == pytest.approx(0.30 / 0.45)
    assert renorm["lexical"] == pytest.approx(0.15 / 0.45)

    assert all(v == 0.0 for v in renormalize_active_weights(w, []).values())

    assert clamp_score(-5.0) == 0.0
    assert clamp_score(120.5) == 100.0
    assert clamp_score(72.3) == 72.3
    with pytest.raises(ValueError):
        clamp_score(float("nan"))
    with pytest.raises(ValueError):
        validate_weights({})
    with pytest.raises(ValueError):
        validate_weights({"a": -0.5, "b": 1.0})
    with pytest.raises(ValueError):
        validate_weights({"a": 0.0, "b": 0.0})

    assert compute_hybrid_score({"a": 80.0, "b": 20.0}, {"a": 0.75, "b": 0.25}) == 65.0
    assert compute_hybrid_score({"a": 100.0, "b": 50.0}, {"a": 1.0, "b": 0.0}) == 100.0


def test_lexical_similarity_and_empty_inputs() -> None:
    assert lexical_similarity("", "Python SQL developer") == 0.0
    assert lexical_similarity("Python SQL", "") == 0.0
    assert lexical_similarity("the and of", "to in for") == 0.0
    high = lexical_similarity(
        "Python scikit-learn machine learning pipelines",
        "Python scikit-learn machine learning engineer",
    )
    low = lexical_similarity(
        "Retail store merchandising and fashion apparel",
        "Python scikit-learn machine learning engineer",
    )
    assert 0.0 <= low < high <= 100.0


def test_experience_relevance_policies_and_edge_cases() -> None:
    # Missing JD min -> renormalize (None).
    score, note = score_experience_relevance(3.0, None)
    assert score is None
    assert "redistributed" in note.lower()

    # Missing resume years -> never invent 0 or min years.
    s_neutral, n_neutral = score_experience_relevance(None, 3.0, missing_policy="neutral")
    assert s_neutral == 50.0
    assert "without inventing" in n_neutral.lower()

    s_renorm, _ = score_experience_relevance(None, 3.0, missing_policy="renormalize")
    assert s_renorm is None

    s_zero, _ = score_experience_relevance(None, 3.0, missing_policy="zero")
    assert s_zero == 0.0

    # Zero JD requirement, meets, exceeds by 5+, and below minimum.
    assert score_experience_relevance(0.0, 0.0)[0] == 100.0
    assert score_experience_relevance(3.0, 3.0)[0] == 100.0
    s_over, n_over = score_experience_relevance(9.0, 3.0)
    assert s_over == 100.0
    assert "exceeds" in n_over.lower()
    s_under, n_under = score_experience_relevance(1.5, 3.0)
    assert s_under == 50.0
    assert "gap" in n_under.lower()

    with pytest.raises(ValueError):
        score_experience_relevance(-1.0, 2.0)
    with pytest.raises(ValueError):
        score_experience_relevance(1.0, -2.0)


def test_skill_gap_exact_priority_semantic_threshold_and_provenance() -> None:
    enc = _make_fake_encoder()
    jd = JobSpec(
        title="Backend/ML Engineer",
        required_skills=["python", "Python", "postgresql", "kubernetes"],
        preferred_skills=["python", "docker", "rust"],  # Duplicate "python" must stay required only.
        all_skills=["python", "postgresql", "kubernetes", "docker", "rust"],
    )
    score, detail, notes = analyze_skill_gap(
        ["python", "sql", "k8s_unrelated_marketing_brand"],
        jd,
        encoder=enc,
        semantic_threshold=0.72,
    )
    assert 0.0 <= score <= 100.0
    # "python" matched exactly once in required tier (not duplicated in preferred).
    assert detail.matched_required == ("python", "postgresql") or "python" in detail.matched_required
    assert "python" not in detail.matched_preferred
    assert "python" not in detail.missing_preferred
    # "postgresql" aligns semantically with "sql" via fake backend (similarity >= 0.72).
    sem_jd = {m.jd_skill for m in detail.result.semantic_matches}
    assert "postgresql" in sem_jd
    assert "rust" in detail.missing_preferred
    assert detail.skill_categories["python"] == "technical"
    assert any("semantically" in n for n in notes)

    # Empty JD skills.
    empty_score, empty_detail, empty_notes = analyze_skill_gap(["python"], JobSpec())
    assert empty_score == 0.0
    assert empty_detail.missing_required == ()
    assert "no taxonomy skills" in empty_notes[0].lower()

    # General-only JD fallback (no required/preferred lists).
    gen_jd = JobSpec(all_skills=["python", "sql", "docker"])
    gen_score, gen_detail, _ = analyze_skill_gap(["python", "sql"], gen_jd)
    assert gen_score == pytest.approx(66.67, abs=0.05)
    assert gen_detail.matched_general == ("python", "sql")
    assert gen_detail.missing_general == ("docker",)

    # Invalid threshold/credit guards.
    with pytest.raises(ValueError):
        analyze_skill_gap(["python"], jd, semantic_threshold=1.5)
    with pytest.raises(ValueError):
        analyze_skill_gap(["python"], jd, semantic_credit_factor=-0.1)


def test_evidence_pairs_semantic_and_lexical_fallback() -> None:
    parsed = parse_resume_file(SAMPLES_DIR / "resumes" / "01_data_scientist_strong.txt")
    jd = parse_job_description(
        (SAMPLES_DIR / "jobs" / "01_ml_engineer.txt").read_text(encoding="utf-8")
    )

    lex_pairs = extract_evidence_pairs(parsed, jd, encoder=None, top_k=3)
    assert 1 <= len(lex_pairs) <= 3
    assert all(p["method"] == "lexical" for p in lex_pairs)
    assert all(0.0 <= float(p["similarity"]) <= 1.0 for p in lex_pairs)

    sem_pairs = extract_evidence_pairs(parsed, jd, encoder=_make_fake_encoder(), top_k=3)
    assert 1 <= len(sem_pairs) <= 3
    assert all(p["method"] == "semantic" for p in sem_pairs)

    assert extract_evidence_pairs(parsed, jd, top_k=0) == []
    assert extract_evidence_pairs(ParsedResume(), JobSpec()) == []


def test_ats_readiness_jd_aligned_standalone_and_edge_cases() -> None:
    parsed = parse_resume_file(SAMPLES_DIR / "resumes" / "01_data_scientist_strong.txt")
    jd = parse_job_description(
        (SAMPLES_DIR / "jobs" / "01_ml_engineer.txt").read_text(encoding="utf-8")
    )
    res_match = match_resume_to_job(
        parsed,
        jd,
        encoder=_make_fake_encoder(),
        include_ats=True,
    )
    ats_jd = res_match.ats_report
    assert ats_jd is not None
    assert ats_jd.disclaimer == ATS_DISCLAIMER
    assert set(ats_jd.category_scores) == {
        "parseability",
        "sections",
        "keywords",
        "impact",
        "readability",
    }
    assert 0.0 <= ats_jd.overall_score <= 100.0
    assert ats_jd.overall_score >= 60.0

    # Standalone mode (no JD) redistributes keyword weight cleanly.
    ats_solo = evaluate_ats_readiness(parsed)
    assert "keywords" not in ats_solo.category_scores
    assert 0.0 <= ats_solo.overall_score <= 100.0

    # Poor / garbled / empty / long resume edge cases.
    bad_resume = ParsedResume(
        source_filename="bad.pdf",
        file_type="pdf",
        page_count=5,
        clean_text="responsible for stuff\ufffd\ufffd\n" + ("worked on tasks " * 10),
        sections={},
        word_count=33,
        parse_warnings=["Scanned PDF image-only page detected."],
    )
    ats_bad = evaluate_ats_readiness(bad_resume, job_spec=jd)
    assert 0.0 <= ats_bad.overall_score < ats_jd.overall_score
    assert any(not c.passed for c in ats_bad.checks)

    empty_ats = evaluate_ats_readiness(ParsedResume())
    assert 0.0 <= empty_ats.overall_score <= 100.0

    with pytest.raises(ValueError):
        evaluate_ats_readiness(parsed, weights={})
    with pytest.raises(ValueError):
        evaluate_ats_readiness(parsed, weights={"parseability": -1.0})
    with pytest.raises(ValueError):
        evaluate_ats_readiness(parsed, weights={"parseability": 0.0})


def test_end_to_end_matching_ranking_and_determinism() -> None:
    enc = _make_fake_encoder()
    clf = _FakeRoleClassifier()
    ref = date(2025, 6, 1)

    res_strong = enrich_parsed_resume(
        parse_resume_file(SAMPLES_DIR / "resumes" / "01_data_scientist_strong.txt"),
        reference_date=ref,
    )
    res_fresher = enrich_parsed_resume(
        parse_resume_file(SAMPLES_DIR / "resumes" / "06_cs_graduate_fresher.txt"),
        reference_date=ref,
    )
    res_switcher = enrich_parsed_resume(
        parse_resume_file(SAMPLES_DIR / "resumes" / "07_career_switcher_qa_to_data.txt"),
        reference_date=ref,
    )
    res_mismatch = enrich_parsed_resume(
        parse_resume_file(SAMPLES_DIR / "resumes" / "08_marketing_mismatch_with_fictional_pii.txt"),
        reference_date=ref,
    )
    jd_ml = parse_job_description(
        (SAMPLES_DIR / "jobs" / "01_ml_engineer.txt").read_text(encoding="utf-8")
    )

    profile_strong = build_enriched_profile(
        parse_resume_file(SAMPLES_DIR / "resumes" / "01_data_scientist_strong.txt"),
        reference_date=ref,
    )
    m_with_profile = match_resume_to_job(
        profile_strong.parsed_resume,
        jd_ml,
        profile=profile_strong,
        encoder=enc,
        role_classifier=clf,  # type: ignore[arg-type]
    )
    assert m_with_profile.predicted_role_categories[0][0] == "INFORMATION-TECHNOLOGY"
    assert any("decision-support" in n.lower() for n in m_with_profile.notes)
    assert any("auxiliary ml context" in n.lower() for n in m_with_profile.notes)
    assert math.isfinite(m_with_profile.overall_score)
    assert pytest.approx(sum(m_with_profile.weights_used.values()), abs=1e-3) == 1.0

    # Deterministic repeated execution.
    m_repeat = match_resume_to_job(
        profile_strong.parsed_resume,
        jd_ml,
        profile=profile_strong,
        encoder=enc,
        role_classifier=clf,  # type: ignore[arg-type]
    )
    assert m_repeat.model_dump() == m_with_profile.model_dump()

    # Batch ranking places strong ML resume strictly above marketing mismatch.
    resumes = [res_mismatch, res_fresher, res_strong, res_switcher]
    ranked = rank_resumes(resumes, jd_ml, encoder=enc)
    assert len(ranked) == 4
    ranked_indices = [idx for idx, _ in ranked]
    assert ranked_indices[0] == 2  # res_strong first
    assert ranked_indices[-1] == 0  # res_mismatch last
    scores = [m.overall_score for _, m in ranked]
    assert scores == sorted(scores, reverse=True)
    for _, res in ranked:
        for val in (
            res.overall_score,
            res.semantic_score,
            res.skill_score,
            res.lexical_score,
            res.experience_score,
        ):
            assert math.isfinite(val)
            assert 0.0 <= val <= 100.0

    # Empty resume vs JD without crashing; offline mode without encoder renormalizes weights.
    offline_empty = match_resume_to_job(ParsedResume(), jd_ml, encoder=None)
    assert offline_empty.weights_used["semantic"] == 0.0
    assert offline_empty.overall_score <= 50.0
    assert pytest.approx(sum(offline_empty.weights_used.values()), abs=1e-3) == 1.0
    assert match_resume_to_job(
        res_strong, jd_ml, encoder=None, renormalize_missing=False
    ).weights_used["semantic"] == pytest.approx(0.40)


def test_step2_empty_jd_renorm_ats_parity_dedup_one_to_one_and_metric_regex() -> None:
    from resume_matcher.matching import match_resume_to_job_detailed
    from resume_matcher.schemas import SkillGapResult, SkillMatch

    # 1. Empty JD skills -> skill weight redistributed cleanly when renormalize_missing=True.
    parsed_res = ParsedResume(
        clean_text="Experienced specialist leading operations and stakeholder strategy.",
        extracted_skills=["python"],
    )
    empty_jd = JobSpec(title="Generalist", clean_text="Leading operations and strategy.")
    m_renorm = match_resume_to_job(parsed_res, empty_jd, encoder=None, renormalize_missing=True)
    assert m_renorm.weights_used["skill"] == 0.0
    assert m_renorm.weights_used["lexical"] == pytest.approx(1.0)
    assert any("skill weight redistributed" in n.lower() for n in m_renorm.notes)

    m_keep = match_resume_to_job(parsed_res, empty_jd, encoder=None, renormalize_missing=False)
    assert m_keep.weights_used["skill"] == pytest.approx(0.30)

    # 2 & 3. ATS case-insensitive/tier dedup and discounted semantic skill credit parity.
    dedup_jd = JobSpec(
        title="Engineer",
        required_skills=["Python", "python", "  SQL  "],
        preferred_skills=["PYTHON", "Docker"],
        all_skills=["python", "sql", "docker"],
    )
    gap = SkillGapResult(
        exact_matches=[
            SkillMatch(jd_skill="python", resume_skill="python", similarity=1.0, match_type="exact", tier="required"),
        ],
        semantic_matches=[
            SkillMatch(jd_skill="sql", resume_skill="postgresql", similarity=0.80, match_type="semantic", tier="required"),
        ],
        missing_preferred=["docker"],
    )
    ats_discounted = evaluate_ats_readiness(
        parsed_res, job_spec=dedup_jd, skill_gap=gap, lexical_score=50.0, semantic_credit_factor=0.70
    )
    ats_full = evaluate_ats_readiness(
        parsed_res, job_spec=dedup_jd, skill_gap=gap, lexical_score=50.0, semantic_credit_factor=1.0
    )
    req_item = next(c for c in ats_discounted.checks if c.name == "Required JD skill coverage")
    pref_item = next(c for c in ats_discounted.checks if c.name == "Preferred JD skill coverage")
    # Normalized req_total=2 (python, sql), pref_total=1 (docker only).
    assert "2/2 required" in req_item.detail
    assert req_item.score == pytest.approx((1.0 + 0.70 * 0.80) / 2.0, abs=1e-3)
    assert "0/1 preferred" in pref_item.detail
    assert ats_discounted.category_scores["keywords"] < ats_full.category_scores["keywords"]

    # 4. Global greedy 1-to-1 semantic matching prevents double-counting one resume skill.
    multi_jd = JobSpec(required_skills=["kubernetes", "docker"], all_skills=["kubernetes", "docker"])
    _, one_to_one_detail, _ = analyze_skill_gap(
        ["k8s"],
        multi_jd,
        encoder=_make_fake_encoder(),
        semantic_threshold=0.72,
    )
    assert len(one_to_one_detail.result.semantic_matches) == 1
    assert len(one_to_one_detail.missing_required) == 1

    # 5. match_resume_to_job_detailed matches match_resume_to_job identically.
    detailed_res, detailed_gap = match_resume_to_job_detailed(parsed_res, dedup_jd, encoder=None)
    plain_res = match_resume_to_job(parsed_res, dedup_jd, encoder=None)
    assert detailed_res.model_dump() == plain_res.model_dump()
    assert detailed_gap.result.model_dump() == plain_res.skill_gap.model_dump()

    # 8. Tightened quantified metric regex rejects stray space-separated number+letter.
    no_metric_res = ParsedResume(
        clean_text="EXPERIENCE\n- Reviewed section 10 b and room 4 m with peers during term 2 k.",
        sections={"experience": "- Reviewed section 10 b and room 4 m with peers during term 2 k."},
    )
    metric_res = ParsedResume(
        clean_text="EXPERIENCE\n- Scaled service to 50k+ users and saved $1.2M annually.",
        sections={"experience": "- Scaled service to 50k+ users and saved $1.2M annually."},
    )
    no_m_item = next(c for c in evaluate_ats_readiness(no_metric_res).checks if c.name == "Quantified outcomes/metrics")
    yes_m_item = next(c for c in evaluate_ats_readiness(metric_res).checks if c.name == "Quantified outcomes/metrics")
    assert no_m_item.score == 0.0
    assert yes_m_item.score > 0.0
