"""Offline unit and pipeline tests for Phase 3-BM1 matching evaluation utilities."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from resume_matcher.config import BENCHMARK_DIR, DEFAULT_MATCH_WEIGHTS, PROJECT_ROOT
from resume_matcher.embeddings import DEFAULT_EMBEDDING_DIM, EmbeddingEncoder
from resume_matcher.matching.evaluation import (
    SYNTHETIC_WARNING,
    bootstrap_spearman_ci,
    compute_mrr,
    compute_ndcg_at_k,
    compute_pair_dedup_hash,
    compute_pairwise_concordance,
    compute_ranking_metrics,
    compute_score_by_grade,
    compute_set_prf,
    evaluate_benchmark,
    validate_benchmark_file,
)

SCRIPTS_DIR = PROJECT_ROOT / "scripts"
PUBLIC_SYNTHETIC_JSONL = (
    PROJECT_ROOT / "data" / "public_synthetic" / "synthetic_resume_jd_pairs.jsonl"
)
TEMPLATE_JSONL = BENCHMARK_DIR / "resume_jd_benchmark_template.jsonl"


def _make_fake_encoder() -> EmbeddingEncoder:
    def _encode_backend(sentences: list[str], **kwargs: object) -> np.ndarray:
        rows: list[np.ndarray] = []
        for text in sentences:
            vec = np.zeros((DEFAULT_EMBEDDING_DIM,), dtype=np.float32)
            lower = text.lower()
            if any(k in lower for k in ("python", "scikit-learn", "mlflow", "spacy")):
                vec[0] += 3.0
            if any(k in lower for k in ("react", "typescript", "javascript", "css")):
                vec[1] += 3.0
            if any(k in lower for k in ("sql", "power bi", "tableau", "excel")):
                vec[2] += 3.0
            if any(k in lower for k in ("aws", "terraform", "kubernetes", "helm")):
                vec[3] += 3.0
            if any(k in lower for k in ("marketing", "seo", "copywriting")):
                vec[4] += 4.0
            digest = hashlib.sha256(lower.encode("utf-8")).digest()
            for idx in range(5, 13):
                vec[idx] = (digest[idx] / 255.0) * 0.05
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec /= norm
            rows.append(vec)
        return np.vstack(rows)

    class _Backend:
        def encode(self, sentences: list[str], **kwargs: object) -> np.ndarray:
            return _encode_backend(sentences, **kwargs)

    return EmbeddingEncoder(
        model_name="all-MiniLM-L6-v2",
        model_loader=lambda *args: _Backend(),
    )


def _make_valid_row(**overrides: object) -> dict[str, object]:
    resume = (
        "Experienced Python engineer building FastAPI services, SQL schemas, and "
        "automated testing workflows with Docker."
    )
    jd = (
        "Seeking a backend engineer with Python, FastAPI, SQL, Docker, and automated "
        "API testing experience."
    )
    base: dict[str, object] = {
        "pair_id": "TST-001",
        "resume_id": "R-01",
        "jd_id": "J-01",
        "role_family": "software_engineering",
        "resume_text": resume,
        "jd_text": jd,
        "jd_required_skills": ["python", "sql"],
        "jd_preferred_skills": ["docker"],
        "relevance_grade": 3,
        "annotator_rationale": "Strong overlap across core backend skills.",
        "source_type": "public_anonymized",
        "synthetic": False,
        "is_template": False,
        "provenance_note": "Unit test anonymized fixture.",
        "pii_checked": True,
        "dedup_hash": compute_pair_dedup_hash(resume, jd),
    }
    base.update(overrides)
    return base


def test_validate_existing_public_synthetic_and_template() -> None:
    syn_records, syn_report = validate_benchmark_file(PUBLIC_SYNTHETIC_JSONL)
    assert syn_report.valid is True
    assert syn_report.path == "data/public_synthetic/synthetic_resume_jd_pairs.jsonl"
    assert not Path(syn_report.path).is_absolute()
    assert syn_report.record_count == 40
    assert syn_report.dataset_classification == "synthetic_only"
    assert syn_report.unique_resumes == 8
    assert syn_report.unique_jds == 5
    assert syn_report.pii_flagged_records == 0
    assert SYNTHETIC_WARNING in syn_report.warnings
    assert len(syn_records) == 40

    tpl_records, tpl_report = validate_benchmark_file(TEMPLATE_JSONL)
    assert tpl_report.valid is True
    assert tpl_report.path == "data/benchmark/resume_jd_benchmark_template.jsonl"
    assert tpl_report.record_count == 4
    assert tpl_report.dataset_classification == "synthetic_only"
    assert len(tpl_records) == 4


def test_validate_benchmark_rejects_schema_hash_dup_and_strict_violations(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.jsonl"
    row_bool_grade = _make_valid_row(pair_id="TST-001", relevance_grade=True)
    row_extra = _make_valid_row(pair_id="TST-002", extra_field="nope")
    row_bad_hash = _make_valid_row(pair_id="TST-003", dedup_hash="0" * 64)
    row_dup_id = _make_valid_row(pair_id="TST-003")
    row_missing = _make_valid_row(pair_id="TST-004")
    del row_missing["annotator_rationale"]
    bad_file.write_text(
        "\n".join(
            json.dumps(r)
            for r in (row_bool_grade, row_extra, row_bad_hash, row_dup_id, row_missing)
        )
        + "\n",
        encoding="utf-8",
    )
    _, report = validate_benchmark_file(bad_file)
    assert report.valid is False
    joined = " | ".join(report.errors)
    assert "integer" in joined
    assert "extra_field" in joined
    assert "dedup_hash mismatch" in joined
    assert "duplicate pair_id" in joined
    assert "annotator_rationale" in joined

    pii_file = tmp_path / "pii_real.jsonl"
    pii_row = _make_valid_row(
        resume_text=(
            "Contact candidate at real.person@example.org for Python, FastAPI, SQL, "
            "and Docker backend engineering roles."
        ),
        dedup_hash=compute_pair_dedup_hash(
            "Contact candidate at real.person@example.org for Python, FastAPI, SQL, "
            "and Docker backend engineering roles.",
            str(_make_valid_row()["jd_text"]),
        ),
    )
    pii_file.write_text(json.dumps(pii_row) + "\n", encoding="utf-8")
    _, strict_report = validate_benchmark_file(pii_file, strict_real_world=True)
    assert strict_report.valid is False
    assert strict_report.path == "pii_real.jsonl"
    assert strict_report.pii_flagged_records == 1
    assert any("PII" in e for e in strict_report.errors)

    # Reused resume_id / jd_id with inconsistent text must fail validation.
    inconsistent_file = tmp_path / "inconsistent_ids.jsonl"
    alt_resume = (
        "Completely different frontend specialist working on React, TypeScript, "
        "accessibility, CSS architecture, and Playwright end-to-end tests."
    )
    alt_jd = (
        "Hiring a cloud platform engineer experienced with AWS, Terraform, Kubernetes, "
        "Helm, Prometheus monitoring, and Linux operations."
    )
    row_base = _make_valid_row(pair_id="TST-001")
    row_bad_res_id = _make_valid_row(
        pair_id="TST-002",
        resume_id="R-01",
        jd_id="J-02",
        resume_text=alt_resume,
        jd_text=alt_jd,
        dedup_hash=compute_pair_dedup_hash(alt_resume, alt_jd),
    )
    row_bad_jd_id = _make_valid_row(
        pair_id="TST-003",
        resume_id="R-02",
        jd_id="J-01",
        resume_text=alt_resume,
        jd_text=alt_jd,
        dedup_hash=compute_pair_dedup_hash(alt_resume, alt_jd),
    )
    inconsistent_file.write_text(
        "\n".join(json.dumps(r) for r in (row_base, row_bad_res_id, row_bad_jd_id)) + "\n",
        encoding="utf-8",
    )
    bad_records, bad_id_report = validate_benchmark_file(inconsistent_file)
    assert bad_id_report.valid is False
    id_errors = " | ".join(bad_id_report.errors)
    assert "resume_id 'R-01' reused with inconsistent resume_text" in id_errors
    assert "jd_id 'J-01' reused with inconsistent jd_text" in id_errors

    # evaluate_benchmark must also reject inconsistent reused IDs before cache reuse.
    with pytest.raises(ValueError, match="reused with inconsistent resume_text"):
        evaluate_benchmark(bad_records[:2], encoder=None, n_boot=10)
    with pytest.raises(ValueError, match="reused with inconsistent jd_text"):
        evaluate_benchmark([bad_records[0], bad_records[2]], encoder=None, n_boot=10)


def test_ranking_calibration_and_set_metrics_analytical() -> None:
    y_true = [3, 2, 1, 0]
    y_perfect = [90.0, 70.0, 40.0, 10.0]
    y_reverse = [10.0, 40.0, 70.0, 90.0]

    assert compute_ndcg_at_k(y_true, y_perfect, k=3) == pytest.approx(1.0)
    assert compute_ndcg_at_k(y_true, y_reverse, k=3) < 0.5
    assert compute_ndcg_at_k([0, 0], [10.0, 20.0]) is None

    # Tie-aware expected NDCG@k must be strictly permutation-invariant and not optimistic.
    tied_best_first = compute_ndcg_at_k([3, 2, 1, 0], [50.0, 50.0, 50.0, 50.0], k=3)
    tied_worst_first = compute_ndcg_at_k([0, 1, 2, 3], [50.0, 50.0, 50.0, 50.0], k=3)
    assert tied_best_first is not None and tied_worst_first is not None
    assert tied_best_first == pytest.approx(tied_worst_first, abs=1e-12)
    assert tied_best_first < 0.90  # Not inflated to 1.0 by descending input order

    # Exact closed-form expected value for a partial tie across cutoff k=2:
    # Scores [90, 50, 50] with rels [0, 3, 1]: rank 1 has gain 0, ranks 2-3 tie with mean gain 4.0.
    import math

    expected_dcg = (0.0 / math.log2(2)) + (4.0 / math.log2(3))
    expected_idcg = (7.0 / math.log2(2)) + (1.0 / math.log2(3))
    assert compute_ndcg_at_k([0, 3, 1], [90.0, 50.0, 50.0], k=2) == pytest.approx(
        expected_dcg / expected_idcg, abs=1e-12
    )
    assert compute_ndcg_at_k([0, 1, 3], [90.0, 50.0, 50.0], k=2) == pytest.approx(
        expected_dcg / expected_idcg, abs=1e-12
    )

    assert compute_mrr([0, 1, 2, 3], [50.0, 40.0, 30.0, 20.0], relevant_threshold=2) == pytest.approx(1 / 3)
    assert compute_mrr([0, 1], [10.0, 20.0], relevant_threshold=2) is None

    pw = compute_pairwise_concordance([3, 2, 1, 0], [90.0, 70.0, 40.0, 40.0])
    assert pw["total_pairs"] == 6
    assert pw["concordant"] == 5
    assert pw["ties"] == 1
    assert pw["concordance"] == pytest.approx((5 + 0.5) / 6, abs=1e-4)

    m = compute_ranking_metrics(
        y_true,
        y_perfect,
        group_ids=["J1", "J1", "J1", "J1"],
        n_boot=200,
        seed=42,
    )
    assert m["spearman_rho"] == pytest.approx(1.0)
    assert m["kendall_tau"] == pytest.approx(1.0)
    assert m["per_jd_ranking"]["mean_ndcg"]["@3"] == pytest.approx(1.0)
    assert m["per_jd_ranking"]["mean_mrr_grade_ge_2"] == pytest.approx(1.0)

    ci_a = bootstrap_spearman_ci(y_true, [80.0, 65.0, 50.0, 15.0], n_boot=100, seed=7)
    ci_b = bootstrap_spearman_ci(y_true, [80.0, 65.0, 50.0, 15.0], n_boot=100, seed=7)
    assert ci_a == ci_b

    # Constant scores return None cleanly without crashing.
    m_const = compute_ranking_metrics([1, 1, 1], [50.0, 50.0, 50.0], n_boot=50)
    assert m_const["spearman_rho"] is None
    assert m_const["kendall_tau"] is None

    sbg = compute_score_by_grade([0, 0, 3], [10.0, 30.0, 90.0])
    assert sbg["0"]["mean"] == pytest.approx(20.0)
    assert sbg["3"]["n"] == 1

    prf = compute_set_prf(["Python", "SQL", "Docker"], ["python", "sql", "kubernetes"])
    assert prf["tp"] == 2 and prf["fp"] == 1 and prf["fn"] == 1
    assert prf["f1"] == pytest.approx(2 / 3, abs=1e-4)


def test_evaluate_benchmark_on_public_synthetic_offline() -> None:
    records, report = validate_benchmark_file(PUBLIC_SYNTHETIC_JSONL)
    assert report.valid is True

    # Lexical / skill-only mode (encoder=None).
    lex_out = evaluate_benchmark(
        records,
        encoder=None,
        n_boot=100,
        seed=42,
    )
    assert lex_out["dataset_classification"] == "synthetic_only"
    assert lex_out["is_synthetic_pipeline_validation"] is True
    assert lex_out["disclaimer"] == SYNTHETIC_WARNING
    assert lex_out["record_count"] == 40
    assert lex_out["encoder_active"] is False
    assert "default_40_30_15_15" in lex_out["presets"]
    assert lex_out["presets"]["default_40_30_15_15"]["weights_config"] == DEFAULT_MATCH_WEIGHTS
    assert "semantic" not in lex_out["component_ablations"]
    assert {"skill", "lexical", "experience"} == set(lex_out["component_ablations"].keys())

    # No raw resume or JD text may leak into aggregate output.
    serialized = json.dumps(lex_out)
    assert "resume_text" not in serialized
    assert "jd_text" not in serialized
    assert "SYN-001" not in serialized

    # Hybrid mode with deterministic offline fake encoder.
    sem_out = evaluate_benchmark(
        records,
        encoder=_make_fake_encoder(),
        use_curated_jd_skills=True,
        n_boot=100,
        seed=42,
    )
    assert sem_out["encoder_active"] is True
    assert sem_out["use_curated_jd_skills"] is True
    assert "semantic" in sem_out["component_ablations"]
    rho = sem_out["presets"]["default_40_30_15_15"]["metrics"]["spearman_rho"]
    assert rho is not None and rho > 0.5


def test_benchmark_cli_scripts_and_classifier_split_guard(
    capsys: pytest.CaptureFixture[str],
) -> None:
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    import evaluate_matching_benchmark
    import validate_benchmark

    assert validate_benchmark.main([]) == 0
    val_payload = json.loads(capsys.readouterr().out)
    assert val_payload["valid"] is True
    assert val_payload["dataset_classification"] == "synthetic_only"

    assert evaluate_matching_benchmark.main(["--mode", "lexical", "--n-boot", "50"]) == 0
    eval_payload = json.loads(capsys.readouterr().out)
    assert eval_payload["runs"]["lexical"]["is_synthetic_pipeline_validation"] is True

    # Guardrail must refuse protected classifier split directories.
    with pytest.raises(ValueError, match="protected dataset directory"):
        validate_benchmark.main(["--benchmark", str(PROJECT_ROOT / "data" / "processed" / "test.csv")])
    with pytest.raises(ValueError, match="protected dataset directory"):
        evaluate_matching_benchmark.main(
            ["--benchmark", str(PROJECT_ROOT / "data" / "processed" / "val.csv")]
        )
