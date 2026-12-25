"""Offline unit and privacy tests for scripts/finalize_benchmark_dataset.py."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

from resume_matcher.config import BENCHMARK_DIR, PROJECT_ROOT

SCRIPTS_DIR = PROJECT_ROOT / "scripts"
FINALIZER_PATH = SCRIPTS_DIR / "finalize_benchmark_dataset.py"

_FORBIDDEN_IMPORTS = {
    "aiohttp",
    "datasets",
    "httpx",
    "huggingface_hub",
    "requests",
    "sentence_transformers",
    "socket",
    "torch",
    "urllib",
}


def _import_finalizer():
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    import finalize_benchmark_dataset as fin

    return fin


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _sha256_text(text: str) -> str:
    return hashlib.sha256(_norm(text).encode("utf-8")).hexdigest()


def _pair_hash(res_text: str, jd_text: str) -> str:
    return hashlib.sha256(f"{_norm(res_text)}||{_norm(jd_text)}".encode()).hexdigest()


def _write_jl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def test_finalizer_has_zero_network_or_model_imports() -> None:
    tree = ast.parse(FINALIZER_PATH.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in _FORBIDDEN_IMPORTS
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in _FORBIDDEN_IMPORTS
            assert not node.module.startswith(
                ("resume_matcher.matching", "resume_matcher.embeddings", "resume_matcher.ml")
            )


def test_finalizer_private_path_confinement() -> None:
    fin = _import_finalizer()
    for forbidden in (
        BENCHMARK_DIR,
        PROJECT_ROOT / "data" / "public_synthetic",
        PROJECT_ROOT / "models",
    ):
        with pytest.raises(ValueError, match="data/benchmark/private"):
            fin._assert_private_path(forbidden)


def test_lock_and_finalize_pairs_end_to_end_synthetic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fin = _import_finalizer()
    fake_private = tmp_path / "private"
    monkeypatch.setattr(fin, "PRIVATE_BENCHMARK_DIR", fake_private)
    ann_dir = fake_private / "annotation"

    res_1 = "Backend engineer with four years building Python FastAPI APIs, SQL databases, and Docker services."
    jd_1 = "Hiring a backend developer experienced with Python, FastAPI, PostgreSQL, pytest, and Docker deployment."
    res_2 = "Digital marketing specialist focused on SEO campaigns, copywriting, and brand strategy across channels."
    jd_2 = "Seeking a cloud DevOps engineer skilled in AWS, Terraform, Kubernetes, Helm, and CI/CD pipelines."

    rows_a = [
        {"pair_id": "RW-001", "resume_text": res_1, "jd_text": jd_1, "relevance_grade": 3, "annotator_rationale": "Strong overlap across core backend skills."},
        {"pair_id": "RW-002", "resume_text": res_2, "jd_text": jd_2, "relevance_grade": 0, "annotator_rationale": "Unrelated marketing domain vs cloud role."},
    ]
    rows_b = [
        {"pair_id": "RW-002", "resume_text": res_2, "jd_text": jd_2, "relevance_grade": 0, "annotator_rationale": "Zero cloud infrastructure overlap detected."},
        {"pair_id": "RW-001", "resume_text": res_1, "jd_text": jd_1, "relevance_grade": 2, "annotator_rationale": "Good fit but missing explicit pytest proof."},
    ]
    adj_rows = [
        {"pair_id": "RW-001", "resume_text": res_1, "jd_text": jd_1, "relevance_grade": 3, "annotator_rationale": "Adjudicated strong match on backend stack."},
        {"pair_id": "RW-002", "resume_text": res_2, "jd_text": jd_2, "relevance_grade": 0, "annotator_rationale": "Agreed clear domain mismatch (grade zero)."},
    ]
    prov = {
        "schema_version": "1.0.0",
        "integrity_disclosure": fin.OPTION_B_DISCLOSURE,
        "pairs": {
            "RW-001": {
                "resume_id": "DW-RES-001",
                "jd_id": "DW-JD-001",
                "role_family": "software_engineering",
                "resume_text_sha256": _sha256_text(res_1),
                "jd_text_sha256": _sha256_text(jd_1),
                "dedup_hash": _pair_hash(res_1, jd_1),
            },
            "RW-002": {
                "resume_id": "DW-RES-002",
                "jd_id": "DW-JD-002",
                "role_family": "cloud_devops",
                "resume_text_sha256": _sha256_text(res_2),
                "jd_text_sha256": _sha256_text(jd_2),
                "dedup_hash": _pair_hash(res_2, jd_2),
            },
        },
    }
    jd_skills = {
        "DW-JD-001": {"required": ["python", "fastapi"], "preferred": ["docker"]},
        "DW-JD-002": {"required": ["aws", "terraform", "kubernetes"], "preferred": ["helm"]},
    }

    fa = ann_dir / "annotator_a_graded.jsonl"
    fb = ann_dir / "annotator_b_graded.jsonl"
    fadj = ann_dir / "adjudicated.jsonl"
    fprov = ann_dir / "pair_provenance_map.json"
    flock = ann_dir / "grade_lock_hashes.json"
    fskills = ann_dir / "jd_skills.json"
    fout = ann_dir / "adjudicated_real_world_pairs.jsonl"

    _write_jl(fa, rows_a)
    _write_jl(fb, rows_b)
    _write_jl(fadj, adj_rows)
    fprov.write_text(json.dumps(prov, indent=2), encoding="utf-8")
    fskills.write_text(json.dumps(jd_skills, indent=2), encoding="utf-8")

    # Lock CLI succeeds and excludes raw text.
    assert fin.main(["lock", "--annotator-a", str(fa), "--annotator-b", str(fb), "--mode", "inter_annotator", "--output", str(flock)]) == 0
    lock_payload = json.loads(capsys.readouterr().out)
    assert lock_payload["qc_mode"] == "inter_annotator"
    assert lock_payload["cryptographically_linked_to_lfs_parquet"] is False
    assert "NOT cryptographically linked" in lock_payload["integrity_disclosure"]
    assert "Backend engineer" not in json.dumps(lock_payload)

    # Mode mismatch must be rejected (no conflating inter vs intra).
    with pytest.raises(ValueError, match="Lock qc_mode mismatch"):
        fin.finalize_pairs_dataset(fadj, fprov, flock, fa, fb, fout, qc_mode="intra_annotator")

    # Finalize pairs CLI succeeds & validates strictly against v1 schema.
    assert (
        fin.main(
            [
                "finalize-pairs",
                "--adjudicated",
                str(fadj),
                "--provenance-map",
                str(fprov),
                "--lock-file",
                str(flock),
                "--annotator-a",
                str(fa),
                "--annotator-b",
                str(fb),
                "--mode",
                "inter_annotator",
                "--jd-skills",
                str(fskills),
                "--output",
                str(fout),
            ]
        )
        == 0
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["valid"] is True
    assert summary["record_count"] == 2
    assert summary["grade_counts"] == {"0": 1, "3": 1}
    assert "Backend engineer" not in json.dumps(summary)
    assert "Adjudicated strong match" not in json.dumps(summary)

    # Tampered graded file invalidates lock.
    fa.write_text(fa.read_text(encoding="utf-8").replace("3", "1", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="no longer matches grade lock"):
        fin.finalize_pairs_dataset(fadj, fprov, flock, fa, fb, fout, qc_mode="inter_annotator")


def test_lock_rejects_incomplete_or_invalid_grades(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fin = _import_finalizer()
    fake_private = tmp_path / "private_bad"
    monkeypatch.setattr(fin, "PRIVATE_BENCHMARK_DIR", fake_private)
    fa = fake_private / "a.jsonl"
    fb = fake_private / "b.jsonl"
    flock = fake_private / "lock.json"

    _write_jl(fa, [{"pair_id": "RW-001", "relevance_grade": None, "annotator_rationale": "Missing grade here."}])
    _write_jl(fb, [{"pair_id": "RW-001", "relevance_grade": 2, "annotator_rationale": "Valid grade and rationale."}])
    with pytest.raises(ValueError, match="integer in 0..3"):
        fin.lock_graded_files(fa, fb, flock, qc_mode="inter_annotator")

    _write_jl(fa, [{"pair_id": "RW-001", "relevance_grade": True, "annotator_rationale": "Bool is not integer."}])
    with pytest.raises(ValueError, match="integer in 0..3"):
        fin.lock_graded_files(fa, fb, flock, qc_mode="inter_annotator")

    _write_jl(fa, [{"pair_id": "RW-001", "relevance_grade": 2, "annotator_rationale": "short"}])
    with pytest.raises(ValueError, match=">= 10 characters"):
        fin.lock_graded_files(fa, fb, flock, qc_mode="inter_annotator")


def test_finalize_skill_audit_joins_pool_and_validates_schema(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fin = _import_finalizer()
    fake_private = tmp_path / "private_sa"
    monkeypatch.setattr(fin, "PRIVATE_BENCHMARK_DIR", fake_private)

    cv_text = "Experienced Python and FastAPI backend developer building PostgreSQL services with Docker and pytest."
    jd_text = "Seeking a data scientist skilled in Python, scikit-learn, pandas, SQL, and MLflow tracking."
    res_pool = fake_private / "resumes_pool.jsonl"
    jd_pool = fake_private / "jds_pool.jsonl"
    annotated = fake_private / "skill_audit_annotated.jsonl"
    out = fake_private / "skill_audit_subset.jsonl"

    _write_jl(res_pool, [{"candidate_id": "DW-RES-010", "role_family": "software_engineering", "text": cv_text, "text_sha256": _sha256_text(cv_text)}])
    _write_jl(jd_pool, [{"candidate_id": "DW-JD-004", "role_family": "data_science_ml", "text": jd_text, "text_sha256": _sha256_text(jd_text)}])
    _write_jl(
        annotated,
        [
            {"item_id": "SA-001", "doc_type": "resume", "text": cv_text, "expected_skills": ["python", "fastapi", "postgresql", "docker", "pytest"], "expected_years": None, "notes": "No years stated."},
            {"item_id": "SA-002", "doc_type": "jd", "text": jd_text, "expected_skills": ["python", "scikit-learn", "pandas", "sql", "mlflow"], "expected_years": 2.0, "notes": "Synthetic test."},
        ],
    )

    summary = fin.finalize_skill_audit_dataset(annotated, res_pool, jd_pool, out)
    assert summary["valid"] is True
    assert summary["record_count"] == 2
    assert summary["doc_type_counts"] == {"jd": 1, "resume": 1}
    assert "Experienced Python" not in json.dumps(summary)

    # Unmatched text must fail closed.
    _write_jl(
        annotated,
        [{"item_id": "SA-001", "doc_type": "resume", "text": "Unmatched completely different resume text for negative validation test.", "expected_skills": [], "expected_years": None, "notes": ""}],
    )
    with pytest.raises(ValueError, match="not found in matching private pool"):
        fin.finalize_skill_audit_dataset(annotated, res_pool, jd_pool, out)
