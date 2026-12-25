"""Offline unit and privacy tests for Phase 3-BM2-C batch prep and QC scripts."""

from __future__ import annotations

import ast
import hashlib
import json
import sys
from pathlib import Path

import pytest

from resume_matcher.config import BENCHMARK_DIR, PROJECT_ROOT

SCRIPTS_DIR = PROJECT_ROOT / "scripts"
PREP_SCRIPT = SCRIPTS_DIR / "prepare_blind_annotation_batch.py"
QC_SCRIPT = SCRIPTS_DIR / "compute_annotation_qc.py"

_FORBIDDEN_IMPORTS = {
    "aiohttp",
    "datasets",
    "httpx",
    "huggingface_hub",
    "requests",
    "resume_matcher.embeddings",
    "resume_matcher.matching",
    "resume_matcher.ml",
    "sentence_transformers",
    "socket",
    "torch",
    "urllib",
}


def _import_scripts():
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    import compute_annotation_qc as qc
    import prepare_blind_annotation_batch as prep

    return prep, qc


def _make_pool_item(cid: str, fam: str, text: str) -> dict[str, object]:
    norm = " ".join(text.strip().lower().split())
    return {
        "candidate_id": cid,
        "role_family": fam,
        "title": f"{fam} title",
        "text": text,
        "word_count": len(text.split()),
        "text_sha256": hashlib.sha256(norm.encode("utf-8")).hexdigest(),
        "residual_pii_patterns": [],
        "source_row_id": f"src-{cid}",
    }


def _make_synthetic_pools() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    fams = ("data_science_ml", "software_engineering", "cloud_devops", "cross_domain")
    resumes: list[dict[str, object]] = []
    jds: list[dict[str, object]] = []
    r_idx = 1
    j_idx = 1
    for fam in fams:
        for n in range(6):
            resumes.append(
                _make_pool_item(
                    f"DW-RES-{r_idx:03d}",
                    fam,
                    f"Synthetic {fam} candidate profile #{n} with practical project delivery experience.",
                )
            )
            r_idx += 1
        for n in range(2):
            jds.append(
                _make_pool_item(
                    f"DW-JD-{j_idx:03d}",
                    fam,
                    f"Synthetic {fam} job posting #{n} seeking strong domain skills and ownership.",
                )
            )
            j_idx += 1
    return resumes, jds


def test_scripts_have_zero_network_or_model_imports() -> None:
    for script_path in (PREP_SCRIPT, QC_SCRIPT):
        tree = ast.parse(script_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in _FORBIDDEN_IMPORTS, alias.name
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in _FORBIDDEN_IMPORTS, node.module
                assert not node.module.startswith(
                    ("resume_matcher.matching", "resume_matcher.embeddings", "resume_matcher.ml")
                ), node.module


def test_private_path_confinement_rejects_tracked_dirs() -> None:
    prep, qc = _import_scripts()
    for forbidden in (
        BENCHMARK_DIR,
        PROJECT_ROOT / "data" / "public_synthetic",
        PROJECT_ROOT / "models",
    ):
        with pytest.raises(ValueError, match="data/benchmark/private"):
            prep._assert_private_path(forbidden)
        with pytest.raises(ValueError, match="data/benchmark/private"):
            qc._assert_private_path(forbidden)


def test_prepare_blind_batch_blinding_determinism_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    prep, _ = _import_scripts()
    resumes, jds = _make_synthetic_pools()

    pa1, pb1, prov1, sa1, sum1 = prep.prepare_blind_batch(
        resumes,
        jds,
        jds_per_family=2,
        candidates_per_jd=3,
        seed_pairs=42,
        seed_a=42,
        seed_b=43,
        skill_audit_count=6,
    )
    pa2, pb2, prov2, sa2, sum2 = prep.prepare_blind_batch(
        resumes,
        jds,
        jds_per_family=2,
        candidates_per_jd=3,
        seed_pairs=42,
        seed_a=42,
        seed_b=43,
        skill_audit_count=6,
    )
    assert pa1 == pa2 and pb1 == pb2 and prov1 == prov2 and sa1 == sa2 and sum1 == sum2
    assert sum1["pair_count"] == 24
    assert sum1["resumes_reused_across_jds"] == 0
    assert sum1["skill_audit_count"] == 6
    assert sum1["blind_no_model_scores"] is True
    assert sum1["blind_no_role_family_labels"] is True

    # Independent shuffle orders for annotator A vs B.
    assert [r["pair_id"] for r in pa1] != [r["pair_id"] for r in pb1]
    assert {r["pair_id"] for r in pa1} == {r["pair_id"] for r in pb1}

    # Strict blinding keys: zero role_family, source_row_id, candidate_id, or scores.
    expected_blind_keys = {"pair_id", "resume_text", "jd_text", "relevance_grade", "annotator_rationale"}
    for row in pa1:
        assert set(row.keys()) == expected_blind_keys
        assert row["relevance_grade"] is None
        assert row["annotator_rationale"] == ""

    # Skill-audit blind keys strictly limited.
    expected_sa_keys = {"item_id", "doc_type", "text", "expected_skills", "expected_years", "notes"}
    for item in sa1:
        assert set(item.keys()) == expected_sa_keys

    # CLI test strictly inside tmp_path (zero repo private dir access).
    fake_private = tmp_path / "private"
    monkeypatch.setattr(prep, "PRIVATE_BENCHMARK_DIR", fake_private)
    res_file = fake_private / "raw_candidates" / "resumes_pool.jsonl"
    jd_file = fake_private / "raw_candidates" / "jds_pool.jsonl"
    out_dir = fake_private / "annotation"
    res_file.parent.mkdir(parents=True)
    res_file.write_text("\n".join(json.dumps(r) for r in resumes) + "\n", encoding="utf-8")
    jd_file.write_text("\n".join(json.dumps(r) for r in jds) + "\n", encoding="utf-8")

    assert (
        prep.main(
            [
                "--resumes-pool",
                str(res_file),
                "--jds-pool",
                str(jd_file),
                "--output-dir",
                str(out_dir),
                "--candidates-per-jd",
                "3",
                "--skill-audit-count",
                "6",
            ]
        )
        == 0
    )
    cli_summary = json.loads(capsys.readouterr().out)
    assert cli_summary["pair_count"] == 24
    assert "practical project delivery" not in json.dumps(cli_summary)
    assert (out_dir / "annotator_a_blind.jsonl").exists()
    assert (out_dir / "annotator_b_blind.jsonl").exists()
    assert (out_dir / "pair_provenance_map.json").exists()
    assert (out_dir / "skill_audit_blind.jsonl").exists()


def test_compute_annotation_qc_metrics_privacy_and_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, qc = _import_scripts()

    # Perfect agreement -> kappa 1.0
    perfect = qc.compute_qc_metrics(
        {"RW-001": 0, "RW-002": 1, "RW-003": 2, "RW-004": 3},
        {"RW-001": 0, "RW-002": 1, "RW-003": 2, "RW-004": 3},
        qc_mode="inter_annotator",
    )
    assert perfect["quadratic_weighted_kappa"] == pytest.approx(1.0)
    assert perfect["meets_threshold"] is True
    assert perfect["exact_agreement_rate"] == pytest.approx(1.0)
    assert perfect["within_one_agreement_rate"] == pytest.approx(1.0)

    # Disagreement with both diff==1 and diff>=2 + per-family low_n_flag
    ga = {"RW-001": 3, "RW-002": 2, "RW-003": 1, "RW-004": 0, "RW-005": 3}
    gb = {"RW-001": 3, "RW-002": 1, "RW-003": 1, "RW-004": 2, "RW-005": 3}
    fam_map = {
        "RW-001": "data_science_ml",
        "RW-002": "data_science_ml",
        "RW-003": "cloud_devops",
        "RW-004": "cloud_devops",
        "RW-005": "cloud_devops",
    }
    dis = qc.compute_qc_metrics(ga, gb, qc_mode="intra_annotator", family_by_pair_id=fam_map)
    assert dis["qc_mode"] == "intra_annotator"
    assert dis["exact_agreement_rate"] == pytest.approx(0.6)
    assert dis["within_one_agreement_rate"] == pytest.approx(0.8)
    assert dis["disagreement_summary"]["adjudication_diff_1_pair_ids"] == ["RW-002"]
    assert dis["disagreement_summary"]["adjudication_mandatory_diff_ge_2_pair_ids"] == ["RW-004"]
    assert dis["confusion_matrix_4x4"][0][2] == 1
    assert dis["confusion_matrix_4x4"][2][1] == 1
    assert dis["per_family_disagreements"]["data_science_ml"]["low_n_flag"] is True

    # Degenerate constant identical grades -> None cleanly
    deg = qc.compute_qc_metrics({"RW-001": 2, "RW-002": 2}, {"RW-001": 2, "RW-002": 2})
    assert deg["quadratic_weighted_kappa"] is None
    assert deg["meets_threshold"] is None

    # Mismatched pair_ids & invalid qc_mode rejected
    with pytest.raises(ValueError, match="pair_id mismatch"):
        qc.compute_qc_metrics({"RW-001": 1}, {"RW-002": 1})
    with pytest.raises(ValueError, match="qc_mode"):
        qc.compute_qc_metrics({"RW-001": 1}, {"RW-001": 1}, qc_mode="bad")

    # CLI validation & zero raw text/rationale leak
    fake_private = tmp_path / "private_qc"
    monkeypatch.setattr(qc, "PRIVATE_BENCHMARK_DIR", fake_private)
    fake_private.mkdir(parents=True)
    fa = fake_private / "a.jsonl"
    fb = fake_private / "b.jsonl"
    fa.write_text(
        json.dumps({"pair_id": "RW-001", "resume_text": "SECRET_CV", "relevance_grade": 3, "annotator_rationale": "SECRET_NOTE"})
        + "\n"
        + json.dumps({"pair_id": "RW-002", "resume_text": "SECRET_CV2", "relevance_grade": 0, "annotator_rationale": "SECRET_NOTE2"})
        + "\n",
        encoding="utf-8",
    )
    fb.write_text(
        json.dumps({"pair_id": "RW-001", "relevance_grade": 3, "annotator_rationale": "OTHER"})
        + "\n"
        + json.dumps({"pair_id": "RW-002", "relevance_grade": 1, "annotator_rationale": "OTHER2"})
        + "\n",
        encoding="utf-8",
    )
    assert qc.main(["--annotator-a", str(fa), "--annotator-b", str(fb), "--mode", "inter_annotator"]) == 0
    out_json = json.loads(capsys.readouterr().out)
    serialized = json.dumps(out_json)
    assert "SECRET_CV" not in serialized
    assert "SECRET_NOTE" not in serialized
    assert out_json["qc_mode"] == "inter_annotator"

    # Reject bool grade
    f_bad = fake_private / "bad.jsonl"
    f_bad.write_text(json.dumps({"pair_id": "RW-001", "relevance_grade": True}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="integer in 0..3"):
        qc.main(["--annotator-a", str(f_bad), "--annotator-b", str(fb)])
