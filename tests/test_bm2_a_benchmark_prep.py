"""Offline unit and guardrail tests for Phase 3-BM2-A benchmark preparation."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

from resume_matcher.config import BENCHMARK_DIR, PROJECT_ROOT

SCRIPTS_DIR = PROJECT_ROOT / "scripts"
SAMPLER_PATH = SCRIPTS_DIR / "sample_djinni_benchmark_candidates.py"
SKILL_AUDIT_SCHEMA_PATH = BENCHMARK_DIR / "skill_audit_schema.json"
BENCHMARK_SCHEMA_V1_PATH = BENCHMARK_DIR / "benchmark_schema.json"

_FORBIDDEN_NETWORK_IMPORTS = {
    "aiohttp",
    "datasets",
    "http",
    "httpx",
    "huggingface_hub",
    "requests",
    "socket",
    "urllib",
    "urllib3",
}


def _import_sampler():
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    import sample_djinni_benchmark_candidates as sampler

    return sampler


def test_schemas_preserve_v1_and_define_skill_audit_contract() -> None:
    v1 = json.loads(BENCHMARK_SCHEMA_V1_PATH.read_text(encoding="utf-8"))
    assert v1["additionalProperties"] is False
    assert v1["properties"]["source_type"]["enum"] == [
        "synthetic_template",
        "synthetic_authored",
        "public_anonymized",
    ]
    assert "dedup_hash" in v1["required"]

    sa = json.loads(SKILL_AUDIT_SCHEMA_PATH.read_text(encoding="utf-8"))
    assert sa["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert sa["additionalProperties"] is False
    assert sa["properties"]["item_id"]["pattern"] == "^SA-[0-9]{3}$"
    assert sa["properties"]["doc_type"]["enum"] == ["resume", "jd"]
    assert sa["properties"]["expected_years"]["type"] == ["number", "null"]
    assert sa["properties"]["role_family"]["enum"] == v1["properties"]["role_family"]["enum"]
    assert set(sa["required"]) == set(sa["properties"].keys())


def test_sampler_has_zero_network_or_download_imports() -> None:
    tree = ast.parse(SAMPLER_PATH.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported.isdisjoint(_FORBIDDEN_NETWORK_IMPORTS), (
        f"Forbidden network imports found: {imported & _FORBIDDEN_NETWORK_IMPORTS}"
    )


def test_sampler_guardrails_block_tracked_outputs_and_classifier_splits() -> None:
    sampler = _import_sampler()

    # Tracked directories must be rejected for raw candidate output.
    for forbidden in (
        BENCHMARK_DIR,
        PROJECT_ROOT / "data" / "public_synthetic",
        PROJECT_ROOT / "models",
    ):
        with pytest.raises(ValueError, match="data/benchmark/private"):
            sampler._assert_private_output_dir(forbidden)

    # Private directory and its subdirectories must be accepted.
    sampler._assert_private_output_dir(BENCHMARK_DIR / "private")
    sampler._assert_private_output_dir(BENCHMARK_DIR / "private" / "raw_candidates")

    # Protected Phase 1B / 3C splits must be rejected for input reads.
    for split_path in (
        PROJECT_ROOT / "data" / "processed" / "val.csv",
        PROJECT_ROOT / "data" / "processed" / "test.csv",
        PROJECT_ROOT / "data" / "raw" / "opensporks_resumes_Resume.csv",
    ):
        with pytest.raises(ValueError, match="protected dataset directory"):
            sampler._assert_not_protected_split(split_path)


def test_sampler_scrub_classify_dedup_and_blind_dry_run(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sampler = _import_sampler()

    assert sampler.classify_role_family("Senior Machine Learning Engineer") == "data_science_ml"
    assert sampler.classify_role_family("Kubernetes DevOps Engineer") == "cloud_devops"
    assert sampler.classify_role_family("Frontend React Developer") == "frontend_fullstack"
    assert sampler.classify_role_family("QA Automation SDET") == "qa_testing"
    assert sampler.classify_role_family("Office Receptionist") == "cross_domain"

    scrubbed, residual = sampler.scrub_and_flag_record(
        "Salary: $5000\n"
        "Telegram: @fake_handle\n"
        "Location: Remote\n"
        "Email: synthetic.user@example.com\n"
        "Experienced Python engineer building FastAPI microservices with Docker and SQL."
    )
    assert "Salary:" not in scrubbed
    assert "Telegram:" not in scrubbed
    assert "Location:" not in scrubbed
    assert "synthetic.user@example.com" not in scrubbed
    assert "Python engineer" in scrubbed
    assert residual == {}

    # Synthetic in-memory fixture strictly in tmp_path (zero real-world records).
    base_cv = (
        "Backend software engineer with four years building Python FastAPI APIs, "
        "PostgreSQL databases, pytest suites, Docker containers, Redis caching, "
        "CI/CD pipelines, and observability metrics for high-availability services. "
        "Mentored junior engineers, led architecture reviews across agile teams, "
        "reduced API latency through query profiling, and maintained production "
        "deployments with automated rollback verification and clear incident runbooks."
    )
    dup_cv = "  " + base_cv.replace(" ", "  ") + "\n"
    ml_cv = (
        "Machine learning engineer experienced with Python, scikit-learn, pandas, "
        "NumPy, spaCy, Sentence Transformers, MLflow experiment tracking, feature "
        "engineering, Docker deployment, and SQL analytics on production datasets "
        "serving real-time ranking and classification workloads across multiple products. "
        "Collaborated closely with product managers to define offline evaluation "
        "metrics, run controlled experiments, and monitor model drift over time."
    )
    records = [
        {"source_row_id": "1", "title": "Python Backend Developer", "text": base_cv},
        {"source_row_id": "2", "title": "Python Backend Developer", "text": dup_cv},
        {"source_row_id": "3", "title": "ML Engineer", "text": ml_cv},
        {"source_row_id": "4", "title": "Short Profile", "text": "Too short profile text."},
    ]

    sample_a, summary_a = sampler.sample_candidate_pool(records, target_per_family=5, seed=42)
    sample_b, summary_b = sampler.sample_candidate_pool(records, target_per_family=5, seed=42)
    assert sample_a == sample_b
    assert summary_a == summary_b
    assert summary_a["sampled_count"] == 2
    assert summary_a["filter_stats"]["skipped_duplicate_text"] == 1
    assert summary_a["filter_stats"]["skipped_length_out_of_range"] == 1
    assert summary_a["blind_pool_no_model_scores"] is True
    for row in sample_a:
        assert "overall_score" not in row
        assert "skill_score" not in row
        assert "semantic_score" not in row

    # End-to-end CLI --dry-run using temp synthetic JSONL input.
    fake_input = tmp_path / "synthetic_resumes_pool.jsonl"
    fake_input.write_text(
        "\n".join(
            json.dumps({"id": r["source_row_id"], "Position": r["title"], "CV": r["text"]})
            for r in records
        )
        + "\n",
        encoding="utf-8",
    )
    exit_code = sampler.main(["--resumes-input", str(fake_input), "--dry-run", "--seed", "42"])
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["offline_only"] is True
    assert payload["dry_run"] is True
    assert payload["resumes"]["sampled_count"] == 2
    # Confirm dry-run did not leak raw text into stdout.
    assert "high-availability services" not in json.dumps(payload)


def test_private_bm2_output_paths_are_gitignored() -> None:
    targets = [
        "data/benchmark/private/raw_candidates/resumes_pool.jsonl",
        "data/benchmark/private/raw_candidates/jds_pool.jsonl",
        "data/benchmark/private/real_world_pairs.jsonl",
        "data/benchmark/private/skill_audit_subset.jsonl",
        "data/benchmark/private/regrade_blind_subset.jsonl",
    ]
    res = subprocess.run(
        ["git", "check-ignore", *targets],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    ignored = {line.strip().replace("\\", "/") for line in res.stdout.splitlines() if line.strip()}
    assert set(targets) == ignored


def test_load_local_records_preserves_unicode_line_separators(tmp_path: Path) -> None:
    sampler = _import_sampler()
    jsonl_path = tmp_path / "unicode_sep.jsonl"
    rec_2028 = {
        "id": "u1",
        "Position": "Backend Engineer",
        "CV": "Built Python APIs\u2028with FastAPI and PostgreSQL.",
    }
    rec_2029 = {
        "id": "u2",
        "Position": "ML Engineer",
        "CV": "Trained NLP pipelines\u2029using scikit-learn and Docker.",
    }
    with jsonl_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rec_2028, ensure_ascii=False) + "\n")
        f.write("\n")
        f.write(json.dumps(rec_2029, ensure_ascii=False) + "\n")

    loaded = sampler.load_local_records(
        jsonl_path,
        text_field="CV",
        title_field="Position",
        id_field="id",
    )
    assert len(loaded) == 2
    assert "\u2028" in loaded[0]["text"]
    assert "\u2029" in loaded[1]["text"]
    assert loaded[0]["source_row_id"] == "u1"
    assert loaded[1]["source_row_id"] == "u2"
