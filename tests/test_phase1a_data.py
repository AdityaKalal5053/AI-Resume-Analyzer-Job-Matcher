"""Phase 1A validation tests for taxonomy, synthetic samples, and benchmark template."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from validate_samples import validate_samples_and_template  # noqa: E402
from validate_taxonomy import validate_taxonomy_files  # noqa: E402


def test_taxonomy_integrity_and_metadata() -> None:
    stats = validate_taxonomy_files()
    assert stats["total_skills"] >= 200
    assert stats["total_aliases"] >= 100
    assert stats["exact_match_only_count"] > 0
    assert stats["verified_external_uris"] == 0
    assert set(stats["counts_by_skill_type"].keys()) == {"technical", "soft", "tool", "domain"}


def test_taxonomy_ambiguous_skills_are_guarded() -> None:
    taxonomy_path = PROJECT_ROOT / "data" / "taxonomy" / "skills_taxonomy.json"
    skills = json.loads(taxonomy_path.read_text(encoding="utf-8"))
    by_name = {s["canonical_name"].lower(): s for s in skills}

    for token in ("r", "c", "go", "sql", "ai", "ml", "git", "aws", "gcp", "api"):
        if token in by_name:
            assert by_name[token]["exact_match_only"] is True, (
                f"Ambiguous skill {token!r} must enforce exact_match_only=True"
            )


def test_samples_and_manifest_integrity() -> None:
    stats = validate_samples_and_template()
    assert stats["resume_count"] == 8
    assert stats["job_count"] == 5
    assert "SYN-RES-08" in stats["fictional_pii_samples"]
    assert all(wc >= 80 for wc in stats["resume_word_counts"].values())
    assert all(wc >= 80 for wc in stats["job_word_counts"].values())


def test_benchmark_template_schema_and_synthetic_flags() -> None:
    stats = validate_samples_and_template()
    assert stats["benchmark_template_rows"] == 4
    assert stats["benchmark_template_grades"] == {0: 1, 1: 1, 2: 1, 3: 1}


def test_benchmark_template_no_fabricated_real_records() -> None:
    template_path = PROJECT_ROOT / "data" / "benchmark" / "resume_jd_benchmark_template.jsonl"
    rows = [
        json.loads(line)
        for line in template_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for row in rows:
        assert row["synthetic"] is True
        assert row["is_template"] is True
        assert row["source_type"] == "synthetic_template"
        assert row["relevance_grade"] in {0, 1, 2, 3}


def test_validator_rejects_alias_collision(tmp_path: Path) -> None:
    tax = [
        {
            "skill_id": "SKL-0001",
            "canonical_name": "python",
            "display_name": "Python",
            "skill_type": "technical",
            "domain_group": "programming_language",
            "role_families": ["software_engineering"],
            "aliases": ["py"],
            "exact_match_only": True,
            "case_sensitive_aliases": [],
            "reference_framework": "test",
            "reference_uri": None,
            "notes": "",
        },
        {
            "skill_id": "SKL-0002",
            "canonical_name": "pytest",
            "display_name": "pytest",
            "skill_type": "tool",
            "domain_group": "testing",
            "role_families": ["qa_testing"],
            "aliases": ["py"],
            "exact_match_only": True,
            "case_sensitive_aliases": [],
            "reference_framework": "test",
            "reference_uri": None,
            "notes": "",
        },
    ]
    meta = {
        "total_skills": 2,
        "total_aliases": 2,
        "exact_match_only_count": 2,
        "verified_external_uris": 0,
        "counts_by_skill_type": {"technical": 1, "tool": 1},
    }
    tax_path = tmp_path / "skills_taxonomy.json"
    meta_path = tmp_path / "taxonomy_metadata.json"
    tax_path.write_text(json.dumps(tax), encoding="utf-8")
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(ValueError, match="collides"):
        validate_taxonomy_files(tax_path, meta_path)
