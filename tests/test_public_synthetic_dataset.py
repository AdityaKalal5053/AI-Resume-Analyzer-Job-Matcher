"""Validation tests for the safe public synthetic dataset package."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from resume_matcher.security.pii import detect_pii_counts

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = PROJECT_ROOT / "data" / "public_synthetic"
SCHEMA_PATH = PROJECT_ROOT / "data" / "benchmark" / "benchmark_schema.json"

_FORBIDDEN_FICTIONAL_TOKENS = (
    "jordan taylor",
    "jordan.taylor@example.com",
    "555-0199",
    "123 example street",
    "sampletown",
    "01/01/1995",
    "linkedin.example.com",
    "portfolio.example.com",
)
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_URL_RE = re.compile(r"https?://|www\.", re.IGNORECASE)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _validate_against_schema(row: dict[str, object], schema: dict[str, object]) -> None:
    """Validate a single JSONL record strictly against benchmark_schema.json."""
    required = set(schema["required"])  # type: ignore[arg-type]
    props = schema["properties"]  # type: ignore[assignment]
    if schema.get("additionalProperties") is False:
        assert set(row.keys()) == required
    else:
        assert required.issubset(row.keys())

    type_map = {
        "string": str,
        "integer": int,
        "boolean": bool,
        "array": list,
    }
    for key, spec in props.items():  # type: ignore[union-attr]
        val = row[key]
        expected_type = spec["type"]
        if expected_type == "integer":
            assert isinstance(val, int) and not isinstance(val, bool), key
        else:
            assert isinstance(val, type_map[expected_type]), key

        if "enum" in spec:
            assert val in spec["enum"], (key, val)
        if "pattern" in spec:
            assert re.fullmatch(spec["pattern"], str(val)) is not None, (key, val)
        if "minLength" in spec:
            assert len(str(val)) >= spec["minLength"], key
        if "minimum" in spec:
            assert val >= spec["minimum"], key  # type: ignore[operator]
        if "maximum" in spec:
            assert val <= spec["maximum"], key  # type: ignore[operator]
        if expected_type == "array":
            assert all(isinstance(item, str) for item in val), key  # type: ignore[union-attr]


def test_public_synthetic_counts_schema_and_consistency() -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    resumes = _read_csv(PKG_DIR / "synthetic_resumes.csv")
    jobs = _read_csv(PKG_DIR / "synthetic_jobs.csv")
    csv_pairs = _read_csv(PKG_DIR / "synthetic_resume_jd_pairs.csv")
    jsonl_pairs = [
        json.loads(line)
        for line in (PKG_DIR / "synthetic_resume_jd_pairs.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]

    assert len(resumes) == 8
    assert len(jobs) == 5
    assert len(csv_pairs) == 40
    assert len(jsonl_pairs) == 40

    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    grades: Counter[int] = Counter()

    for rec in jsonl_pairs:
        _validate_against_schema(rec, schema)
        assert rec["synthetic"] is True
        assert rec["is_template"] is False
        assert rec["source_type"] == "synthetic_authored"
        assert rec["pii_checked"] is True
        assert "not real-world" in rec["provenance_note"].lower()

        expected_hash = _sha256(_normalize(rec["resume_text"]) + "||" + _normalize(rec["jd_text"]))
        assert rec["dedup_hash"] == expected_hash

        assert rec["pair_id"] not in seen_ids
        assert rec["dedup_hash"] not in seen_hashes
        seen_ids.add(rec["pair_id"])
        seen_hashes.add(rec["dedup_hash"])
        grades[rec["relevance_grade"]] += 1

    # All 4 rubric grades must be represented.
    assert set(grades.keys()) == {0, 1, 2, 3}
    assert sum(grades.values()) == 40

    # CSV <-> JSONL exact consistency.
    assert len(csv_pairs) == len(jsonl_pairs)
    for csv_row, json_row in zip(csv_pairs, jsonl_pairs, strict=True):
        assert csv_row["pair_id"] == json_row["pair_id"]
        assert csv_row["resume_id"] == json_row["resume_id"]
        assert csv_row["jd_id"] == json_row["jd_id"]
        assert csv_row["role_family"] == json_row["role_family"]
        assert int(csv_row["relevance_grade"]) == json_row["relevance_grade"]
        assert csv_row["dedup_hash"] == json_row["dedup_hash"]
        assert json.loads(csv_row["jd_required_skills_json"]) == json_row["jd_required_skills"]
        assert json.loads(csv_row["jd_preferred_skills_json"]) == json_row["jd_preferred_skills"]


def test_public_synthetic_zero_pii_and_formula_safety() -> None:
    resumes = _read_csv(PKG_DIR / "synthetic_resumes.csv")
    jobs = _read_csv(PKG_DIR / "synthetic_jobs.csv")
    csv_pairs = _read_csv(PKG_DIR / "synthetic_resume_jd_pairs.csv")
    jsonl_text = (PKG_DIR / "synthetic_resume_jd_pairs.jsonl").read_text(encoding="utf-8")

    # Verify SYN-RES-08 is stored redacted only.
    res08 = next(r for r in resumes if r["resume_id"] == "SYN-RES-08")
    assert res08["stored_redacted"] == "True"
    assert "[NAME_REDACTED]" in res08["resume_text"]
    assert "[EMAIL_REDACTED]" in res08["resume_text"]
    assert "[PHONE_REDACTED]" in res08["resume_text"]
    assert "[ADDRESS_REDACTED]" in res08["resume_text"]
    assert "[DOB_REDACTED]" in res08["resume_text"]

    # Zero real or fictional PII tokens across ALL published CSV/JSONL files.
    for filename in (
        "synthetic_resumes.csv",
        "synthetic_jobs.csv",
        "synthetic_resume_jd_pairs.csv",
        "synthetic_resume_jd_pairs.jsonl",
    ):
        raw = (PKG_DIR / filename).read_text(encoding="utf-8").lower()
        for token in _FORBIDDEN_FICTIONAL_TOKENS:
            assert token not in raw, f"Found {token!r} in {filename}"
        assert _EMAIL_RE.search(raw) is None, f"Email found in {filename}"
        assert _URL_RE.search(raw) is None, f"URL found in {filename}"

    for row in resumes:
        assert detect_pii_counts(row["resume_text"]) == {}, row["resume_id"]
    for row in jobs:
        assert detect_pii_counts(row["jd_text"]) == {}, row["jd_id"]
    assert detect_pii_counts(jsonl_text) == {}

    # Spreadsheet formula-injection guard on all CSV cells.
    for rows in (resumes, jobs, csv_pairs):
        for row in rows:
            for key, val in row.items():
                if val:
                    assert val[0] not in _FORMULA_PREFIXES, (key, val[:20])


def test_public_synthetic_readme_disclaims_non_real_world_usage() -> None:
    readme = (PKG_DIR / "README.md").read_text(encoding="utf-8").lower()
    assert "synthetic" in readme
    assert "not real-world" in readme
    assert "opensporks/resumes" in readme
