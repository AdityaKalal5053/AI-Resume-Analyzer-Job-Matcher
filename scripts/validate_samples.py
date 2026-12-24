"""Validate synthetic sample manifest, sample text files, and benchmark template.

Checks:
- data/samples/manifest.json exists and marks every entry synthetic=True.
- Every referenced resume and JD file exists, is UTF-8 readable, non-empty,
  and has distinct normalized content (no accidental duplicates).
- Fictional PII sample flag is accurately documented.
- data/benchmark/benchmark_schema.json is valid JSON.
- data/benchmark/resume_jd_benchmark_template.jsonl satisfies required fields,
  uses relevance_grade in {0, 1, 2, 3}, and explicitly marks synthetic=True
  and is_template=True on every template row.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"
MANIFEST_PATH = SAMPLES_DIR / "manifest.json"
BENCHMARK_SCHEMA_PATH = PROJECT_ROOT / "data" / "benchmark" / "benchmark_schema.json"
BENCHMARK_TEMPLATE_PATH = PROJECT_ROOT / "data" / "benchmark" / "resume_jd_benchmark_template.jsonl"

REQUIRED_BENCHMARK_FIELDS = {
    "pair_id",
    "resume_id",
    "jd_id",
    "role_family",
    "resume_text",
    "jd_text",
    "jd_required_skills",
    "jd_preferred_skills",
    "relevance_grade",
    "annotator_rationale",
    "source_type",
    "synthetic",
    "is_template",
    "provenance_note",
    "pii_checked",
    "dedup_hash",
}


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def validate_samples_and_template(
    samples_dir: Path = SAMPLES_DIR,
    manifest_path: Path = MANIFEST_PATH,
    benchmark_schema_path: Path = BENCHMARK_SCHEMA_PATH,
    benchmark_template_path: Path = BENCHMARK_TEMPLATE_PATH,
) -> dict[str, object]:
    """Validate synthetic samples, manifest, and benchmark template."""
    errors: list[str] = []

    if not manifest_path.exists():
        raise ValueError(f"Missing manifest: {manifest_path}")
    if not benchmark_schema_path.exists():
        raise ValueError(f"Missing benchmark schema: {benchmark_schema_path}")
    if not benchmark_template_path.exists():
        raise ValueError(f"Missing benchmark template: {benchmark_template_path}")

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    with benchmark_schema_path.open("r", encoding="utf-8") as f:
        schema = json.load(f)

    if not isinstance(schema, dict) or schema.get("type") != "object":
        errors.append("benchmark_schema.json must be a JSON Schema object.")

    if manifest.get("dataset_synthetic") is not True:
        errors.append("manifest.json must set dataset_synthetic=true.")

    resumes = manifest.get("resumes", [])
    jobs = manifest.get("jobs", [])
    if len(resumes) != 8:
        errors.append(f"Expected 8 synthetic resumes in manifest, found {len(resumes)}.")
    if len(jobs) != 5:
        errors.append(f"Expected 5 synthetic jobs in manifest, found {len(jobs)}.")

    seen_ids: set[str] = set()
    seen_hashes: dict[str, str] = {}
    resume_word_counts: dict[str, int] = {}
    job_word_counts: dict[str, int] = {}
    fictional_pii_samples: list[str] = []

    for group_name, entries, wc_map in (
        ("resumes", resumes, resume_word_counts),
        ("jobs", jobs, job_word_counts),
    ):
        for entry in entries:
            item_id = str(entry.get("id", "")).strip()
            rel_path = str(entry.get("path", "")).strip()
            if not item_id or item_id in seen_ids:
                errors.append(f"{group_name}: missing or duplicate id {item_id!r}")
            seen_ids.add(item_id)

            if entry.get("synthetic") is not True:
                errors.append(f"{item_id}: must explicitly set synthetic=true.")

            full_path = samples_dir / rel_path
            if not full_path.exists():
                errors.append(f"{item_id}: file not found: {full_path}")
                continue

            content = full_path.read_text(encoding="utf-8")
            norm = normalize_text(content)
            if len(norm) < 100:
                errors.append(f"{item_id}: content too short ({len(norm)} chars).")

            digest = sha256_text(norm)
            if digest in seen_hashes:
                errors.append(f"{item_id}: duplicate content matches {seen_hashes[digest]}.")
            seen_hashes[digest] = item_id

            wc_map[item_id] = len(content.split())

            if entry.get("contains_fictional_pii") is True:
                fictional_pii_samples.append(item_id)
                if "example.com" not in content.lower() and "555-" not in content:
                    errors.append(
                        f"{item_id}: marked contains_fictional_pii=true but missing safe example.com/555- markers."
                    )

    # Ensure no extra unexpected .txt files exist in resumes/ or jobs/
    listed_paths = {str(Path(e["path"]).as_posix()) for e in (resumes + jobs)}
    for subdir in ("resumes", "jobs"):
        folder = samples_dir / subdir
        if folder.exists():
            for txt_file in sorted(folder.glob("*.txt")):
                rel = txt_file.relative_to(samples_dir).as_posix()
                if rel not in listed_paths:
                    errors.append(f"Unlisted sample file not in manifest: {rel}")

    # Validate benchmark template JSONL
    grade_counts: Counter[int] = Counter()
    template_ids: set[str] = set()
    lines = [
        line.strip()
        for line in benchmark_template_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not lines:
        errors.append("resume_jd_benchmark_template.jsonl is empty.")

    for line_no, raw_line in enumerate(lines, start=1):
        try:
            row = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            errors.append(f"Template line {line_no}: invalid JSON: {exc}")
            continue

        missing = REQUIRED_BENCHMARK_FIELDS - set(row.keys())
        if missing:
            errors.append(f"Template line {line_no}: missing fields {sorted(missing)}")
            continue

        pair_id = row["pair_id"]
        if pair_id in template_ids:
            errors.append(f"Template line {line_no}: duplicate pair_id {pair_id!r}")
        template_ids.add(pair_id)

        if row["synthetic"] is not True:
            errors.append(f"{pair_id}: template record must set synthetic=true.")
        if row["is_template"] is not True:
            errors.append(f"{pair_id}: template record must set is_template=true.")

        grade = row["relevance_grade"]
        if not isinstance(grade, int) or grade not in {0, 1, 2, 3}:
            errors.append(f"{pair_id}: invalid relevance_grade {grade!r} (expected 0..3).")
        else:
            grade_counts[grade] += 1

        if not row["resume_text"].strip() or not row["jd_text"].strip():
            errors.append(f"{pair_id}: resume_text and jd_text must be non-empty.")

        expected_hash = sha256_text(
            normalize_text(row["resume_text"]) + "||" + normalize_text(row["jd_text"])
        )
        if row["dedup_hash"] != expected_hash:
            errors.append(f"{pair_id}: dedup_hash mismatch (expected {expected_hash}).")

    if errors:
        formatted = "\n".join(f"  - {e}" for e in errors)
        raise ValueError(f"Sample/template validation failed with {len(errors)} error(s):\n{formatted}")

    return {
        "resume_count": len(resumes),
        "job_count": len(jobs),
        "resume_word_counts": resume_word_counts,
        "job_word_counts": job_word_counts,
        "fictional_pii_samples": fictional_pii_samples,
        "benchmark_template_rows": len(lines),
        "benchmark_template_grades": dict(sorted(grade_counts.items())),
    }


def main() -> int:
    try:
        stats = validate_samples_and_template()
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print("SAMPLES & BENCHMARK TEMPLATE VALIDATION: PASSED")
    print(f"Synthetic resumes: {stats['resume_count']}")
    print(f"Synthetic job descriptions: {stats['job_count']}")
    print(f"Fictional PII test samples: {stats['fictional_pii_samples']}")
    print(f"Resume word counts: {stats['resume_word_counts']}")
    print(f"Job word counts: {stats['job_word_counts']}")
    print(f"Benchmark template rows: {stats['benchmark_template_rows']}")
    print(f"Benchmark template grades: {stats['benchmark_template_grades']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
