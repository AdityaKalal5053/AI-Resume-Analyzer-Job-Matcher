"""Offline stratified candidate sampler for Phase 3-BM2 (Djinni MIT corpus).

STRICT OFFLINE DESIGN (Phase 3-BM2-A):
- Contains ZERO network, download, or Hugging Face Hub imports.
- Reads ONLY pre-downloaded local ``.jsonl`` or ``.csv`` files (to be fetched
  in a separately approved Phase 3-BM2-B step with pinned revision SHAs and
  verified MIT license headers).
- Documented target datasets (metadata constants only; never downloaded here):
  * Resumes: ``lang-uk/recruitment-dataset-candidate-profiles-english`` (MIT)
  * JDs: ``lang-uk/recruitment-dataset-job-descriptions-english`` (MIT)
- Enforces writing output strictly inside gitignored ``data/benchmark/private/``.
- Refuses to read ``data/raw/`` or ``data/processed/`` (protects Phase 3C splits).
- Produces blind candidate pools with ZERO model scores attached to avoid
  annotation anchoring bias.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from resume_matcher.config import BENCHMARK_DIR, PROJECT_ROOT
from resume_matcher.security.pii import detect_pii_counts, redact_pii

DJINNI_RESUMES_REPO_ID = "lang-uk/recruitment-dataset-candidate-profiles-english"
DJINNI_JDS_REPO_ID = "lang-uk/recruitment-dataset-job-descriptions-english"
DECLARED_LICENSE = "MIT"

PRIVATE_BENCHMARK_DIR = BENCHMARK_DIR / "private"
DEFAULT_OUTPUT_DIR = PRIVATE_BENCHMARK_DIR / "raw_candidates"

_ROLE_FAMILY_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "data_science_ml",
        ("machine learning", "data scien", "deep learning", "nlp", "computer vision", "mlops", "ai engineer"),
    ),
    (
        "data_engineering",
        ("data engineer", "data analyst", "analytics engineer", "etl", "bigquery", "snowflake", "power bi", "tableau"),
    ),
    (
        "cloud_devops",
        ("devops", "sre", "site reliability", "platform engineer", "kubernetes", "terraform", "cloud engineer"),
    ),
    (
        "cybersecurity",
        ("security engineer", "cybersecurity", "infosec", "appsec", "soc analyst", "penetration test", "siem"),
    ),
    (
        "qa_testing",
        ("qa ", "quality assurance", "test automation", "sdet", "selenium", "cypress", "playwright"),
    ),
    (
        "frontend_fullstack",
        ("frontend", "front-end", "full stack", "fullstack", "full-stack", "react", "angular", "vue.js"),
    ),
    (
        "software_engineering",
        ("backend", "back-end", "software engineer", "software developer", "python developer", "java developer", "golang"),
    ),
    (
        "product_business",
        ("product manager", "project manager", "business analyst", "scrum master", "marketing", "sales"),
    ),
)

_DJINNI_NOISE_LINE_RE = re.compile(
    r"^\s*(?:salary|rate|hourly\s+rate|expected\s+salary|location|relocation|remote|english\s+level|"
    r"telegram|skype|discord|viber|whatsapp)\s*[:\-].*$",
    re.IGNORECASE,
)


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _text_sha256(text: str) -> str:
    return hashlib.sha256(_normalize_text(text).encode("utf-8")).hexdigest()


def _assert_not_protected_split(path: Path) -> None:
    resolved = path.resolve()
    forbidden_roots = (
        (PROJECT_ROOT / "data" / "raw").resolve(),
        (PROJECT_ROOT / "data" / "processed").resolve(),
    )
    for root in forbidden_roots:
        if resolved == root or resolved.is_relative_to(root):
            raise ValueError(
                f"Refusing to access protected dataset directory: {path.name}"
            )


def _assert_private_output_dir(output_dir: Path) -> None:
    resolved = output_dir.resolve()
    private_root = PRIVATE_BENCHMARK_DIR.resolve()
    if resolved != private_root and not resolved.is_relative_to(private_root):
        raise ValueError(
            "Output directory must reside strictly inside data/benchmark/private/ "
            "to keep raw real-world text gitignored."
        )


def classify_role_family(title: str, text: str = "") -> str:
    """Map a title/summary deterministically to one of the benchmark role families."""
    haystack = f" {title} {text[:300]} ".lower()
    for family, keywords in _ROLE_FAMILY_KEYWORDS:
        if any(kw in haystack for kw in keywords):
            return family
    return "cross_domain"


def scrub_and_flag_record(text: str) -> tuple[str, dict[str, int]]:
    """Strip Djinni contact/salary/location noise lines, redact PII, and check residuals."""
    kept_lines = [
        line for line in text.splitlines() if not _DJINNI_NOISE_LINE_RE.match(line)
    ]
    cleaned = "\n".join(kept_lines).strip()
    redaction = redact_pii(cleaned)
    residual_counts = detect_pii_counts(redaction.redacted_text)
    return redaction.redacted_text, dict(sorted(residual_counts.items()))


def load_local_records(
    input_path: Path,
    *,
    text_field: str = "text",
    title_field: str = "title",
    id_field: str = "id",
) -> list[dict[str, str]]:
    """Load candidate records strictly from a local ``.jsonl`` or ``.csv`` file."""
    _assert_not_protected_split(input_path)
    if not input_path.exists() or not input_path.is_file():
        raise FileNotFoundError(f"Local input file not found: {input_path.name}")

    suffix = input_path.suffix.lower()
    raw_rows: list[Mapping[str, Any]]
    if suffix == ".jsonl":
        raw_rows = [
            json.loads(line)
            for line in input_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    elif suffix == ".csv":
        with input_path.open("r", encoding="utf-8", newline="") as f:
            raw_rows = list(csv.DictReader(f))
    else:
        raise ValueError(f"Unsupported local input format {suffix!r}; expected .jsonl or .csv.")

    normalized: list[dict[str, str]] = []
    for idx, row in enumerate(raw_rows, start=1):
        text_val = str(row.get(text_field, "") or "").strip()
        if not text_val:
            continue
        title_val = str(row.get(title_field, "") or "").strip()
        src_id = str(row.get(id_field, "") or f"row-{idx}").strip()
        normalized.append(
            {
                "source_row_id": src_id,
                "title": title_val,
                "text": text_val,
            }
        )
    return normalized


def sample_candidate_pool(
    records: Sequence[Mapping[str, str]],
    *,
    target_per_family: int = 25,
    seed: int = 42,
    min_words: int = 40,
    max_words: int = 1500,
    id_prefix: str = "DW-RES",
    drop_pii_residuals: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministically stratify, deduplicate, PII-scrub, and sample blind candidates.

    Never attaches model scores so human annotators remain unanchored.
    """
    if target_per_family <= 0:
        raise ValueError("target_per_family must be positive.")

    seen_hashes: set[str] = set()
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    stats = Counter[str]()
    residual_pii_patterns = Counter[str]()

    for rec in records:
        raw_text = str(rec.get("text", "") or "").strip()
        title = str(rec.get("title", "") or "").strip()
        if not raw_text:
            stats["skipped_empty"] += 1
            continue

        scrubbed, residual = scrub_and_flag_record(raw_text)
        if residual:
            residual_pii_patterns.update(residual)
            stats["flagged_residual_pii"] += 1
            if drop_pii_residuals:
                stats["dropped_residual_pii"] += 1
                continue

        wc = len(scrubbed.split())
        if wc < min_words or wc > max_words:
            stats["skipped_length_out_of_range"] += 1
            continue

        digest = _text_sha256(scrubbed)
        if digest in seen_hashes:
            stats["skipped_duplicate_text"] += 1
            continue
        seen_hashes.add(digest)

        family = classify_role_family(title, scrubbed)
        buckets[family].append(
            {
                "source_row_id": str(rec.get("source_row_id", "")),
                "role_family": family,
                "title": title,
                "text": scrubbed,
                "word_count": wc,
                "text_sha256": digest,
                "residual_pii_patterns": sorted(residual.keys()),
            }
        )

    rng = random.Random(seed)
    sampled: list[dict[str, Any]] = []
    family_counts: dict[str, int] = {}
    counter = 1

    for family in sorted(buckets):
        pool = sorted(buckets[family], key=lambda item: item["text_sha256"])
        rng.shuffle(pool)
        chosen = pool[:target_per_family]
        family_counts[family] = len(chosen)
        for item in chosen:
            sampled.append(
                {
                    "candidate_id": f"{id_prefix}-{counter:03d}",
                    "role_family": item["role_family"],
                    "title": item["title"],
                    "text": item["text"],
                    "word_count": item["word_count"],
                    "text_sha256": item["text_sha256"],
                    "residual_pii_patterns": item["residual_pii_patterns"],
                    "source_row_id": item["source_row_id"],
                }
            )
            counter += 1

    summary: dict[str, Any] = {
        "input_records": len(records),
        "sampled_count": len(sampled),
        "target_per_family": target_per_family,
        "seed": seed,
        "family_counts": family_counts,
        "filter_stats": dict(sorted(stats.items())),
        "residual_pii_pattern_totals": dict(sorted(residual_pii_patterns.items())),
        "blind_pool_no_model_scores": True,
    }
    return sampled, summary


def write_private_jsonl(rows: Sequence[Mapping[str, Any]], output_path: Path) -> None:
    """Write JSONL strictly inside gitignored ``data/benchmark/private/``."""
    _assert_private_output_dir(output_path.parent)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
    output_path.write_text((content + "\n") if content else "", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Offline stratified sampler for pre-downloaded Djinni JSONL/CSV files. "
            "Zero network access; writes strictly to data/benchmark/private/."
        )
    )
    parser.add_argument("--resumes-input", type=Path, default=None, help="Local resumes JSONL/CSV.")
    parser.add_argument("--jds-input", type=Path, default=None, help="Local JDs JSONL/CSV.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--target-resumes-per-family", type=int, default=25)
    parser.add_argument("--target-jds-per-family", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-text-field", default="CV")
    parser.add_argument("--resume-title-field", default="Position")
    parser.add_argument("--resume-id-field", default="id")
    parser.add_argument("--jd-text-field", default="Long Description")
    parser.add_argument("--jd-title-field", default="Position")
    parser.add_argument("--jd-id-field", default="id")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report aggregate pool counts only without writing files.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _assert_private_output_dir(args.output_dir)

    if args.resumes_input is None and args.jds_input is None:
        raise ValueError(
            "Provide at least one local input (--resumes-input or --jds-input). "
            "Network downloads are disabled in Phase 3-BM2-A."
        )

    report: dict[str, Any] = {
        "offline_only": True,
        "declared_sources": {
            "resumes_repo_id": DJINNI_RESUMES_REPO_ID,
            "jds_repo_id": DJINNI_JDS_REPO_ID,
            "license": DECLARED_LICENSE,
        },
        "dry_run": bool(args.dry_run),
    }

    if args.resumes_input is not None:
        res_rows = load_local_records(
            args.resumes_input,
            text_field=args.resume_text_field,
            title_field=args.resume_title_field,
            id_field=args.resume_id_field,
        )
        sampled_res, res_summary = sample_candidate_pool(
            res_rows,
            target_per_family=args.target_resumes_per_family,
            seed=args.seed,
            id_prefix="DW-RES",
        )
        if not args.dry_run:
            write_private_jsonl(sampled_res, args.output_dir / "resumes_pool.jsonl")
        report["resumes"] = res_summary

    if args.jds_input is not None:
        jd_rows = load_local_records(
            args.jds_input,
            text_field=args.jd_text_field,
            title_field=args.jd_title_field,
            id_field=args.jd_id_field,
        )
        sampled_jds, jd_summary = sample_candidate_pool(
            jd_rows,
            target_per_family=args.target_jds_per_family,
            seed=args.seed,
            id_prefix="DW-JD",
        )
        if not args.dry_run:
            write_private_jsonl(sampled_jds, args.output_dir / "jds_pool.jsonl")
        report["jds"] = jd_summary

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
