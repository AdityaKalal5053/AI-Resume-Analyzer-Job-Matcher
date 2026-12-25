"""Validate a JSONL resume-JD relevance benchmark against benchmark_schema.json.

Prints aggregate counts, schema errors, and PII pattern totals only — never
prints raw resume or job-description text.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from resume_matcher.config import BENCHMARK_DIR, PROJECT_ROOT
from resume_matcher.matching.evaluation import validate_benchmark_file

DEFAULT_SYNTHETIC_BENCHMARK = (
    PROJECT_ROOT / "data" / "public_synthetic" / "synthetic_resume_jd_pairs.jsonl"
)
DEFAULT_SCHEMA = BENCHMARK_DIR / "benchmark_schema.json"


def _assert_not_classifier_split(path: Path) -> None:
    resolved = path.resolve()
    forbidden_roots = (
        (PROJECT_ROOT / "data" / "raw").resolve(),
        (PROJECT_ROOT / "data" / "processed").resolve(),
    )
    for root in forbidden_roots:
        if resolved == root or resolved.is_relative_to(root):
            raise ValueError(
                f"Refusing to access protected dataset directory: {path.as_posix()}"
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate a resume-JD benchmark JSONL file (aggregate output only)."
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=DEFAULT_SYNTHETIC_BENCHMARK,
        help="Path to benchmark JSONL file (defaults to public synthetic dataset).",
    )
    parser.add_argument(
        "--schema",
        type=Path,
        default=DEFAULT_SCHEMA,
        help="Path to benchmark JSON Schema file.",
    )
    parser.add_argument(
        "--strict-real-world",
        action="store_true",
        help="Fail if synthetic/template rows or detectable PII are present.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write aggregate validation report JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _assert_not_classifier_split(args.benchmark)

    _, report = validate_benchmark_file(
        args.benchmark,
        schema_path=args.schema,
        strict_real_world=args.strict_real_world,
    )
    payload = report.to_dict()
    formatted = json.dumps(payload, indent=2)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(formatted + "\n", encoding="utf-8")

    print(formatted)
    return 0 if report.valid else 1


if __name__ == "__main__":
    sys.exit(main())
