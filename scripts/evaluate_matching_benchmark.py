"""Evaluate the matching engine on a validated resume-JD relevance benchmark.

Defaults strictly to the public synthetic package
(``data/public_synthetic/synthetic_resume_jd_pairs.jsonl``) for pipeline
validation only. Refuses to read ``data/raw/`` or ``data/processed/`` splits.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from resume_matcher.config import BENCHMARK_DIR, PROJECT_ROOT
from resume_matcher.embeddings.encoder import EmbeddingEncoder, ModelNotAvailableError
from resume_matcher.matching.evaluation import evaluate_benchmark, validate_benchmark_file

DEFAULT_SYNTHETIC_BENCHMARK = (
    PROJECT_ROOT / "data" / "public_synthetic" / "synthetic_resume_jd_pairs.jsonl"
)
DEFAULT_SCHEMA = BENCHMARK_DIR / "benchmark_schema.json"
DEFAULT_LOCAL_HF_CACHE: Path | None = Path(r"D:\hf_cache") if os.name == "nt" else None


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


def _resolve_local_hub_cache() -> str | None:
    candidates: list[Path] = []
    env_home = os.getenv("HF_HOME")
    if env_home:
        candidates.append(Path(env_home))
    if DEFAULT_LOCAL_HF_CACHE is not None:
        candidates.append(DEFAULT_LOCAL_HF_CACHE)
    candidates.append(Path.home() / ".cache" / "huggingface")
    for root in candidates:
        hub = root / "hub" if (root / "hub").exists() else root
        if (hub / "models--sentence-transformers--all-MiniLM-L6-v2").is_dir():
            return str(hub)
    return None


def _load_local_encoder() -> EmbeddingEncoder:
    cache_folder = _resolve_local_hub_cache()
    if cache_folder is None:
        raise ModelNotAvailableError(
            "Local MiniLM cache not found (refusing to download during benchmark evaluation)."
        )
    return EmbeddingEncoder(
        model_name="all-MiniLM-L6-v2",
        device="cpu",
        local_files_only=True,
        cache_folder=cache_folder,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate resume-JD matching quality on a validated JSONL benchmark."
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=DEFAULT_SYNTHETIC_BENCHMARK,
        help="Path to validated benchmark JSONL file (defaults to public synthetic dataset).",
    )
    parser.add_argument(
        "--schema",
        type=Path,
        default=DEFAULT_SCHEMA,
        help="Path to benchmark JSON Schema file.",
    )
    parser.add_argument(
        "--mode",
        choices=("lexical", "semantic", "both"),
        default="lexical",
        help="Evaluation mode: lexical/skill only, local MiniLM hybrid, or both.",
    )
    parser.add_argument(
        "--use-curated-jd-skills",
        action="store_true",
        help="Use benchmark curated jd_required_skills/jd_preferred_skills instead of parsed JD skills.",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=500,
        help="Bootstrap resamples for Spearman CI (default: 500).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic bootstrap CIs.",
    )
    parser.add_argument(
        "--strict-real-world",
        action="store_true",
        help="Require non-synthetic, PII-free benchmark records.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to save aggregate-only JSON evaluation report.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _assert_not_classifier_split(args.benchmark)

    records, val_report = validate_benchmark_file(
        args.benchmark,
        schema_path=args.schema,
        strict_real_world=args.strict_real_world,
    )
    if not val_report.valid:
        print(json.dumps(val_report.to_dict(), indent=2), file=sys.stderr)
        return 1

    modes: list[str] = ["lexical", "semantic"] if args.mode == "both" else [args.mode]
    runs: dict[str, object] = {}
    for m in modes:
        encoder = _load_local_encoder() if m == "semantic" else None
        runs[m] = evaluate_benchmark(
            records,
            encoder=encoder,
            mode_label="hybrid_with_minilm" if m == "semantic" else "lexical_skill_only",
            use_curated_jd_skills=args.use_curated_jd_skills,
            n_boot=args.n_boot,
            seed=args.seed,
        )

    output = {
        "validation": val_report.to_dict(),
        "runs": runs,
    }
    formatted = json.dumps(output, indent=2)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(formatted + "\n", encoding="utf-8")

    print(formatted)
    return 0


if __name__ == "__main__":
    sys.exit(main())
