"""CLI entry point for Phase 3C approved role-classifier training.

NOTE: Do not run full dataset training without explicit approval.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from resume_matcher.config import FIGURES_DIR, MODELS_DIR, PROCESSED_DATA_DIR
from resume_matcher.ml.train import (
    DEFAULT_LOW_SUPPORT_THRESHOLD,
    evaluate_locked_test_set,
    load_dataset_splits,
    save_training_artifacts,
    select_and_fit_best_model,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for role-classifier training."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate leakage-safe 24-class resume role classifier (Phase 3C)."
    )
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--low-support-threshold", type=int, default=DEFAULT_LOW_SUPPORT_THRESHOLD)
    parser.add_argument("--skip-rf", action="store_true", help="Exclude RandomForest baseline.")
    parser.add_argument("--skip-figures", action="store_true", help="Skip saving PNG figures.")
    parser.add_argument(
        "--eval-test",
        action="store_true",
        help="Run final single evaluation on locked test.csv after validation selection.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Execute training workflow and persist artifacts."""
    args = parse_args(argv)
    train_df, val_df, test_df = load_dataset_splits(args.processed_dir)

    artifacts = select_and_fit_best_model(
        train_df,
        val_df,
        n_splits=args.n_splits,
        random_state=args.random_state,
        include_random_forest=not args.skip_rf,
        low_support_threshold=args.low_support_threshold,
    )

    if args.eval_test:
        test_metrics = evaluate_locked_test_set(
            artifacts.classifier,
            test_df,
            train_df=train_df,
            val_df=val_df,
            low_support_threshold=args.low_support_threshold,
        )
        artifacts = replace(artifacts, test_metrics=test_metrics)

    outputs = save_training_artifacts(
        artifacts,
        models_dir=args.models_dir,
        figures_dir=args.figures_dir,
        save_figures=not args.skip_figures,
    )

    val_macro = artifacts.selected_validation_metrics["macro_f1"]
    print(f"Selected model: {artifacts.selected_model_name} (val macro_f1={val_macro})")
    if artifacts.test_metrics is not None:
        print(f"Locked test macro_f1={artifacts.test_metrics['macro_f1']}")
    print(f"Saved model: {outputs['model_path']}")
    print(f"Saved metrics: {outputs['metrics_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
