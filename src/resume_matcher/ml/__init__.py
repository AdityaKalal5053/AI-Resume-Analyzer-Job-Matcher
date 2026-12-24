"""Supervised ML role/domain classification and training utilities."""

from resume_matcher.ml.classifier import (
    ARTIFACT_SCHEMA_VERSION,
    AUXILIARY_DISCLAIMER,
    RoleClassifier,
    RolePrediction,
    get_pipeline_probabilities,
)
from resume_matcher.ml.train import (
    DEFAULT_LOW_SUPPORT_THRESHOLD,
    LEAKAGE_KEYS,
    REQUIRED_COLUMNS,
    TrainingArtifacts,
    assert_no_split_leakage,
    build_candidate_pipelines,
    compute_classification_metrics,
    compute_top_k_accuracy,
    evaluate_locked_test_set,
    load_dataset_splits,
    run_grouped_cv,
    save_training_artifacts,
    select_and_fit_best_model,
)

__all__ = [
    "ARTIFACT_SCHEMA_VERSION",
    "AUXILIARY_DISCLAIMER",
    "DEFAULT_LOW_SUPPORT_THRESHOLD",
    "LEAKAGE_KEYS",
    "REQUIRED_COLUMNS",
    "RoleClassifier",
    "RolePrediction",
    "TrainingArtifacts",
    "assert_no_split_leakage",
    "build_candidate_pipelines",
    "compute_classification_metrics",
    "compute_top_k_accuracy",
    "evaluate_locked_test_set",
    "get_pipeline_probabilities",
    "load_dataset_splits",
    "run_grouped_cv",
    "save_training_artifacts",
    "select_and_fit_best_model",
]
