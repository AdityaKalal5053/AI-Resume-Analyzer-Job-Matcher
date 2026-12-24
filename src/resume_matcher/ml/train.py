"""Leakage-safe training, grouped CV, and evaluation pipeline for role classification."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from resume_matcher.config import FIGURES_DIR, MODELS_DIR, PROCESSED_DATA_DIR
from resume_matcher.ml.classifier import (
    AUXILIARY_DISCLAIMER,
    RoleClassifier,
    get_pipeline_probabilities,
)

REQUIRED_COLUMNS: tuple[str, ...] = (
    "ID",
    "Category",
    "resume_text",
    "text_hash",
    "near_dup_group_id",
)
LEAKAGE_KEYS: tuple[str, ...] = ("ID", "text_hash", "near_dup_group_id")
DEFAULT_LOW_SUPPORT_THRESHOLD = 10


@dataclass(frozen=True)
class TrainingArtifacts:
    """In-memory result of validation-based model selection and fitting."""

    classifier: RoleClassifier
    selected_model_name: str
    cv_summary: dict[str, dict[str, Any]]
    validation_leaderboard: dict[str, dict[str, Any]]
    selected_validation_metrics: dict[str, Any]
    leakage_audit: dict[str, int]
    test_metrics: dict[str, Any] | None = None


def _validate_dataframe_columns(df: pd.DataFrame, split_name: str) -> None:
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Split {split_name!r} is missing required columns: {missing}")
    if df.empty:
        raise ValueError(f"Split {split_name!r} is empty.")


def assert_no_split_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame | None = None,
) -> dict[str, int]:
    """Assert zero overlap across splits for ID, text_hash, and near_dup_group_id."""
    _validate_dataframe_columns(train_df, "train")
    _validate_dataframe_columns(val_df, "val")
    splits: list[tuple[str, pd.DataFrame]] = [("train", train_df), ("val", val_df)]
    if test_df is not None:
        _validate_dataframe_columns(test_df, "test")
        splits.append(("test", test_df))

    overlaps: dict[str, int] = {}
    for i in range(len(splits)):
        name_a, df_a = splits[i]
        for j in range(i + 1, len(splits)):
            name_b, df_b = splits[j]
            for key in LEAKAGE_KEYS:
                set_a = set(df_a[key].astype(str))
                set_b = set(df_b[key].astype(str))
                overlap_count = len(set_a & set_b)
                overlaps[f"{name_a}_vs_{name_b}_{key}"] = overlap_count

    violations = {k: v for k, v in overlaps.items() if v > 0}
    if violations:
        raise ValueError(f"Data leakage detected across splits: {violations}")
    return overlaps


def load_dataset_splits(
    processed_dir: Path | str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train/val/test CSV splits and assert zero cross-split leakage."""
    base = Path(processed_dir) if processed_dir is not None else PROCESSED_DATA_DIR
    train_df = pd.read_csv(base / "train.csv")
    val_df = pd.read_csv(base / "val.csv")
    test_df = pd.read_csv(base / "test.csv")
    assert_no_split_leakage(train_df, val_df, test_df)
    return train_df, val_df, test_df


def build_candidate_pipelines(
    *,
    random_state: int = 42,
    include_random_forest: bool = True,
    max_features: int = 25000,
    min_df: int = 2,
    svc_calibration_cv: int = 3,
) -> dict[str, Pipeline]:
    """Build candidate baseline sklearn Pipelines with TF-IDF strictly inside each Pipeline."""

    def _tfidf() -> TfidfVectorizer:
        return TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=max_features,
            min_df=min_df,
            strip_accents="unicode",
        )

    candidates: dict[str, Pipeline] = {
        "dummy_most_frequent": Pipeline(
            [
                ("tfidf", _tfidf()),
                ("clf", DummyClassifier(strategy="most_frequent")),
            ]
        ),
        "logistic_regression": Pipeline(
            [
                ("tfidf", _tfidf()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "calibrated_linear_svc": Pipeline(
            [
                ("tfidf", _tfidf()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        LinearSVC(class_weight="balanced", random_state=random_state),
                        cv=svc_calibration_cv,
                    ),
                ),
            ]
        ),
        "complement_nb": Pipeline(
            [
                ("tfidf", _tfidf()),
                ("clf", ComplementNB(alpha=0.5)),
            ]
        ),
        "sgd_log_loss": Pipeline(
            [
                ("tfidf", _tfidf()),
                (
                    "clf",
                    SGDClassifier(
                        loss="log_loss",
                        class_weight="balanced",
                        random_state=random_state,
                        max_iter=1000,
                    ),
                ),
            ]
        ),
    }

    if include_random_forest:
        candidates["random_forest"] = Pipeline(
            [
                ("tfidf", _tfidf()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200,
                        class_weight="balanced_subsample",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        )

    return candidates


def compute_top_k_accuracy(
    y_true: Sequence[str],
    proba: np.ndarray,
    classes: Sequence[str],
    k: int = 3,
) -> float:
    """Compute Top-k accuracy given aligned probability matrix and class order."""
    if len(y_true) == 0 or len(classes) == 0:
        return 0.0
    effective_k = min(max(k, 1), len(classes))
    class_list = [str(c) for c in classes]
    top_indices = np.argsort(proba, axis=1)[:, -effective_k:]
    hits = 0
    for idx, true_label in enumerate(y_true):
        predicted_labels = {class_list[col] for col in top_indices[idx]}
        if str(true_label) in predicted_labels:
            hits += 1
    return float(hits / len(y_true))


def compute_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    classes: Sequence[str],
    *,
    proba: np.ndarray | None = None,
    top_k: int = 3,
    low_support_threshold: int = DEFAULT_LOW_SUPPORT_THRESHOLD,
) -> dict[str, Any]:
    """Compute Macro F1 (primary), Weighted F1, Top-k accuracy, and per-class metrics."""
    labels = [str(c) for c in classes]
    y_true_list = [str(y) for y in y_true]
    y_pred_list = [str(y) for y in y_pred]

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_list,
        y_pred_list,
        labels=labels,
        zero_division=0,
    )

    per_class: dict[str, dict[str, Any]] = {}
    low_support_classes: list[str] = []
    for label, p, r, f, s in zip(labels, precision, recall, f1, support, strict=True):
        sup_int = int(s)
        is_low = sup_int < low_support_threshold
        if is_low:
            low_support_classes.append(label)
        per_class[label] = {
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "f1": round(float(f), 4),
            "support": sup_int,
            "low_support": is_low,
        }

    top_k_acc: float | None = None
    if proba is not None:
        top_k_acc = round(compute_top_k_accuracy(y_true_list, proba, labels, k=top_k), 4)

    cm = confusion_matrix(y_true_list, y_pred_list, labels=labels)
    return {
        "macro_f1": round(float(f1_score(y_true_list, y_pred_list, average="macro", zero_division=0)), 4),
        "weighted_f1": round(
            float(f1_score(y_true_list, y_pred_list, average="weighted", zero_division=0)), 4
        ),
        "accuracy": round(float(accuracy_score(y_true_list, y_pred_list)), 4),
        f"top_{top_k}_accuracy": top_k_acc,
        "low_support_threshold": low_support_threshold,
        "low_support_classes": sorted(low_support_classes),
        "per_class": per_class,
        "classes": labels,
        "confusion_matrix": cm.tolist(),
    }


def _align_proba_to_classes(
    proba: np.ndarray,
    model_classes: Sequence[Any],
    target_classes: Sequence[str],
) -> np.ndarray:
    """Align model probability columns to a global class ordering."""
    aligned = np.zeros((proba.shape[0], len(target_classes)), dtype=float)
    pos_map = {str(c): idx for idx, c in enumerate(target_classes)}
    for src_idx, cls in enumerate(model_classes):
        dest_idx = pos_map.get(str(cls))
        if dest_idx is not None:
            aligned[:, dest_idx] = proba[:, src_idx]
    return aligned


def run_grouped_cv(
    train_df: pd.DataFrame,
    pipelines: dict[str, Pipeline],
    *,
    n_splits: int = 5,
    text_col: str = "resume_text",
    label_col: str = "Category",
    group_col: str = "near_dup_group_id",
    top_k: int = 3,
) -> dict[str, dict[str, Any]]:
    """Run StratifiedGroupKFold cross-validation strictly on train_df."""
    _validate_dataframe_columns(train_df, "train")
    x_data = train_df[text_col].astype(str).tolist()
    y_data = train_df[label_col].astype(str).to_numpy()
    groups = train_df[group_col].astype(str).to_numpy()
    all_classes = sorted(set(y_data.tolist()))

    splitter = StratifiedGroupKFold(n_splits=n_splits)
    folds = list(splitter.split(x_data, y_data, groups=groups))
    summary: dict[str, dict[str, Any]] = {}

    for name, template_pipe in pipelines.items():
        macro_scores: list[float] = []
        weighted_scores: list[float] = []
        top_k_scores: list[float] = []

        for train_idx, val_idx in folds:
            pipe = clone(template_pipe)
            x_tr = [x_data[i] for i in train_idx]
            y_tr = [y_data[i] for i in train_idx]
            x_va = [x_data[i] for i in val_idx]
            y_va = [y_data[i] for i in val_idx]

            pipe.fit(x_tr, y_tr)
            preds = pipe.predict(x_va)
            macro_scores.append(float(f1_score(y_va, preds, average="macro", zero_division=0)))
            weighted_scores.append(float(f1_score(y_va, preds, average="weighted", zero_division=0)))

            raw_proba = get_pipeline_probabilities(pipe, x_va)
            aligned = _align_proba_to_classes(raw_proba, pipe.classes_, all_classes)
            top_k_scores.append(compute_top_k_accuracy(y_va, aligned, all_classes, k=top_k))

        summary[name] = {
            "n_splits": n_splits,
            "macro_f1_mean": round(float(np.mean(macro_scores)), 4),
            "macro_f1_std": round(float(np.std(macro_scores)), 4),
            "weighted_f1_mean": round(float(np.mean(weighted_scores)), 4),
            "weighted_f1_std": round(float(np.std(weighted_scores)), 4),
            f"top_{top_k}_accuracy_mean": round(float(np.mean(top_k_scores)), 4),
            f"top_{top_k}_accuracy_std": round(float(np.std(top_k_scores)), 4),
        }

    return summary


def select_and_fit_best_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    *,
    pipelines: dict[str, Pipeline] | None = None,
    n_splits: int = 5,
    random_state: int = 42,
    include_random_forest: bool = True,
    low_support_threshold: int = DEFAULT_LOW_SUPPORT_THRESHOLD,
    top_k: int = 3,
    text_col: str = "resume_text",
    label_col: str = "Category",
    group_col: str = "near_dup_group_id",
) -> TrainingArtifacts:
    """Fit baselines on train_df only and select winner strictly on val_df Macro F1.

    Does not touch the locked test split.
    """
    leakage_audit = assert_no_split_leakage(train_df, val_df)
    candidates = (
        pipelines
        if pipelines is not None
        else build_candidate_pipelines(
            random_state=random_state,
            include_random_forest=include_random_forest,
        )
    )
    if not candidates:
        raise ValueError("At least one candidate pipeline is required.")

    cv_summary = run_grouped_cv(
        train_df,
        candidates,
        n_splits=n_splits,
        text_col=text_col,
        label_col=label_col,
        group_col=group_col,
        top_k=top_k,
    )

    x_train = train_df[text_col].astype(str).tolist()
    y_train = train_df[label_col].astype(str).tolist()
    x_val = val_df[text_col].astype(str).tolist()
    y_val = val_df[label_col].astype(str).tolist()
    classes = sorted(set(y_train) | set(y_val))

    validation_leaderboard: dict[str, dict[str, Any]] = {}
    fitted_models: dict[str, Pipeline] = {}

    for name, template_pipe in candidates.items():
        pipe = clone(template_pipe)
        pipe.fit(x_train, y_train)
        fitted_models[name] = pipe

        y_pred = pipe.predict(x_val)
        raw_proba = get_pipeline_probabilities(pipe, x_val)
        aligned_proba = _align_proba_to_classes(raw_proba, pipe.classes_, classes)
        validation_leaderboard[name] = compute_classification_metrics(
            y_val,
            y_pred,
            classes,
            proba=aligned_proba,
            top_k=top_k,
            low_support_threshold=low_support_threshold,
        )

    def _selection_key(model_name: str) -> tuple[float, float, float]:
        m = validation_leaderboard[model_name]
        tk = m.get(f"top_{top_k}_accuracy")
        return (
            float(m["macro_f1"]),
            float(m["weighted_f1"]),
            float(tk) if tk is not None else 0.0,
        )

    best_name = max(validation_leaderboard, key=_selection_key)
    best_pipe = fitted_models[best_name]
    best_classes = [str(c) for c in best_pipe.classes_]
    best_val_metrics = validation_leaderboard[best_name]

    metadata = {
        "trained_utc": datetime.now(UTC).isoformat(),
        "selected_model": best_name,
        "selection_metric": "validation_macro_f1",
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "n_classes": len(best_classes),
        "low_support_threshold": low_support_threshold,
        "cv_n_splits": n_splits,
        "random_state": random_state,
        "leakage_audit": leakage_audit,
        "disclaimer": AUXILIARY_DISCLAIMER,
    }
    classifier = RoleClassifier(
        pipeline=best_pipe,
        classes=best_classes,
        model_name=best_name,
        metadata=metadata,
    )

    return TrainingArtifacts(
        classifier=classifier,
        selected_model_name=best_name,
        cv_summary=cv_summary,
        validation_leaderboard=validation_leaderboard,
        selected_validation_metrics=best_val_metrics,
        leakage_audit=leakage_audit,
    )


def evaluate_locked_test_set(
    classifier: RoleClassifier,
    test_df: pd.DataFrame,
    *,
    train_df: pd.DataFrame | None = None,
    val_df: pd.DataFrame | None = None,
    text_col: str = "resume_text",
    label_col: str = "Category",
    top_k: int = 3,
    low_support_threshold: int = DEFAULT_LOW_SUPPORT_THRESHOLD,
) -> dict[str, Any]:
    """Run final evaluation on the locked test split (never used for model selection)."""
    _validate_dataframe_columns(test_df, "test")
    if train_df is not None and val_df is not None:
        assert_no_split_leakage(train_df, val_df, test_df)

    x_test = test_df[text_col].astype(str).tolist()
    y_test = test_df[label_col].astype(str).tolist()
    y_pred = classifier.pipeline.predict(x_test)
    raw_proba = classifier.predict_proba_matrix(x_test)
    classes = sorted(set(classifier.classes_) | set(y_test))
    aligned_proba = _align_proba_to_classes(raw_proba, classifier.classes_, classes)

    return compute_classification_metrics(
        y_test,
        y_pred,
        classes,
        proba=aligned_proba,
        top_k=top_k,
        low_support_threshold=low_support_threshold,
    )


def _save_evaluation_figures(
    metrics: dict[str, Any],
    figures_dir: Path,
) -> list[str]:
    """Render confusion matrix and per-class F1 plots using non-interactive Agg backend."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    classes = list(metrics["classes"])
    cm = np.asarray(metrics["confusion_matrix"], dtype=int)

    cm_path = figures_dir / "phase3_classifier_confusion_matrix.png"
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm, cmap="Blues", aspect="auto")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=90, fontsize=7)
    ax.set_yticklabels(classes, fontsize=7)
    ax.set_xlabel("Predicted Category")
    ax.set_ylabel("True Category")
    ax.set_title("Role Classifier Confusion Matrix (Auxiliary Context Only)")
    fig.tight_layout()
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    saved.append(str(cm_path))

    f1_path = figures_dir / "phase3_classifier_per_class_f1.png"
    per_class = metrics["per_class"]
    ordered = sorted(classes, key=lambda c: per_class[c]["f1"])
    scores = [per_class[c]["f1"] for c in ordered]
    colors = ["#d95f02" if per_class[c]["low_support"] else "#1b9e77" for c in ordered]

    fig, ax = plt.subplots(figsize=(10, max(6, 0.32 * len(ordered))))
    ax.barh(ordered, scores, color=colors)
    ax.set_xlim(0.0, 1.05)
    ax.set_xlabel("F1 Score")
    ax.set_title("Per-Class F1 (Orange = Low Support)")
    fig.tight_layout()
    fig.savefig(f1_path, dpi=150)
    plt.close(fig)
    saved.append(str(f1_path))

    return saved


def save_training_artifacts(
    artifacts: TrainingArtifacts,
    *,
    models_dir: Path | str | None = None,
    figures_dir: Path | str | None = None,
    save_figures: bool = True,
) -> dict[str, str | list[str]]:
    """Persist trained model binary, metrics JSON, and optional diagnostic figures."""
    target_models = Path(models_dir) if models_dir is not None else MODELS_DIR
    target_models.mkdir(parents=True, exist_ok=True)

    model_path = target_models / "role_classifier.joblib"
    metrics_path = target_models / "role_classifier_metrics.json"
    artifacts.classifier.save(model_path)

    figure_source = (
        artifacts.test_metrics
        if artifacts.test_metrics is not None
        else artifacts.selected_validation_metrics
    )
    saved_figures: list[str] = []
    if save_figures:
        target_figures = Path(figures_dir) if figures_dir is not None else FIGURES_DIR
        saved_figures = _save_evaluation_figures(figure_source, target_figures)

    report_payload = {
        "disclaimer": AUXILIARY_DISCLAIMER,
        "selected_model": artifacts.selected_model_name,
        "selection_metric": "validation_macro_f1",
        "leakage_audit": artifacts.leakage_audit,
        "cv_summary": artifacts.cv_summary,
        "validation_leaderboard": artifacts.validation_leaderboard,
        "selected_validation_metrics": artifacts.selected_validation_metrics,
        "test_metrics": artifacts.test_metrics,
        "figures": saved_figures,
    }
    metrics_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

    return {
        "model_path": str(model_path),
        "metrics_path": str(metrics_path),
        "figures": saved_figures,
    }
