"""Fast unit tests for Phase 3B ML role classifier code (synthetic data only)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from resume_matcher.ml import (
    AUXILIARY_DISCLAIMER,
    RoleClassifier,
    assert_no_split_leakage,
    build_candidate_pipelines,
    compute_classification_metrics,
    evaluate_locked_test_set,
    save_training_artifacts,
    select_and_fit_best_model,
)


def _make_synthetic_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build tiny disjoint train/val/test frames for fast unit testing."""
    vocab = {
        "DATA": "python machine learning pandas scikit learn sql statistics model training",
        "WEB": "react javascript typescript html css node express frontend backend api",
        "OPS": "docker kubernetes terraform aws linux ci cd monitoring deployment cloud",
        "MINOR": "support ticket escalation call center bpo sla resolution customer",
    }

    train_rows: list[dict[str, object]] = []
    val_rows: list[dict[str, object]] = []
    test_rows: list[dict[str, object]] = []
    doc_id = 1

    for category, phrase in vocab.items():
        n_train = 6 if category != "MINOR" else 3
        for idx in range(n_train):
            train_rows.append(
                {
                    "ID": doc_id,
                    "Category": category,
                    "resume_text": f"{phrase} project_{category}_{idx} experience_{idx}",
                    "text_hash": f"h_tr_{doc_id}",
                    "near_dup_group_id": f"g_tr_{doc_id}",
                }
            )
            doc_id += 1

        n_val = 3 if category != "MINOR" else 1
        for idx in range(n_val):
            val_rows.append(
                {
                    "ID": doc_id,
                    "Category": category,
                    "resume_text": f"{phrase} validation_{category}_{idx}",
                    "text_hash": f"h_va_{doc_id}",
                    "near_dup_group_id": f"g_va_{doc_id}",
                }
            )
            doc_id += 1

        n_test = 2 if category != "MINOR" else 1
        for idx in range(n_test):
            test_rows.append(
                {
                    "ID": doc_id,
                    "Category": category,
                    "resume_text": f"{phrase} test_{category}_{idx}",
                    "text_hash": f"h_te_{doc_id}",
                    "near_dup_group_id": f"g_te_{doc_id}",
                }
            )
            doc_id += 1

    return pd.DataFrame(train_rows), pd.DataFrame(val_rows), pd.DataFrame(test_rows)


def test_assert_no_split_leakage_passes_and_detects_violations() -> None:
    train_df, val_df, test_df = _make_synthetic_splits()
    audit = assert_no_split_leakage(train_df, val_df, test_df)
    assert all(count == 0 for count in audit.values())

    bad_id = val_df.copy()
    bad_id.loc[bad_id.index[0], "ID"] = train_df.loc[train_df.index[0], "ID"]
    with pytest.raises(ValueError, match="ID"):
        assert_no_split_leakage(train_df, bad_id)

    bad_hash = val_df.copy()
    bad_hash.loc[bad_hash.index[0], "text_hash"] = train_df.loc[train_df.index[0], "text_hash"]
    with pytest.raises(ValueError, match="text_hash"):
        assert_no_split_leakage(train_df, bad_hash)

    bad_group = test_df.copy()
    bad_group.loc[bad_group.index[0], "near_dup_group_id"] = val_df.loc[
        val_df.index[0], "near_dup_group_id"
    ]
    with pytest.raises(ValueError, match="near_dup_group_id"):
        assert_no_split_leakage(train_df, val_df, bad_group)


def test_candidate_pipelines_contain_tfidf_inside_pipeline() -> None:
    with_rf = build_candidate_pipelines(include_random_forest=True)
    assert set(with_rf) == {
        "dummy_most_frequent",
        "logistic_regression",
        "calibrated_linear_svc",
        "complement_nb",
        "sgd_log_loss",
        "random_forest",
    }
    for pipe in with_rf.values():
        assert isinstance(pipe, Pipeline)
        assert isinstance(pipe.named_steps["tfidf"], TfidfVectorizer)

    without_rf = build_candidate_pipelines(include_random_forest=False)
    assert "random_forest" not in without_rf


def test_select_evaluate_and_save_artifacts(tmp_path: Path) -> None:
    train_df, val_df, test_df = _make_synthetic_splits()
    candidates = build_candidate_pipelines(
        random_state=42,
        include_random_forest=False,
        max_features=500,
        min_df=1,
        svc_calibration_cv=2,
    )
    artifacts = select_and_fit_best_model(
        train_df,
        val_df,
        pipelines=candidates,
        n_splits=3,
        low_support_threshold=2,
    )

    assert artifacts.test_metrics is None
    assert artifacts.selected_model_name in candidates
    assert set(artifacts.cv_summary) == set(candidates)
    assert set(artifacts.validation_leaderboard) == set(candidates)

    # Minority class (support=1 in val) must be flagged low_support.
    assert "MINOR" in artifacts.selected_validation_metrics["low_support_classes"]
    assert artifacts.selected_validation_metrics["top_3_accuracy"] is not None
    assert artifacts.selected_validation_metrics["macro_f1"] > 0.5

    # Separate locked test evaluation.
    test_metrics = evaluate_locked_test_set(
        artifacts.classifier,
        test_df,
        train_df=train_df,
        val_df=val_df,
        low_support_threshold=2,
    )
    assert test_metrics["top_3_accuracy"] is not None
    assert "MINOR" in test_metrics["low_support_classes"]

    # Round-trip save & load in tmp_path (never writes to project models/).
    models_dir = tmp_path / "models"
    figures_dir = tmp_path / "figures"
    saved = save_training_artifacts(
        artifacts,
        models_dir=models_dir,
        figures_dir=figures_dir,
        save_figures=True,
    )
    model_path = Path(str(saved["model_path"]))
    metrics_path = Path(str(saved["metrics_path"]))
    assert model_path.exists()
    assert metrics_path.exists()
    assert len(saved["figures"]) == 2
    for fig_path in saved["figures"]:
        assert Path(fig_path).exists()

    metrics_json = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics_json["disclaimer"] == AUXILIARY_DISCLAIMER
    assert metrics_json["selected_model"] == artifacts.selected_model_name

    reloaded = RoleClassifier.load(model_path)
    sample = "react typescript frontend node express api"
    top_k = reloaded.predict_top_k(sample, k=3)
    assert len(top_k) == 3
    assert top_k[0][0] == "WEB"
    assert abs(sum(reloaded.predict_proba_dict(sample).values()) - 1.0) < 1e-6


def test_metrics_and_decision_function_softmax_fallback() -> None:
    train_df, _, _ = _make_synthetic_splits()
    svc_pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(min_df=1)),
            ("clf", LinearSVC(random_state=42)),
        ]
    )
    svc_pipe.fit(train_df["resume_text"], train_df["Category"])
    clf = RoleClassifier(svc_pipe, classes=list(svc_pipe.classes_), model_name="raw_svc")
    probs = clf.predict_proba_dict("docker kubernetes terraform aws linux")
    assert abs(sum(probs.values()) - 1.0) < 1e-6
    assert clf.predict_top_k("docker kubernetes terraform aws linux", k=2)[0][0] == "OPS"

    metrics = compute_classification_metrics(
        y_true=["A", "A", "B"],
        y_pred=["A", "B", "B"],
        classes=["A", "B"],
        proba=np.array([[0.8, 0.2], [0.4, 0.6], [0.1, 0.9]]),
        top_k=2,
        low_support_threshold=2,
    )
    assert metrics["low_support_classes"] == ["B"]
    assert metrics["top_2_accuracy"] == 1.0
    assert set(metrics["per_class"]["A"]) == {"precision", "recall", "f1", "support", "low_support"}
