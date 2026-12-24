"""Isolated Phase 3C Option 2 CV experiments strictly on data/processed/train.csv.

Never reads val.csv or test.csv, never overwrites existing models/metrics/figures,
and stores strictly aggregate metrics only (zero raw resume text or PII).
"""

from __future__ import annotations

import io
import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from resume_matcher.config import MODELS_DIR, PROCESSED_DATA_DIR
from resume_matcher.ml.classifier import get_pipeline_probabilities
from resume_matcher.ml.train import _align_proba_to_classes, compute_top_k_accuracy

TRAIN_PATH = PROCESSED_DATA_DIR / "train.csv"
OUTPUT_PATH = MODELS_DIR / "experiments" / "phase3c_option2_cv_results.json"

RANDOM_STATE = 42
N_SPLITS = 5
LOW_SUPPORT_THRESHOLD = 11
FOCUS_CLASSES: tuple[str, ...] = (
    "ARTS",
    "BPO",
    "AGRICULTURE",
    "AUTOMOBILE",
    "CONSULTANT",
    "SALES",
    "HEALTHCARE",
    "INFORMATION-TECHNOLOGY",
    "TEACHER",
)
TEMPLATE_STOPWORDS: frozenset[str] = frozenset(
    {
        "company",
        "name",
        "city",
        "state",
        "summary",
        "skills",
        "education",
        "experience",
        "redacted",
    }
)
SW_WITH_TEMPLATE: list[str] = sorted(ENGLISH_STOP_WORDS | TEMPLATE_STOPWORDS)


@dataclass
class CVRunResult:
    """In-memory CV result including fold-aligned out-of-fold probabilities."""

    name: str
    group: str
    family: str
    config: dict[str, Any]
    summary: dict[str, Any]
    oof_proba: np.ndarray
    oof_pred: list[str]


def _make_tfidf(
    *,
    stop_words: str | list[str] | None = None,
    max_df: float = 1.0,
    min_df: int = 2,
    max_features: int = 25000,
) -> TfidfVectorizer:
    return TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        max_features=max_features,
        min_df=min_df,
        max_df=max_df,
        stop_words=stop_words,
        strip_accents="unicode",
    )


def _make_rf_pipeline(
    *,
    stop_words: str | list[str] | None = None,
    max_df: float = 1.0,
) -> Pipeline:
    return Pipeline(
        [
            ("tfidf", _make_tfidf(stop_words=stop_words, max_df=max_df)),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=200,
                    class_weight="balanced_subsample",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def _make_svc_pipeline(
    *,
    stop_words: str | list[str] | None = None,
    max_df: float = 1.0,
    c_value: float = 1.0,
) -> Pipeline:
    return Pipeline(
        [
            ("tfidf", _make_tfidf(stop_words=stop_words, max_df=max_df)),
            (
                "clf",
                CalibratedClassifierCV(
                    LinearSVC(
                        C=c_value,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                    cv=3,
                ),
            ),
        ]
    )


def _summarize_oof(
    *,
    y_data: list[str],
    folds: list[tuple[np.ndarray, np.ndarray]],
    classes: list[str],
    oof_proba: np.ndarray,
    oof_pred: list[str],
    runtime_sec: float,
) -> dict[str, Any]:
    macro_folds: list[float] = []
    weighted_folds: list[float] = []
    top3_folds: list[float] = []

    for _, val_idx in folds:
        y_va = [y_data[i] for i in val_idx]
        p_va = [oof_pred[i] for i in val_idx]
        prob_va = oof_proba[val_idx]
        macro_folds.append(float(f1_score(y_va, p_va, average="macro", zero_division=0)))
        weighted_folds.append(float(f1_score(y_va, p_va, average="weighted", zero_division=0)))
        top3_folds.append(compute_top_k_accuracy(y_va, prob_va, classes, k=3))

    precision, recall, f1, support = precision_recall_fscore_support(
        y_data,
        oof_pred,
        labels=classes,
        zero_division=0,
    )
    per_class = {
        label: {
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "f1": round(float(f), 4),
            "support": int(s),
            "low_support": int(s) < LOW_SUPPORT_THRESHOLD,
        }
        for label, p, r, f, s in zip(classes, precision, recall, f1, support, strict=True)
    }

    return {
        "n_splits": len(folds),
        "macro_f1_mean": round(float(np.mean(macro_folds)), 4),
        "macro_f1_std": round(float(np.std(macro_folds)), 4),
        "weighted_f1_mean": round(float(np.mean(weighted_folds)), 4),
        "weighted_f1_std": round(float(np.std(weighted_folds)), 4),
        "top_3_accuracy_mean": round(float(np.mean(top3_folds)), 4),
        "top_3_accuracy_std": round(float(np.std(top3_folds)), 4),
        "oof_macro_f1": round(float(f1_score(y_data, oof_pred, average="macro", zero_division=0)), 4),
        "oof_weighted_f1": round(
            float(f1_score(y_data, oof_pred, average="weighted", zero_division=0)), 4
        ),
        "oof_top_3_accuracy": round(compute_top_k_accuracy(y_data, oof_proba, classes, k=3), 4),
        "runtime_sec": round(runtime_sec, 2),
        "focus_per_class_f1": {c: per_class[c]["f1"] for c in FOCUS_CLASSES if c in per_class},
        "per_class": per_class,
    }


def _run_cv_experiment(
    *,
    name: str,
    group: str,
    family: str,
    config: dict[str, Any],
    template_pipe: Pipeline,
    x_data: list[str],
    y_data: list[str],
    folds: list[tuple[np.ndarray, np.ndarray]],
    classes: list[str],
) -> CVRunResult:
    t0 = time.perf_counter()
    oof_proba = np.zeros((len(y_data), len(classes)), dtype=float)
    oof_pred = [""] * len(y_data)

    for train_idx, val_idx in folds:
        pipe = clone(template_pipe)
        x_tr = [x_data[i] for i in train_idx]
        y_tr = [y_data[i] for i in train_idx]
        x_va = [x_data[i] for i in val_idx]

        pipe.fit(x_tr, y_tr)
        preds = pipe.predict(x_va)
        raw_proba = get_pipeline_probabilities(pipe, x_va)
        aligned = _align_proba_to_classes(raw_proba, pipe.classes_, classes)

        for local_pos, global_idx in enumerate(val_idx):
            oof_proba[global_idx] = aligned[local_pos]
            oof_pred[global_idx] = str(preds[local_pos])

    elapsed = time.perf_counter() - t0
    summary = _summarize_oof(
        y_data=y_data,
        folds=folds,
        classes=classes,
        oof_proba=oof_proba,
        oof_pred=oof_pred,
        runtime_sec=elapsed,
    )
    print(
        f"[{name}] macro_f1={summary['macro_f1_mean']:.4f}+/-{summary['macro_f1_std']:.4f} "
        f"weighted_f1={summary['weighted_f1_mean']:.4f} "
        f"top3={summary['top_3_accuracy_mean']:.4f} "
        f"ARTS={summary['focus_per_class_f1'].get('ARTS', 0.0):.4f} "
        f"BPO={summary['focus_per_class_f1'].get('BPO', 0.0):.4f} "
        f"({elapsed:.1f}s)"
    )
    return CVRunResult(
        name=name,
        group=group,
        family=family,
        config=config,
        summary=summary,
        oof_proba=oof_proba,
        oof_pred=oof_pred,
    )


def _joblib_size_bytes(obj: Any) -> int:
    buf = io.BytesIO()
    joblib.dump(obj, buf)
    return buf.tell()


def _attach_deltas(results: dict[str, dict[str, Any]], baseline_name: str) -> None:
    base = results[baseline_name]
    for entry in results.values():
        entry["delta_vs_baseline"] = {
            "macro_f1_mean": round(entry["macro_f1_mean"] - base["macro_f1_mean"], 4),
            "weighted_f1_mean": round(entry["weighted_f1_mean"] - base["weighted_f1_mean"], 4),
            "top_3_accuracy_mean": round(
                entry["top_3_accuracy_mean"] - base["top_3_accuracy_mean"], 4
            ),
            "focus_per_class_f1": {
                c: round(entry["focus_per_class_f1"][c] - base["focus_per_class_f1"][c], 4)
                for c in FOCUS_CLASSES
                if c in entry["focus_per_class_f1"] and c in base["focus_per_class_f1"]
            },
        }


def _selection_key(res: CVRunResult) -> tuple[float, float, float]:
    s = res.summary
    return (float(s["macro_f1_mean"]), float(s["weighted_f1_mean"]), float(s["top_3_accuracy_mean"]))


def main() -> int:
    total_start = time.perf_counter()
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(f"Training split not found: {TRAIN_PATH}")

    # Strictly read train.csv ONLY (never val.csv or test.csv).
    train_df = pd.read_csv(TRAIN_PATH)
    x_data = train_df["resume_text"].astype(str).tolist()
    y_data = train_df["Category"].astype(str).tolist()
    groups = train_df["near_dup_group_id"].astype(str).to_numpy()
    classes = sorted(set(y_data))

    splitter = StratifiedGroupKFold(n_splits=N_SPLITS)
    folds = list(splitter.split(x_data, y_data, groups=groups))

    print(
        f"Loaded train.csv ONLY: rows={len(train_df)}, classes={len(classes)}, "
        f"groups={len(set(groups.tolist()))}, folds={N_SPLITS}"
    )

    all_runs: dict[str, CVRunResult] = {}

    # Group 0 — Baseline anchors (recomputed on identical folds for exact OOF per-class comparison)
    all_runs["B0_rf_baseline"] = _run_cv_experiment(
        name="B0_rf_baseline",
        group="0_anchors",
        family="rf",
        config={"stop_words": None, "max_df": 1.0, "min_df": 2, "model": "random_forest"},
        template_pipe=_make_rf_pipeline(stop_words=None, max_df=1.0),
        x_data=x_data,
        y_data=y_data,
        folds=folds,
        classes=classes,
    )
    all_runs["B1_svc_baseline"] = _run_cv_experiment(
        name="B1_svc_baseline",
        group="0_anchors",
        family="svc",
        config={"stop_words": None, "max_df": 1.0, "min_df": 2, "C": 1.0, "model": "calib_svc"},
        template_pipe=_make_svc_pipeline(stop_words=None, max_df=1.0, c_value=1.0),
        x_data=x_data,
        y_data=y_data,
        folds=folds,
        classes=classes,
    )

    # Group 1 — TF-IDF cleanup + optional T5/T6 template stoplist ablation
    tfidf_specs: list[tuple[str, str, str | list[str] | None, float]] = [
        ("sw_maxdf85", "english", "english", 0.85),
        ("sw_maxdf80", "english", "english", 0.80),
        ("sw_tpl_maxdf80", "english+template", SW_WITH_TEMPLATE, 0.80),
    ]
    sw_label_to_value: dict[str, str | list[str] | None] = {
        "english": "english",
        "english+template": SW_WITH_TEMPLATE,
    }
    group1_rf_names: list[str] = []
    group1_svc_names: list[str] = []
    t_rf_ids = {"sw_maxdf85": "T1_rf_sw_maxdf85", "sw_maxdf80": "T2_rf_sw_maxdf80", "sw_tpl_maxdf80": "T5_rf_sw_tpl_maxdf80"}
    t_svc_ids = {"sw_maxdf85": "T3_svc_sw_maxdf85", "sw_maxdf80": "T4_svc_sw_maxdf80", "sw_tpl_maxdf80": "T6_svc_sw_tpl_maxdf80"}

    for tag, sw_label, sw_val, max_df in tfidf_specs:
        rf_name = t_rf_ids[tag]
        all_runs[rf_name] = _run_cv_experiment(
            name=rf_name,
            group="1_tfidf_cleanup",
            family="rf",
            config={"stop_words": sw_label, "max_df": max_df, "min_df": 2, "model": "random_forest"},
            template_pipe=_make_rf_pipeline(stop_words=sw_val, max_df=max_df),
            x_data=x_data,
            y_data=y_data,
            folds=folds,
            classes=classes,
        )
        group1_rf_names.append(rf_name)

        svc_name = t_svc_ids[tag]
        all_runs[svc_name] = _run_cv_experiment(
            name=svc_name,
            group="1_tfidf_cleanup",
            family="svc",
            config={
                "stop_words": sw_label,
                "max_df": max_df,
                "min_df": 2,
                "C": 1.0,
                "model": "calib_svc",
            },
            template_pipe=_make_svc_pipeline(stop_words=sw_val, max_df=max_df, c_value=1.0),
            x_data=x_data,
            y_data=y_data,
            folds=folds,
            classes=classes,
        )
        group1_svc_names.append(svc_name)

    best_rf_name = max(
        ["B0_rf_baseline", *group1_rf_names],
        key=lambda n: _selection_key(all_runs[n]),
    )
    best_g1_svc_name = max(
        ["B1_svc_baseline", *group1_svc_names],
        key=lambda n: _selection_key(all_runs[n]),
    )
    best_svc_cfg = all_runs[best_g1_svc_name].config
    best_svc_sw_label = str(best_svc_cfg["stop_words"]) if best_svc_cfg["stop_words"] else None
    best_svc_sw_val = sw_label_to_value[best_svc_sw_label] if best_svc_sw_label else None
    best_svc_max_df = float(best_svc_cfg["max_df"])
    print(
        f"Selected for Group 2/3 -> best_rf={best_rf_name}, "
        f"best_g1_svc={best_g1_svc_name} (sw={best_svc_sw_label}, max_df={best_svc_max_df})"
    )

    # Group 2 — LinearSVC C tuning (reuses C=1.0 from best_g1_svc_name)
    c_grid: list[tuple[str, float]] = [
        ("S1_svc_C025", 0.25),
        ("S2_svc_C050", 0.50),
        ("S4_svc_C200", 2.00),
        ("S5_svc_C400", 4.00),
    ]
    svc_candidates = [best_g1_svc_name]
    for exp_name, c_val in c_grid:
        all_runs[exp_name] = _run_cv_experiment(
            name=exp_name,
            group="2_svc_c_tuning",
            family="svc",
            config={
                "stop_words": best_svc_sw_label,
                "max_df": best_svc_max_df,
                "min_df": 2,
                "C": c_val,
                "model": "calib_svc",
                "base_tfidf_from": best_g1_svc_name,
            },
            template_pipe=_make_svc_pipeline(
                stop_words=best_svc_sw_val,
                max_df=best_svc_max_df,
                c_value=c_val,
            ),
            x_data=x_data,
            y_data=y_data,
            folds=folds,
            classes=classes,
        )
        svc_candidates.append(exp_name)

    best_svc_name = max(svc_candidates, key=lambda n: _selection_key(all_runs[n]))
    print(f"Best tuned SVC -> {best_svc_name} (C={all_runs[best_svc_name].config['C']})")

    # Group 3 — Soft-voting ensemble via aligned out-of-fold probability blending
    rf_run = all_runs[best_rf_name]
    svc_run = all_runs[best_svc_name]
    weight_specs: list[tuple[str, float, float]] = [
        ("E1_soft_50_50", 0.5, 0.5),
        ("E2_soft_60_40", 0.6, 0.4),
        ("E3_soft_40_60", 0.4, 0.6),
    ]
    for ens_name, w_rf, w_svc in weight_specs:
        t0 = time.perf_counter()
        blend_proba = w_rf * rf_run.oof_proba + w_svc * svc_run.oof_proba
        blend_pred = [classes[int(idx)] for idx in np.argmax(blend_proba, axis=1)]
        elapsed = time.perf_counter() - t0
        summary = _summarize_oof(
            y_data=y_data,
            folds=folds,
            classes=classes,
            oof_proba=blend_proba,
            oof_pred=blend_pred,
            runtime_sec=elapsed,
        )
        all_runs[ens_name] = CVRunResult(
            name=ens_name,
            group="3_soft_voting_ensemble",
            family="ensemble",
            config={
                "voting": "soft",
                "rf_source": best_rf_name,
                "svc_source": best_svc_name,
                "weights": {"rf": w_rf, "svc": w_svc},
            },
            summary=summary,
            oof_proba=blend_proba,
            oof_pred=blend_pred,
        )
        print(
            f"[{ens_name}] macro_f1={summary['macro_f1_mean']:.4f}+/-{summary['macro_f1_std']:.4f} "
            f"weighted_f1={summary['weighted_f1_mean']:.4f} "
            f"top3={summary['top_3_accuracy_mean']:.4f} "
            f"ARTS={summary['focus_per_class_f1'].get('ARTS', 0.0):.4f} "
            f"BPO={summary['focus_per_class_f1'].get('BPO', 0.0):.4f}"
        )

    # Measure serialized model sizes in-memory (no extra .joblib artifacts saved to disk)
    best_rf_cfg = all_runs[best_rf_name].config
    best_rf_sw_label = str(best_rf_cfg["stop_words"]) if best_rf_cfg["stop_words"] else None
    best_rf_sw_val = sw_label_to_value[best_rf_sw_label] if best_rf_sw_label else None
    best_rf_max_df = float(best_rf_cfg["max_df"])

    best_svc_final_cfg = all_runs[best_svc_name].config
    best_svc_c = float(best_svc_final_cfg["C"])

    t_size = time.perf_counter()
    full_rf = _make_rf_pipeline(stop_words=best_rf_sw_val, max_df=best_rf_max_df)
    full_rf.fit(x_data, y_data)
    rf_size_bytes = _joblib_size_bytes(full_rf)

    full_svc = _make_svc_pipeline(
        stop_words=best_svc_sw_val,
        max_df=best_svc_max_df,
        c_value=best_svc_c,
    )
    full_svc.fit(x_data, y_data)
    svc_size_bytes = _joblib_size_bytes(full_svc)

    # Construct an unfitted VotingClassifier metadata wrapper holding the already-fitted estimators
    # to measure exact serialized size of the soft-voting ensemble without refitting twice.
    full_ens = VotingClassifier(
        estimators=[
            ("rf", _make_rf_pipeline(stop_words=best_rf_sw_val, max_df=best_rf_max_df)),
            (
                "svc",
                _make_svc_pipeline(
                    stop_words=best_svc_sw_val,
                    max_df=best_svc_max_df,
                    c_value=best_svc_c,
                ),
            ),
        ],
        voting="soft",
        weights=[0.5, 0.5],
    )
    full_ens.estimators_ = [full_rf, full_svc]
    full_ens.named_estimators_ = {"rf": full_rf, "svc": full_svc}
    full_ens.classes_ = np.array(classes)
    ens_size_bytes = _joblib_size_bytes(full_ens)
    size_measure_sec = round(time.perf_counter() - t_size, 2)

    serialized_sizes = {
        best_rf_name: {
            "bytes": rf_size_bytes,
            "mb": round(rf_size_bytes / (1024 * 1024), 2),
        },
        best_svc_name: {
            "bytes": svc_size_bytes,
            "mb": round(svc_size_bytes / (1024 * 1024), 2),
        },
        "soft_voting_ensemble_rf_plus_svc": {
            "bytes": ens_size_bytes,
            "mb": round(ens_size_bytes / (1024 * 1024), 2),
        },
        "measurement_runtime_sec": size_measure_sec,
    }

    experiments_out: dict[str, dict[str, Any]] = {}
    for name, res in all_runs.items():
        experiments_out[name] = {
            "group": res.group,
            "family": res.family,
            "config": res.config,
            **res.summary,
        }
    _attach_deltas(experiments_out, "B0_rf_baseline")

    overall_best_name = max(all_runs, key=lambda n: _selection_key(all_runs[n]))
    total_runtime_sec = round(time.perf_counter() - total_start, 2)

    payload = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "dataset_used": "data/processed/train.csv",
        "val_csv_accessed": False,
        "test_csv_accessed": False,
        "n_train_rows": len(train_df),
        "n_classes": len(classes),
        "n_groups": len(set(groups.tolist())),
        "cv_strategy": f"StratifiedGroupKFold(n_splits={N_SPLITS})",
        "random_state": RANDOM_STATE,
        "low_support_threshold": LOW_SUPPORT_THRESHOLD,
        "template_stopwords": sorted(TEMPLATE_STOPWORDS),
        "selected_for_group2_and_3": {
            "best_rf": best_rf_name,
            "best_g1_svc": best_g1_svc_name,
            "best_tuned_svc": best_svc_name,
            "overall_best_cv": overall_best_name,
        },
        "serialized_sizes_in_memory": serialized_sizes,
        "total_runtime_sec": total_runtime_sec,
        "experiments": experiments_out,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\nOVERALL_BEST_CV={overall_best_name} "
          f"(macro_f1={all_runs[overall_best_name].summary['macro_f1_mean']:.4f})")
    print(f"SAVED_RESULTS={OUTPUT_PATH}")
    print(f"TOTAL_RUNTIME_SEC={total_runtime_sec}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
