"""Role-category classifier wrapper for auxiliary context predictions."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.pipeline import Pipeline

ARTIFACT_SCHEMA_VERSION = "1.0.0"

AUXILIARY_DISCLAIMER = (
    "Predicted role categories are auxiliary machine-learning context trained on "
    "public sample resumes (opensporks/resumes). They must never be used to "
    "automatically accept or reject candidates."
)


def _softmax(scores: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax for decision-function fallback."""
    arr = np.asarray(scores, dtype=float)
    if arr.ndim == 1:
        # Binary decision function fallback -> 2-class probabilities.
        clipped = np.clip(arr, -50.0, 50.0)
        pos = 1.0 / (1.0 + np.exp(-clipped))
        return np.column_stack([1.0 - pos, pos])
    shifted = arr - np.max(arr, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def get_pipeline_probabilities(pipeline: Pipeline, texts: Sequence[str]) -> np.ndarray:
    """Return class probability matrix for texts using predict_proba or softmax fallback."""
    if hasattr(pipeline, "predict_proba"):
        return np.asarray(pipeline.predict_proba(list(texts)), dtype=float)
    if hasattr(pipeline, "decision_function"):
        return _softmax(np.asarray(pipeline.decision_function(list(texts)), dtype=float))
    raise TypeError(
        "Classifier pipeline exposes neither predict_proba nor decision_function."
    )


@dataclass(frozen=True)
class RolePrediction:
    """Single predicted role category with probability."""

    category: str
    probability: float


class RoleClassifier:
    """Inference and serialization wrapper around a fitted sklearn text Pipeline."""

    def __init__(
        self,
        pipeline: Pipeline,
        classes: Sequence[str],
        *,
        model_name: str = "role_classifier",
        metadata: dict[str, Any] | None = None,
        disclaimer: str = AUXILIARY_DISCLAIMER,
    ) -> None:
        self.pipeline = pipeline
        self.classes_ = [str(c) for c in classes]
        self.model_name = model_name
        self.metadata = dict(metadata) if metadata is not None else {}
        self.disclaimer = disclaimer

    def predict(self, text: str) -> str:
        """Predict the single most likely role category for a resume text."""
        preds = self.pipeline.predict([text])
        return str(preds[0])

    def predict_proba_matrix(self, texts: Sequence[str]) -> np.ndarray:
        """Return aligned class probabilities for a sequence of resume texts."""
        if not texts:
            return np.empty((0, len(self.classes_)), dtype=float)
        return get_pipeline_probabilities(self.pipeline, texts)

    def predict_proba_dict(self, text: str) -> dict[str, float]:
        """Return a mapping of category -> probability for a single resume text."""
        probs = self.predict_proba_matrix([text])[0]
        return {cls: float(prob) for cls, prob in zip(self.classes_, probs, strict=True)}

    def predict_top_k(self, text: str, k: int = 3) -> list[tuple[str, float]]:
        """Return top-k (category, probability) pairs sorted descending."""
        return self.predict_batch_top_k([text], k=k)[0]

    def predict_batch_top_k(
        self,
        texts: Sequence[str],
        k: int = 3,
    ) -> list[list[tuple[str, float]]]:
        """Return top-k (category, probability) pairs for each input text."""
        if not texts or k <= 0:
            return [[] for _ in texts]
        matrix = self.predict_proba_matrix(texts)
        effective_k = min(k, len(self.classes_))
        results: list[list[tuple[str, float]]] = []
        for row in matrix:
            top_indices = np.argsort(row)[::-1][:effective_k]
            results.append([(self.classes_[idx], float(row[idx])) for idx in top_indices])
        return results

    def save(self, path: Path | str) -> Path:
        """Persist the fitted classifier payload via joblib."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "model_name": self.model_name,
            "classes": self.classes_,
            "pipeline": self.pipeline,
            "metadata": self.metadata,
            "disclaimer": self.disclaimer,
        }
        joblib.dump(payload, target)
        return target

    @classmethod
    def load(cls, path: Path | str) -> RoleClassifier:
        """Load a persisted RoleClassifier payload from disk."""
        target = Path(path)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"Role classifier artifact not found: {target.name}")
        payload = joblib.load(target)
        if not isinstance(payload, dict) or "pipeline" not in payload or "classes" not in payload:
            raise ValueError(f"Invalid RoleClassifier artifact payload: {target.name}")
        return cls(
            pipeline=payload["pipeline"],
            classes=payload["classes"],
            model_name=str(payload.get("model_name", "role_classifier")),
            metadata=dict(payload.get("metadata", {})),
            disclaimer=str(payload.get("disclaimer", AUXILIARY_DISCLAIMER)),
        )
