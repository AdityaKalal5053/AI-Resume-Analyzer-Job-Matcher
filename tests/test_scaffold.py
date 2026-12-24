"""Phase 0 scaffold verification tests (no external models or APIs)."""

from __future__ import annotations

import math

from resume_matcher.config import (
    BENCHMARK_DIR,
    DEFAULT_ATS_WEIGHTS,
    DEFAULT_MATCH_WEIGHTS,
    FIGURES_DIR,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    REPORTS_DIR,
    SAMPLES_DIR,
    TAXONOMY_DIR,
    get_runtime_settings,
)


def test_scaffold_directories_exist() -> None:
    expected_dirs = [
        PROJECT_ROOT,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        TAXONOMY_DIR,
        BENCHMARK_DIR,
        SAMPLES_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
    ]
    for directory in expected_dirs:
        assert directory.is_dir(), f"Expected directory missing: {directory}"


def test_default_weights_sum_to_one() -> None:
    assert math.isclose(sum(DEFAULT_MATCH_WEIGHTS.values()), 1.0, rel_tol=1e-9)
    assert math.isclose(sum(DEFAULT_ATS_WEIGHTS.values()), 1.0, rel_tol=1e-9)


def test_gemini_disabled_by_default(monkeypatch) -> None:
    monkeypatch.delenv("ENABLE_GEMINI", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    settings = get_runtime_settings(env_file=PROJECT_ROOT / ".nonexistent.env")
    assert settings.enable_gemini is False
    assert settings.gemini_api_key is None
