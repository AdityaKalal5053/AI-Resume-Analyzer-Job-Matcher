"""Central configuration, path constants, and safe environment settings."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

APP_NAME = "AI Resume Analyzer & Job Matcher"
APP_VERSION = "0.1.0"

# Project directory hierarchy
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
TAXONOMY_DIR = DATA_DIR / "taxonomy"
BENCHMARK_DIR = DATA_DIR / "benchmark"
SAMPLES_DIR = DATA_DIR / "samples"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Initial configurable default weights (pending future benchmark/ablation validation)
DEFAULT_MATCH_WEIGHTS: dict[str, float] = {
    "semantic": 0.40,
    "skill": 0.30,
    "lexical": 0.15,
    "experience": 0.15,
}

DEFAULT_ATS_WEIGHTS: dict[str, float] = {
    "parseability": 0.20,
    "sections": 0.20,
    "keywords": 0.30,
    "impact": 0.15,
    "readability": 0.15,
}

ALLOWED_UPLOAD_EXTENSIONS: tuple[str, ...] = (".pdf", ".docx", ".txt")


@dataclass(frozen=True)
class RuntimeSettings:
    """Validated runtime configuration loaded from environment variables."""

    enable_gemini: bool = False
    gemini_api_key: str | None = field(default=None, repr=False)
    gemini_model: str = "gemini-2.5-flash"
    max_upload_mb: int = 5
    max_pages: int = 15
    embedding_model: str = "all-MiniLM-L6-v2"


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_positive_int(value: str | None, default: int) -> int:
    if value is None:
        return default
    try:
        parsed = int(value.strip())
    except ValueError:
        return default
    return parsed if parsed > 0 else default


def get_runtime_settings(env_file: Path | None = None) -> RuntimeSettings:
    """Load non-secret defaults and optional Gemini settings safely from .env."""
    target_env = env_file if env_file is not None else PROJECT_ROOT / ".env"
    if target_env.exists():
        load_dotenv(dotenv_path=target_env, override=False)

    api_key = os.getenv("GEMINI_API_KEY", "").strip() or None
    if api_key == "your_gemini_api_key_here":
        api_key = None

    return RuntimeSettings(
        enable_gemini=_parse_bool(os.getenv("ENABLE_GEMINI"), default=False),
        gemini_api_key=api_key,
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash",
        max_upload_mb=_parse_positive_int(os.getenv("MAX_UPLOAD_MB"), default=5),
        max_pages=_parse_positive_int(os.getenv("MAX_PAGES"), default=15),
        embedding_model=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip()
        or "all-MiniLM-L6-v2",
    )
