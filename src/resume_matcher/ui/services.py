"""Thin, cache-safe orchestration services connecting UI pages to Phases 2-5."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from resume_matcher.config import MODELS_DIR, SAMPLES_DIR, get_runtime_settings
from resume_matcher.embeddings import EmbeddingEncoder, ModelNotAvailableError
from resume_matcher.genai import MatchExplanation, generate_match_explanation
from resume_matcher.matching import (
    SkillGapDetail,
    analyze_skill_gap,
    match_resume_to_job,
    rank_resumes,
)
from resume_matcher.ml import RoleClassifier
from resume_matcher.nlp import (
    EnrichedResumeProfile,
    build_enriched_profile,
    get_default_taxonomy,
    parse_job_description,
)
from resume_matcher.parsers import parse_resume_bytes
from resume_matcher.schemas import JobSpec, MatchResult, ParsedResume
from resume_matcher.security import ResumeValidationError, sanitize_filename

DEFAULT_ROLE_MODEL_PATH = MODELS_DIR / "role_classifier_e1.joblib"
DEFAULT_LOCAL_HF_CACHE = (
    Path(r"D:\hf_cache") if os.name == "nt" else Path.home() / ".cache" / "huggingface"
)


@dataclass(frozen=True)
class SingleAnalysisBundle:
    """In-memory analysis output bundle for one resume-JD pair."""

    parsed_resume: ParsedResume
    profile: EnrichedResumeProfile
    job_spec: JobSpec
    match_result: MatchResult
    skill_detail: SkillGapDetail
    explanation: MatchExplanation
    is_synthetic_demo: bool = False
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class BatchAnalysisBundle:
    """In-memory batch ranking result including per-file validation errors."""

    job_spec: JobSpec
    resumes: tuple[ParsedResume, ...]
    ranked_results: tuple[tuple[int, MatchResult], ...]
    errors: tuple[tuple[str, str], ...]
    warnings: tuple[str, ...] = ()


def resolve_local_hf_cache_dir() -> Path | None:
    """Return an existing local Hugging Face cache directory without triggering downloads."""
    env_home = os.getenv("HF_HOME")
    if env_home:
        candidate = Path(env_home)
        if candidate.exists():
            return candidate
    if DEFAULT_LOCAL_HF_CACHE.exists():
        return DEFAULT_LOCAL_HF_CACHE
    default_user_cache = Path.home() / ".cache" / "huggingface"
    if (default_user_cache / "hub").exists():
        return default_user_cache
    return None


def has_local_minilm_cache(cache_root: Path | None = None) -> bool:
    """Check whether sentence-transformers/all-MiniLM-L6-v2 is cached locally."""
    root = cache_root if cache_root is not None else resolve_local_hf_cache_dir()
    if root is None:
        return False
    hub_dir = root / "hub" if (root / "hub").exists() else root
    model_dir = hub_dir / "models--sentence-transformers--all-MiniLM-L6-v2"
    return model_dir.exists() and model_dir.is_dir()


def try_load_local_encoder(
    *,
    cache_root: Path | None = None,
) -> tuple[EmbeddingEncoder | None, str | None]:
    """Build a local-only MiniLM encoder if cached; never downloads models."""
    root = cache_root if cache_root is not None else resolve_local_hf_cache_dir()
    if not has_local_minilm_cache(root):
        return None, "Local MiniLM cache not found; using lexical/skill-only mode."
    hub_cache = str(root / "hub") if root is not None and (root / "hub").exists() else None
    try:
        encoder = EmbeddingEncoder(
            model_name="all-MiniLM-L6-v2",
            device="cpu",
            local_files_only=True,
            cache_folder=hub_cache,
        )
        return encoder, None
    except ModelNotAvailableError as exc:
        return None, f"Local MiniLM unavailable ({exc}); using lexical/skill-only mode."


def try_load_role_classifier(
    model_path: Path | None = None,
) -> tuple[RoleClassifier | None, str | None]:
    """Load optional auxiliary ML role classifier if the local artifact exists."""
    target = model_path if model_path is not None else DEFAULT_ROLE_MODEL_PATH
    if not target.exists():
        display_path = (
            f"models/{target.name}" if target.parent == MODELS_DIR else target.name
        )
        return None, f"Role classifier artifact not found ({display_path})."
    try:
        return RoleClassifier.load(target), None
    except Exception as exc:
        return None, f"Could not load role classifier ({type(exc).__name__})."


def load_synthetic_sample_catalog() -> dict[str, list[dict[str, Any]]]:
    """Load metadata for strictly synthetic demo resumes and JDs."""
    manifest_path = SAMPLES_DIR / "manifest.json"
    if not manifest_path.exists():
        return {"resumes": [], "jobs": []}
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {
        "resumes": list(data.get("resumes", [])),
        "jobs": list(data.get("jobs", [])),
    }


def read_synthetic_sample_bytes(relative_path: str) -> tuple[bytes, str]:
    """Safely read a synthetic demo file strictly from inside SAMPLES_DIR."""
    base = SAMPLES_DIR.resolve()
    target = (base / relative_path).resolve()
    if not target.is_relative_to(base) or not target.is_file():
        raise FileNotFoundError(f"Synthetic sample not found: {relative_path}")
    return target.read_bytes(), target.name


def analyze_single_resume(
    *,
    file_bytes: bytes,
    filename: str,
    jd_text: str,
    jd_title: str = "",
    jd_company: str = "",
    encoder: EmbeddingEncoder | None = None,
    role_classifier: RoleClassifier | None = None,
    weights: Mapping[str, float] | None = None,
    enable_gemini: bool = False,
    gemini_consent: bool = False,
    streamlit_secrets: Mapping[str, Any] | None = None,
    gemini_client_factory: Any = None,
    is_synthetic_demo: bool = False,
) -> SingleAnalysisBundle:
    """Run Phases 2 -> 3A -> 4 -> 5 in memory for a single resume and JD."""
    if not jd_text or not jd_text.strip():
        raise ValueError("Please provide a job description before running analysis.")

    settings = get_runtime_settings()
    tax = get_default_taxonomy()
    parsed = parse_resume_bytes(file_bytes, filename, settings=settings)
    profile = build_enriched_profile(parsed, taxonomy=tax)
    job_spec = parse_job_description(
        jd_text,
        title=jd_title,
        company=jd_company,
        taxonomy=tax,
    )

    warnings: list[str] = []
    active_encoder = encoder
    match_result = match_resume_to_job(
        profile.parsed_resume,
        job_spec,
        profile=profile,
        encoder=active_encoder,
        role_classifier=role_classifier,
        taxonomy=tax,
        weights=weights,
        include_ats=True,
    )
    _, skill_detail, _ = analyze_skill_gap(
        profile.parsed_resume.extracted_skills,
        job_spec,
        skill_matches=profile.skill_matches,
        encoder=active_encoder,
        taxonomy=tax,
    )

    # Strict consent gate: never pass enable_gemini=True unless user explicitly consented.
    allow_gemini = bool(enable_gemini and gemini_consent)
    if enable_gemini and not gemini_consent:
        warnings.append(
            "Gemini explanation skipped because explicit privacy consent was not granted; "
            "using local deterministic fallback."
        )

    effective_settings = settings
    if not allow_gemini:
        effective_settings = type(settings)(
            enable_gemini=False,
            gemini_api_key=None,
            gemini_model=settings.gemini_model,
            max_upload_mb=settings.max_upload_mb,
            max_pages=settings.max_pages,
            embedding_model=settings.embedding_model,
        )
        effective_secrets = None
    else:
        effective_secrets = streamlit_secrets

    explanation = generate_match_explanation(
        match_result,
        parsed_resume=profile.parsed_resume,
        job_spec=job_spec,
        settings=effective_settings,
        streamlit_secrets=effective_secrets,
        client_factory=gemini_client_factory,
    )

    return SingleAnalysisBundle(
        parsed_resume=profile.parsed_resume,
        profile=profile,
        job_spec=job_spec,
        match_result=match_result,
        skill_detail=skill_detail,
        explanation=explanation,
        is_synthetic_demo=is_synthetic_demo,
        warnings=tuple(warnings),
    )


def analyze_batch_resumes(
    *,
    uploads: Sequence[tuple[bytes, str]],
    jd_text: str,
    jd_title: str = "",
    jd_company: str = "",
    encoder: EmbeddingEncoder | None = None,
    role_classifier: RoleClassifier | None = None,
    weights: Mapping[str, float] | None = None,
) -> BatchAnalysisBundle:
    """Parse and rank multiple resumes in memory while isolating per-file errors."""
    if not jd_text or not jd_text.strip():
        raise ValueError("Please provide a job description before ranking resumes.")
    if not uploads:
        raise ValueError("Please upload at least one resume file (PDF, DOCX, or TXT).")

    settings = get_runtime_settings()
    tax = get_default_taxonomy()
    job_spec = parse_job_description(
        jd_text,
        title=jd_title,
        company=jd_company,
        taxonomy=tax,
    )

    parsed_resumes: list[ParsedResume] = []
    errors: list[tuple[str, str]] = []
    for raw_bytes, filename in uploads:
        safe_name = sanitize_filename(filename or "upload")
        try:
            parsed = parse_resume_bytes(raw_bytes, safe_name, settings=settings)
            enriched = build_enriched_profile(parsed, taxonomy=tax).parsed_resume
            parsed_resumes.append(enriched)
        except (ResumeValidationError, ValueError) as exc:
            errors.append((safe_name, str(exc)))

    ranked: list[tuple[int, MatchResult]] = []
    if parsed_resumes:
        ranked = rank_resumes(
            parsed_resumes,
            job_spec,
            encoder=encoder,
            role_classifier=role_classifier,
            taxonomy=tax,
            weights=weights,
            include_ats=True,
        )

    return BatchAnalysisBundle(
        job_spec=job_spec,
        resumes=tuple(parsed_resumes),
        ranked_results=tuple(ranked),
        errors=tuple(errors),
    )
