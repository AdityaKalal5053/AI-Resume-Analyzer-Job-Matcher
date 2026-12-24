"""Optional Gemini GenAI advisor with strict validation and deterministic local fallback.

Privacy & safety invariants:
- Disabled by default unless ENABLE_GEMINI=true AND a non-placeholder key is configured.
- Never logs API keys, raw resume text, redacted excerpts, or job description content.
- Never alters factual MatchResult scores; falls back deterministically on any error.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from resume_matcher.config import RuntimeSettings, get_runtime_settings
from resume_matcher.genai.fallback import (
    GEMINI_GENERATED_DISCLAIMER,
    MatchExplanation,
    build_factual_summary,
    build_local_explanation,
)
from resume_matcher.genai.prompts import (
    DEFAULT_MAX_EXCERPT_CHARS,
    SYSTEM_INSTRUCTION,
    build_advisor_prompt,
)
from resume_matcher.schemas import JobSpec, MatchResult, ParsedResume

logger = logging.getLogger(__name__)

_PLACEHOLDER_KEY = "your_gemini_api_key_here"
DEFAULT_TIMEOUT_SECONDS = 15.0
DEFAULT_MAX_RETRIES = 1
DEFAULT_RETRY_BACKOFF_SECONDS = 0.5

_UNSAFE_HIRING_VERDICT_RE = re.compile(
    r"\b(?:auto[- ]?reject|automatically\s+reject(?:ed)?|automatically\s+disqualif(?:y|ied)|"
    r"definitely\s+(?:hire|reject)|must\s+(?:hire|reject)|do\s+not\s+hire|"
    r"disqualify\s+this\s+candidate|reject\s+this\s+candidate|recommend\s+rejecting)\b",
    re.IGNORECASE,
)


class _GeminiNarrativePayload(BaseModel):
    """Strict JSON payload validated from optional Gemini responses."""

    model_config = ConfigDict(extra="forbid")

    narrative_summary: str = Field(min_length=1, max_length=1500)
    strengths: list[str] = Field(default_factory=list, max_length=8)
    skill_gap_priorities: list[str] = Field(default_factory=list, max_length=8)
    ats_improvement_tips: list[str] = Field(default_factory=list, max_length=8)


@dataclass(frozen=True)
class AdvisorConfig:
    """Validated runtime configuration for optional Gemini explanations."""

    enable_gemini: bool = False
    api_key: str | None = field(default=None, repr=False)
    model_name: str = "gemini-2.5-flash"
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_MAX_RETRIES
    retry_backoff_seconds: float = DEFAULT_RETRY_BACKOFF_SECONDS
    max_excerpt_chars: int = DEFAULT_MAX_EXCERPT_CHARS


def _parse_bool_value(raw: Any, default: bool = False) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    return default


def _clean_api_key(raw: Any) -> str | None:
    if raw is None:
        return None
    cleaned = str(raw).strip()
    if not cleaned or cleaned == _PLACEHOLDER_KEY:
        return None
    return cleaned


def resolve_advisor_config(
    *,
    settings: RuntimeSettings | None = None,
    streamlit_secrets: Mapping[str, Any] | None = None,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_backoff_seconds: float = DEFAULT_RETRY_BACKOFF_SECONDS,
    max_excerpt_chars: int = DEFAULT_MAX_EXCERPT_CHARS,
) -> AdvisorConfig:
    """Resolve Gemini opt-in settings from RuntimeSettings and optional Streamlit secrets."""
    runtime = settings if settings is not None else get_runtime_settings()

    enable = runtime.enable_gemini
    api_key = _clean_api_key(runtime.gemini_api_key)
    model_name = runtime.gemini_model

    if streamlit_secrets:
        if not enable and "ENABLE_GEMINI" in streamlit_secrets:
            enable = _parse_bool_value(streamlit_secrets.get("ENABLE_GEMINI"), default=False)
        if api_key is None and "GEMINI_API_KEY" in streamlit_secrets:
            api_key = _clean_api_key(streamlit_secrets.get("GEMINI_API_KEY"))
        secret_model = streamlit_secrets.get("GEMINI_MODEL")
        if secret_model and str(secret_model).strip() and model_name == "gemini-2.5-flash":
            model_name = str(secret_model).strip()

    return AdvisorConfig(
        enable_gemini=enable,
        api_key=api_key,
        model_name=model_name,
        timeout_seconds=max(1.0, float(timeout_seconds)),
        max_retries=max(0, int(max_retries)),
        retry_backoff_seconds=max(0.0, float(retry_backoff_seconds)),
        max_excerpt_chars=max(200, int(max_excerpt_chars)),
    )


def _contains_unsafe_verdict(payload: _GeminiNarrativePayload) -> bool:
    combined = " ".join(
        [
            payload.narrative_summary,
            *payload.strengths,
            *payload.skill_gap_priorities,
            *payload.ats_improvement_tips,
        ]
    )
    return bool(_UNSAFE_HIRING_VERDICT_RE.search(combined))


def _classify_api_error(exc: Exception) -> tuple[str, bool]:
    """Map SDK/HTTP exceptions to (safe_reason_code, is_retryable) without echoing secrets."""
    if isinstance(exc, TimeoutError):
        return "timeout", True
    if isinstance(exc, ImportError):
        return "sdk_missing", False

    status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if status == 429:
        return "rate_limited", True
    if status in {401, 403}:
        return "auth_error", False
    if isinstance(status, int) and 500 <= status <= 599:
        return "api_error", True

    msg = type(exc).__name__.lower() + " " + str(exc).lower()
    if "timeout" in msg or "timed out" in msg:
        return "timeout", True
    if "429" in msg or "rate limit" in msg or "resource_exhausted" in msg:
        return "rate_limited", True
    if "401" in msg or "403" in msg or "unauthorized" in msg or "api key" in msg:
        return "auth_error", False
    return "api_error", False


def _default_client_factory(api_key: str, timeout_seconds: float) -> Any:
    """Lazily import google.genai and build a configured client (never called when disabled)."""
    from google import genai
    from google.genai import types

    timeout_ms = max(1000, int(timeout_seconds * 1000))
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=timeout_ms),
    )


def _invoke_gemini_json(
    client: Any,
    *,
    model_name: str,
    prompt: str,
    system_instruction: str,
) -> str:
    """Execute a single structured-JSON Gemini call and return raw response text."""
    try:
        from google.genai import types

        gen_config: Any = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.2,
            response_mime_type="application/json",
            response_schema=_GeminiNarrativePayload,
        )
    except ImportError:
        # Allows unit tests with pure fake clients even if SDK types are absent.
        gen_config = {
            "system_instruction": system_instruction,
            "temperature": 0.2,
            "response_mime_type": "application/json",
        }

    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=gen_config,
    )
    text = getattr(response, "text", None)
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty response text from Gemini.")
    return text.strip()


ClientFactory = Callable[[str, float], Any]


class GeminiAdvisor:
    """Optional Gemini explanation generator with deterministic local fallback."""

    def __init__(
        self,
        config: AdvisorConfig | None = None,
        *,
        client_factory: ClientFactory | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.config = config if config is not None else resolve_advisor_config()
        self._client_factory = client_factory or _default_client_factory
        self._sleep_fn = sleep_fn or time.sleep

    def explain(
        self,
        match_result: MatchResult,
        *,
        parsed_resume: ParsedResume | None = None,
        job_spec: JobSpec | None = None,
    ) -> MatchExplanation:
        """Generate a validated Gemini explanation or fall back deterministically."""
        if not self.config.enable_gemini:
            return build_local_explanation(match_result, fallback_reason="gemini_disabled")
        if not self.config.api_key:
            return build_local_explanation(match_result, fallback_reason="missing_api_key")

        factual = build_factual_summary(match_result)
        # Strictly prefer redacted_text; never send raw_text externally.
        resume_source = ""
        if parsed_resume is not None:
            resume_source = parsed_resume.redacted_text or parsed_resume.clean_text
        jd_source = ""
        if job_spec is not None:
            jd_source = job_spec.clean_text or job_spec.raw_text

        prompt = build_advisor_prompt(
            factual_summary=factual,
            resume_redacted_text=resume_source,
            jd_text=jd_source,
            max_excerpt_chars=self.config.max_excerpt_chars,
        )

        try:
            client = self._client_factory(self.config.api_key, self.config.timeout_seconds)
        except Exception as exc:
            reason, _ = _classify_api_error(exc)
            logger.warning("Gemini client init failed; using local fallback (reason=%s).", reason)
            return build_local_explanation(match_result, fallback_reason=reason)

        last_reason = "api_error"
        for attempt in range(self.config.max_retries + 1):
            try:
                raw_json = _invoke_gemini_json(
                    client,
                    model_name=self.config.model_name,
                    prompt=prompt,
                    system_instruction=SYSTEM_INSTRUCTION,
                )
            except ValueError:
                logger.warning("Gemini returned empty response; using local fallback.")
                return build_local_explanation(match_result, fallback_reason="invalid_response")
            except Exception as exc:
                reason, retryable = _classify_api_error(exc)
                last_reason = reason
                if retryable and attempt < self.config.max_retries:
                    self._sleep_fn(self.config.retry_backoff_seconds * (2**attempt))
                    continue
                logger.warning(
                    "Gemini request failed; using local fallback (reason=%s, attempt=%d).",
                    reason,
                    attempt + 1,
                )
                return build_local_explanation(match_result, fallback_reason=reason)

            try:
                payload = _GeminiNarrativePayload.model_validate_json(raw_json)
            except (ValidationError, ValueError):
                logger.warning("Gemini JSON failed schema validation; using local fallback.")
                return build_local_explanation(match_result, fallback_reason="invalid_response")

            if _contains_unsafe_verdict(payload):
                logger.warning("Gemini output contained unsafe hiring verdict; using local fallback.")
                return build_local_explanation(match_result, fallback_reason="unsafe_output")

            return MatchExplanation(
                source="gemini",
                model_used=self.config.model_name,
                fallback_reason=None,
                factual_summary=factual,
                narrative_summary=payload.narrative_summary.strip(),
                strengths=[s.strip() for s in payload.strengths if s.strip()],
                skill_gap_priorities=[
                    s.strip() for s in payload.skill_gap_priorities if s.strip()
                ],
                ats_improvement_tips=[
                    s.strip() for s in payload.ats_improvement_tips if s.strip()
                ],
                disclaimer=GEMINI_GENERATED_DISCLAIMER,
            )

        return build_local_explanation(match_result, fallback_reason=last_reason)


def generate_match_explanation(
    match_result: MatchResult,
    *,
    parsed_resume: ParsedResume | None = None,
    job_spec: JobSpec | None = None,
    settings: RuntimeSettings | None = None,
    streamlit_secrets: Mapping[str, Any] | None = None,
    client_factory: ClientFactory | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> MatchExplanation:
    """Convenience entry point resolving config and returning Gemini or local explanation."""
    config = resolve_advisor_config(
        settings=settings,
        streamlit_secrets=streamlit_secrets,
    )
    advisor = GeminiAdvisor(
        config=config,
        client_factory=client_factory,
        sleep_fn=sleep_fn,
    )
    return advisor.explain(
        match_result,
        parsed_resume=parsed_resume,
        job_spec=job_spec,
    )
