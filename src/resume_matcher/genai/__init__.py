"""Optional Gemini API integration and deterministic local fallback advisor."""

from resume_matcher.genai.advisor import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_RETRY_BACKOFF_SECONDS,
    DEFAULT_TIMEOUT_SECONDS,
    AdvisorConfig,
    GeminiAdvisor,
    generate_match_explanation,
    resolve_advisor_config,
)
from resume_matcher.genai.fallback import (
    GEMINI_GENERATED_DISCLAIMER,
    HUMAN_IN_THE_LOOP_DISCLAIMER,
    LOCAL_FALLBACK_DISCLAIMER,
    MatchExplanation,
    build_factual_summary,
    build_local_explanation,
)
from resume_matcher.genai.prompts import (
    DEFAULT_MAX_EXCERPT_CHARS,
    SYSTEM_INSTRUCTION,
    build_advisor_prompt,
    neutralize_delimiters,
    prepare_untrusted_excerpt,
)

__all__ = [
    "DEFAULT_MAX_EXCERPT_CHARS",
    "DEFAULT_MAX_RETRIES",
    "DEFAULT_RETRY_BACKOFF_SECONDS",
    "DEFAULT_TIMEOUT_SECONDS",
    "GEMINI_GENERATED_DISCLAIMER",
    "HUMAN_IN_THE_LOOP_DISCLAIMER",
    "LOCAL_FALLBACK_DISCLAIMER",
    "SYSTEM_INSTRUCTION",
    "AdvisorConfig",
    "GeminiAdvisor",
    "MatchExplanation",
    "build_advisor_prompt",
    "build_factual_summary",
    "build_local_explanation",
    "generate_match_explanation",
    "neutralize_delimiters",
    "prepare_untrusted_excerpt",
    "resolve_advisor_config",
]
