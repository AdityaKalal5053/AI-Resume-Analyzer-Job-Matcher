"""Streamlit entry point for AI Resume Analyzer & Job Matcher."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

# Ensure src/ is importable even when launched without PYTHONPATH=src.
_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import streamlit as st  # noqa: E402

from resume_matcher.config import (  # noqa: E402
    APP_NAME,
    APP_VERSION,
    DEFAULT_MATCH_WEIGHTS,
    get_runtime_settings,
)
from resume_matcher.genai import HUMAN_IN_THE_LOOP_DISCLAIMER  # noqa: E402
from resume_matcher.ui.pages import (  # noqa: E402
    render_about_page,
    render_analyze_page,
    render_batch_page,
)
from resume_matcher.ui.services import (  # noqa: E402
    DEFAULT_ROLE_MODEL_PATH,
    has_local_minilm_cache,
    try_load_local_encoder,
    try_load_role_classifier,
)


@st.cache_resource(show_spinner=False)
def _cached_local_encoder():
    return try_load_local_encoder()


@st.cache_resource(show_spinner=False)
def _cached_role_classifier():
    return try_load_role_classifier()


def _safe_streamlit_secrets() -> Mapping[str, Any] | None:
    try:
        return dict(st.secrets)
    except Exception:
        return None


def _clear_session_data() -> None:
    next_nonce = int(st.session_state.get("widget_nonce", 0)) + 1
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.session_state["widget_nonce"] = next_nonce


def main() -> None:
    """Render the multi-page local-first AI Resume Analyzer & Job Matcher app."""
    st.set_page_config(
        page_title=APP_NAME,
        layout="wide",
        initial_sidebar_state="auto",
    )

    if "widget_nonce" not in st.session_state:
        st.session_state["widget_nonce"] = 0
    widget_nonce = int(st.session_state["widget_nonce"])

    st.markdown(
        "<style>.block-container { padding-top: 2rem; }</style>",
        unsafe_allow_html=True,
    )
    st.title(APP_NAME)
    st.caption(
        f"Version {APP_VERSION} — Explainable, privacy-aware decision support "
        "(runs locally when self-hosted; on hosted server when viewed via Streamlit Cloud)"
    )
    st.info(HUMAN_IN_THE_LOOP_DISCLAIMER)

    with st.sidebar:
        st.header("Navigation")
        page = st.radio(
            "Select view",
            options=["Analyze Resume", "Batch Ranking", "Methodology & Privacy"],
            label_visibility="collapsed",
        )

        st.divider()
        st.subheader("Analysis Engines")
        local_minilm_ready = has_local_minilm_cache()
        use_semantic = st.checkbox(
            "Use Local MiniLM Embeddings (CPU)",
            value=local_minilm_ready,
            disabled=not local_minilm_ready,
            help="Uses local Hugging Face cache only; never downloads models at startup.",
        )
        if not local_minilm_ready:
            st.caption("Local MiniLM cache not found; using lexical/skill-only mode.")

        role_model_ready = DEFAULT_ROLE_MODEL_PATH.exists()
        use_role_clf = st.checkbox(
            "Enable Auxiliary Role Classifier",
            value=False,
            disabled=not role_model_ready,
            help="Loads local models/role_classifier_e1.joblib for auxiliary context only.",
        )
        if not role_model_ready:
            st.caption("Auxiliary role classifier artifact not found (models/role_classifier_e1.joblib).")
        if not local_minilm_ready and not role_model_ready:
            st.caption(
                "Running in lightweight lexical/skill-only mode "
                "(optional MiniLM and E1 models not loaded)."
            )

        with st.expander("Match Weight Overrides"):
            w_sem = st.slider("Semantic", 0.0, 1.0, float(DEFAULT_MATCH_WEIGHTS["semantic"]), 0.05)
            w_skl = st.slider("Skill Overlap", 0.0, 1.0, float(DEFAULT_MATCH_WEIGHTS["skill"]), 0.05)
            w_lex = st.slider("Lexical", 0.0, 1.0, float(DEFAULT_MATCH_WEIGHTS["lexical"]), 0.05)
            w_exp = st.slider("Experience", 0.0, 1.0, float(DEFAULT_MATCH_WEIGHTS["experience"]), 0.05)
        weights = {"semantic": w_sem, "skill": w_skl, "lexical": w_lex, "experience": w_exp}
        if sum(weights.values()) <= 0.0:
            st.warning("All weights are 0; using default weights.")
            weights = dict(DEFAULT_MATCH_WEIGHTS)

        st.divider()
        st.subheader("Optional Gemini AI")
        runtime = get_runtime_settings()
        secrets_map = _safe_streamlit_secrets()
        enable_gemini = st.checkbox(
            "Enable Gemini Explanations",
            value=False,
            help="Off by default. Falls back cleanly to local deterministic summary.",
        )
        gemini_consent = False
        if enable_gemini:
            st.warning(
                "Privacy notice: Enabling Gemini sends PII-redacted, length-capped resume "
                "and JD excerpts to Google's Gemini API."
            )
            gemini_consent = st.checkbox(
                "I consent to sending redacted excerpts to Gemini API",
                value=False,
            )
            has_key = bool(runtime.gemini_api_key) or bool(
                secrets_map and secrets_map.get("GEMINI_API_KEY")
            )
            if not has_key:
                st.caption("No GEMINI_API_KEY detected; local deterministic fallback will be used.")

        st.divider()
        if st.button("Clear Session Data"):
            _clear_session_data()
            st.rerun()
        st.caption(
            "Clears uploads, parsed data, and results from app session state "
            "(does not claim secure physical memory erasure)."
        )

    encoder = None
    if use_semantic:
        encoder, enc_err = _cached_local_encoder()
        if enc_err:
            st.sidebar.warning(enc_err)

    role_classifier = None
    if use_role_clf:
        role_classifier, clf_err = _cached_role_classifier()
        if clf_err:
            st.sidebar.warning(clf_err)

    if page == "Analyze Resume":
        render_analyze_page(
            encoder=encoder,
            role_classifier=role_classifier,
            weights=weights,
            enable_gemini=enable_gemini,
            gemini_consent=gemini_consent,
            widget_nonce=widget_nonce,
            streamlit_secrets=secrets_map,
        )
    elif page == "Batch Ranking":
        render_batch_page(
            encoder=encoder,
            role_classifier=role_classifier,
            weights=weights,
            widget_nonce=widget_nonce,
        )
    else:
        render_about_page()


if __name__ == "__main__":
    main()
