"""Methodology, Privacy, and Limitations Streamlit page."""

from __future__ import annotations

import streamlit as st

from resume_matcher.ats import ATS_DISCLAIMER
from resume_matcher.config import DEFAULT_ATS_WEIGHTS, DEFAULT_MATCH_WEIGHTS


def render_about_page() -> None:
    """Render transparent documentation on scoring, privacy, and model limits."""
    st.header("Methodology, Privacy & Limitations")

    st.subheader("Hybrid Match Score (Configurable Defaults)")
    st.markdown(
        f"- **Semantic similarity:** **{DEFAULT_MATCH_WEIGHTS['semantic'] * 100:.0f}%** "
        "(`all-MiniLM-L6-v2` with tokenizer-aware chunking, when available)\n"
        f"- **Skill overlap:** **{DEFAULT_MATCH_WEIGHTS['skill'] * 100:.0f}%** "
        "(exact taxonomy matches prioritized over semantic fallback ≥ **0.72**)\n"
        f"- **Lexical similarity:** **{DEFAULT_MATCH_WEIGHTS['lexical'] * 100:.0f}%** "
        "(pair-local TF-IDF cosine similarity)\n"
        f"- **Experience relevance:** **{DEFAULT_MATCH_WEIGHTS['experience'] * 100:.0f}%** "
        "(date-range interval merging; missing resume experience is flagged, never fabricated)"
    )
    st.caption(
        "When MiniLM is unavailable (for example, on the slim `deploy-cloud` deployment or "
        "without a local Hugging Face cache), active weights automatically renormalize across "
        "Skill Overlap, Lexical Similarity, and Experience Relevance. Initial weights are "
        "configurable heuristics and are not yet validated against a real-world audited "
        "resume-JD relevance benchmark."
    )

    st.subheader("ATS-Readiness Heuristic Rubric")
    st.markdown(
        f"- **Parseability:** **{DEFAULT_ATS_WEIGHTS['parseability'] * 100:.0f}%**\n"
        f"- **Section completeness:** **{DEFAULT_ATS_WEIGHTS['sections'] * 100:.0f}%**\n"
        f"- **JD keyword/skill alignment:** **{DEFAULT_ATS_WEIGHTS['keywords'] * 100:.0f}%**\n"
        f"- **Impact language:** **{DEFAULT_ATS_WEIGHTS['impact'] * 100:.0f}%**\n"
        f"- **Readability:** **{DEFAULT_ATS_WEIGHTS['readability'] * 100:.0f}%**"
    )
    st.caption(ATS_DISCLAIMER)

    st.subheader("Auxiliary ML Role Classifier Limitations")
    st.markdown(
        "- Trained on public mock/sample resumes (`opensporks/resumes`, 24 categories).\n"
        "- Minority categories (`AGRICULTURE`, `AUTOMOBILE`, `BPO`) have low sample counts and higher variance.\n"
        "- Category predictions are strictly auxiliary context and **do not affect match scores**.\n"
        "- **Deployment availability:** The trained `E1` model artifact is gitignored and is "
        "**not bundled** in `deploy-cloud` (available when running locally with the artifact)."
    )

    st.subheader("Privacy, Hosting & Responsible Use")
    st.markdown(
        "- **Where processing happens:** When accessed via **Streamlit Community Cloud**, "
        "uploaded resumes and job descriptions are transmitted to and processed **temporarily "
        "on the hosted cloud server** (not on your local device). To keep documents strictly on "
        "your own machine, clone the repository and run the app locally (`main` branch).\n"
        "- **Temporary in-memory handling:** Application parsing, NLP extraction, matching, "
        "and export generation operate in memory during your active session. **Do not upload "
        "real or sensitive personal resumes to the public demo** — use the built-in **100% "
        "synthetic demo samples** instead.\n"
        "- **No persistent application storage:** This application does not save uploaded "
        "resumes, job descriptions, or results to a database, disk files, or application logs. "
        "However, on Streamlit Community Cloud, this app cannot guarantee how the hosting "
        "platform handles transient upload buffers, network transit, or infrastructure logs.\n"
        "- **Optional Gemini AI:** Disabled by default. On `deploy-cloud`, `google-genai` and "
        "API keys are **intentionally excluded**, so explanations always use the **deterministic "
        "local fallback** and no resume content is sent to external LLM APIs. Optional Gemini "
        "explanations are available only when self-hosted with `google-genai`, your own "
        "`GEMINI_API_KEY`, the opt-in toggle, and explicit privacy consent (sending "
        "PII-redacted, length-capped excerpts only).\n"
        "- **Exports:** JSON, CSV, and PDF exports exclude raw resume text and unredacted PII; "
        "CSV cells neutralize spreadsheet formulas.\n"
        "- **Session cleanup:** The **Clear Session Data** button deletes uploads, parsed "
        "objects, and results from Streamlit's `st.session_state` and resets widget keys. It "
        "resets **application session state only** and does **not** guarantee erasure of "
        "physical server RAM, transient hosting-platform buffers, or already-downloaded files.\n"
        "- **Synthetic demo data:** Built-in sample resumes and JDs are 100% synthetic and "
        "labeled accordingly."
    )
