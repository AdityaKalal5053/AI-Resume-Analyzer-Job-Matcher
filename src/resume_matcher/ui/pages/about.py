"""Methodology, Privacy, and Limitations Streamlit page."""

from __future__ import annotations

import streamlit as st

from resume_matcher.ats import ATS_DISCLAIMER
from resume_matcher.config import DEFAULT_ATS_WEIGHTS, DEFAULT_MATCH_WEIGHTS
from resume_matcher.genai import HUMAN_IN_THE_LOOP_DISCLAIMER


def render_about_page() -> None:
    """Render transparent documentation on scoring, privacy, and model limits."""
    st.header("Methodology, Privacy & Limitations")
    st.info(HUMAN_IN_THE_LOOP_DISCLAIMER)

    st.subheader("Hybrid Match Score (Configurable Defaults)")
    st.markdown(
        f"- **Semantic similarity:** `{DEFAULT_MATCH_WEIGHTS['semantic'] * 100:.0f}%` "
        "(local CPU `all-MiniLM-L6-v2` with tokenizer-aware chunking)\n"
        f"- **Skill overlap:** `{DEFAULT_MATCH_WEIGHTS['skill'] * 100:.0f}%` "
        "(exact taxonomy matches prioritized over semantic fallback ≥ `0.72`)\n"
        f"- **Lexical similarity:** `{DEFAULT_MATCH_WEIGHTS['lexical'] * 100:.0f}%` "
        "(pair-local TF-IDF cosine similarity)\n"
        f"- **Experience relevance:** `{DEFAULT_MATCH_WEIGHTS['experience'] * 100:.0f}%` "
        "(date-range interval merging; missing resume experience is flagged, never fabricated)"
    )
    st.caption(
        "Note: Initial weights are configurable heuristics and are not yet validated against "
        "a real-world audited resume-JD relevance benchmark."
    )

    st.subheader("ATS-Readiness Heuristic Rubric")
    st.markdown(
        f"- Parseability: `{DEFAULT_ATS_WEIGHTS['parseability'] * 100:.0f}%`\n"
        f"- Section completeness: `{DEFAULT_ATS_WEIGHTS['sections'] * 100:.0f}%`\n"
        f"- JD keyword/skill alignment: `{DEFAULT_ATS_WEIGHTS['keywords'] * 100:.0f}%`\n"
        f"- Impact language: `{DEFAULT_ATS_WEIGHTS['impact'] * 100:.0f}%`\n"
        f"- Readability: `{DEFAULT_ATS_WEIGHTS['readability'] * 100:.0f}%`"
    )
    st.caption(ATS_DISCLAIMER)

    st.subheader("Auxiliary ML Role Classifier Limitations")
    st.markdown(
        "- Trained on public mock/sample resumes (`opensporks/resumes`, 24 categories).\n"
        "- Minority categories (`AGRICULTURE`, `AUTOMOBILE`, `BPO`) have low sample counts and higher variance.\n"
        "- Category predictions are strictly auxiliary context and **do not affect match scores**."
    )

    st.subheader("Privacy & Responsible Use")
    st.markdown(
        "- **Local-first processing:** Parsing, NLP, MiniLM embeddings, matching, and exports run in memory on your machine.\n"
        "- **No persistent cloud storage:** Uploaded resumes and job descriptions are not written to logs or disk.\n"
        "- **Optional Gemini AI:** Disabled by default. Requires toggle, explicit privacy consent, and a configured API key; "
        "only PII-redacted, length-capped excerpts are sent.\n"
        "- **Exports:** JSON, CSV, and PDF exports exclude raw resume text and unredacted PII; CSV cells neutralize spreadsheet formulas.\n"
        "- **Session cleanup:** The **Clear Session Data** button removes uploads, parsed objects, and results from `st.session_state` "
        "(it resets application session state and does not claim secure physical RAM erasure).\n"
        "- **Synthetic demo data:** Built-in sample resumes and JDs are 100% synthetic and labeled accordingly."
    )
