"""Single Resume Analysis Streamlit page."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import streamlit as st

from resume_matcher.ats import ATS_DISCLAIMER
from resume_matcher.embeddings import EmbeddingEncoder
from resume_matcher.ml import RoleClassifier
from resume_matcher.reporting import build_csv_export, build_json_export, build_pdf_report
from resume_matcher.security import ResumeValidationError, detect_pii_counts
from resume_matcher.ui.charts import (
    create_ats_categories_chart,
    create_component_breakdown_chart,
    create_overall_score_gauge,
    create_skill_gap_chart,
)
from resume_matcher.ui.services import (
    SingleAnalysisBundle,
    analyze_single_resume,
    load_synthetic_sample_catalog,
    read_synthetic_sample_bytes,
)

SINGLE_RESULT_KEY = "single_analysis_bundle"


def _render_md_table(headers: list[str], rows: list[list[Any]]) -> None:
    """Render a clean Markdown table without relying on pyarrow/Arrow serialization."""
    if not rows:
        return

    def _esc(val: Any) -> str:
        return str(val).replace("|", "\\|").replace("\n", " ").strip()

    lines = [
        "| " + " | ".join(_esc(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_esc(cell) for cell in row) + " |")
    st.markdown("\n".join(lines))


def _render_skill_badges(title: str, skills: tuple[str, ...], detail: Any) -> None:
    st.markdown(f"**{title} ({len(skills)})**")
    if not skills:
        st.caption("None detected.")
        return
    rows = [
        [
            skill,
            detail.skill_categories.get(skill, ""),
            ", ".join(detail.resume_evidence_sections.get(skill, ())) or "—",
        ]
        for skill in skills
    ]
    _render_md_table(["Skill", "Category", "Resume Sections"], rows)


def _render_results(bundle: SingleAnalysisBundle) -> None:
    res = bundle.match_result
    parsed = bundle.parsed_resume
    jd = bundle.job_spec
    exp = bundle.explanation

    if bundle.is_synthetic_demo:
        st.warning("SYNTHETIC DEMO DATA — Not a real candidate or job posting.")
    for warn in bundle.warnings:
        st.warning(warn)

    tab_overview, tab_skills, tab_ats, tab_export = st.tabs(
        ["Overview", "Skills & Experience", "ATS Readiness", "Explanation & Exports"]
    )

    with tab_overview:
        col_g, col_k = st.columns([1.0, 1.4])
        with col_g:
            st.plotly_chart(
                create_overall_score_gauge(res.overall_score),
                config={"displayModeBar": False},
            )
        with col_k:
            req_matched = len(bundle.skill_detail.matched_required)
            req_total = req_matched + len(bundle.skill_detail.missing_required)
            req_display = f"{req_matched}/{req_total}" if req_total > 0 else "—"
            k1, k2, k3 = st.columns(3)
            k1.metric(
                "Semantic",
                f"{res.semantic_score:.1f}",
                help="Scale: /100. Cosine similarity of local CPU MiniLM embeddings (if enabled).",
            )
            k2.metric(
                "Skill Overlap",
                f"{res.skill_score:.1f}",
                help="Scale: /100. Tiered JD taxonomy skill alignment (exact matches prioritized).",
            )
            k3.metric(
                "Lexical",
                f"{res.lexical_score:.1f}",
                help="Scale: /100. Pair-local TF-IDF cosine similarity between resume and JD text.",
            )
            k4, k5, k6 = st.columns(3)
            k4.metric(
                "Experience",
                f"{res.experience_score:.1f}",
                help="Scale: /100. Compares interval-merged resume years to JD minimum requirement.",
            )
            k5.metric(
                "ATS Heuristic",
                f"{res.ats_report.overall_score:.1f}" if res.ats_report else "N/A",
                help="Scale: /100. Transparent 5-category heuristic checklist (non-proprietary).",
            )
            k6.metric(
                "Req. Skills Met",
                req_display,
                help="Matched required JD skills vs total required JD skills.",
            )
            st.caption("Component and ATS scores are shown on a /100 scale.")

        st.plotly_chart(
            create_component_breakdown_chart(res),
            config={"displayModeBar": False},
        )

        if res.predicted_role_categories:
            st.subheader("Auxiliary ML Role Prediction (Context Only)")
            st.caption(
                "Predicted from public sample resumes (opensporks/resumes). "
                "Does not modify the match score or automate hiring decisions."
            )
            _render_md_table(
                ["Category", "Probability (%)"],
                [[cat, round(prob * 100.0, 1)] for cat, prob in res.predicted_role_categories],
            )

        st.subheader("Key Notes & Reasoning")
        for note in res.notes:
            st.markdown(f"- {note}")

        if res.top_evidence_pairs:
            st.subheader("Top Matching Evidence Pairs")
            _render_md_table(
                ["Section", "Similarity", "Method", "Resume Snippet", "JD Snippet"],
                [
                    [
                        p.get("section", ""),
                        f"{float(p.get('similarity', 0.0)):.2f}",
                        p.get("method", ""),
                        p.get("resume_snippet", ""),
                        p.get("jd_snippet", ""),
                    ]
                    for p in res.top_evidence_pairs
                ],
            )

    with tab_skills:
        st.plotly_chart(
            create_skill_gap_chart(res.skill_gap),
            config={"displayModeBar": False},
        )

        c_left, c_right = st.columns(2)
        with c_left:
            _render_skill_badges("Matched Required Skills", bundle.skill_detail.matched_required, bundle.skill_detail)
            _render_skill_badges("Matched Preferred Skills", bundle.skill_detail.matched_preferred, bundle.skill_detail)
        with c_right:
            _render_skill_badges("Missing Required Skills", bundle.skill_detail.missing_required, bundle.skill_detail)
            _render_skill_badges("Missing Preferred Skills", bundle.skill_detail.missing_preferred, bundle.skill_detail)

        if bundle.skill_detail.matched_general or bundle.skill_detail.missing_general:
            g_l, g_r = st.columns(2)
            with g_l:
                _render_skill_badges("Matched General JD Skills", bundle.skill_detail.matched_general, bundle.skill_detail)
            with g_r:
                _render_skill_badges("Missing General JD Skills", bundle.skill_detail.missing_general, bundle.skill_detail)

        st.divider()
        e1, e2, e3 = st.columns(3)
        est_exp = (
            f"{parsed.estimated_years_experience:.1f} years"
            if parsed.estimated_years_experience is not None
            else "Not reliably detected"
        )
        req_exp = (
            f"{jd.min_years_experience:.1f}+ years"
            if jd.min_years_experience is not None
            else "Not specified"
        )
        e1.metric("Estimated Resume Experience", est_exp)
        e2.metric("JD Minimum Experience", req_exp)
        e3.metric("Education Detected", ", ".join(parsed.education_levels) or "None detected")

    with tab_ats:
        ats = res.ats_report
        if ats is None:
            st.info("ATS-readiness report was not generated for this run.")
        else:
            st.info(ATS_DISCLAIMER)
            st.metric("Overall ATS-Readiness Heuristic", f"{ats.overall_score:.1f}/100")
            st.plotly_chart(
                create_ats_categories_chart(ats),
                config={"displayModeBar": False},
            )
            _render_md_table(
                ["Category", "Check", "Status", "Score (%)", "Detail", "Recommendation"],
                [
                    [
                        c.category,
                        c.name,
                        "Pass" if c.passed else "Review",
                        int(round(c.score * 100.0, 0)),
                        c.detail,
                        c.recommendation or "—",
                    ]
                    for c in ats.checks
                ],
            )

    with tab_export:
        if exp.source == "gemini":
            st.success(f"Narrative source: Gemini AI ({exp.model_used}) using PII-redacted excerpts.")
        else:
            reason = f" (reason: {exp.fallback_reason})" if exp.fallback_reason else ""
            st.info(f"Narrative source: Local Deterministic Fallback{reason}.")

        st.caption(exp.disclaimer)
        st.markdown(f"**Summary:** {exp.narrative_summary}")

        ec1, ec2, ec3 = st.columns(3)
        with ec1:
            st.markdown("**Strengths**")
            for item in exp.strengths:
                st.markdown(f"- {item}")
        with ec2:
            st.markdown("**Skill-Gap Priorities**")
            for item in exp.skill_gap_priorities:
                st.markdown(f"- {item}")
        with ec3:
            st.markdown("**ATS Improvement Tips**")
            for item in exp.ats_improvement_tips:
                st.markdown(f"- {item}")

        st.divider()
        st.subheader("Privacy-Safe Exports (PII Redacted)")
        st.caption("Raw resume text and unredacted PII are excluded from all downloaded files.")

        json_bytes = build_json_export(
            res,
            parsed,
            jd,
            explanation=exp,
            include_redacted_text=False,
            is_synthetic_demo=bundle.is_synthetic_demo,
        )
        csv_bytes = build_csv_export(res, parsed, jd, skill_detail=bundle.skill_detail)
        pdf_bytes = build_pdf_report(
            res,
            parsed,
            jd,
            explanation=exp,
            skill_detail=bundle.skill_detail,
            is_synthetic_demo=bundle.is_synthetic_demo,
        )

        d1, d2, d3 = st.columns(3)
        d1.download_button(
            label="Download JSON Report",
            data=json_bytes,
            file_name="resume_match_report.json",
            mime="application/json",
            use_container_width=True,
        )
        d2.download_button(
            label="Download CSV Breakdown",
            data=csv_bytes,
            file_name="resume_match_breakdown.csv",
            mime="text/csv",
            use_container_width=True,
        )
        d3.download_button(
            label="Download PDF Report",
            data=pdf_bytes,
            file_name="resume_match_report.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True,
        )

        with st.expander("Preview Redacted Resume Text (Privacy Check)"):
            counts = detect_pii_counts(parsed.clean_text or "")
            if counts:
                st.caption(
                    "Redacted PII counts (raw values hidden): "
                    + ", ".join(f"{k}: {v}" for k, v in counts.items())
                )
            else:
                st.caption("No standard PII patterns detected.")
            st.text_area(
                "Redacted text",
                value=parsed.redacted_text,
                height=220,
                disabled=True,
                label_visibility="collapsed",
            )


def render_analyze_page(
    *,
    encoder: EmbeddingEncoder | None,
    role_classifier: RoleClassifier | None,
    weights: Mapping[str, float],
    enable_gemini: bool,
    gemini_consent: bool,
    widget_nonce: int,
    streamlit_secrets: Mapping[str, Any] | None = None,
) -> None:
    """Render the Single Resume Analysis page."""
    st.header("Analyze Resume vs Job Description")

    catalog = load_synthetic_sample_catalog()
    demo_resumes = catalog["resumes"]
    demo_jobs = catalog["jobs"]

    col_res, col_jd = st.columns(2)
    with col_res:
        st.subheader("1. Resume Input")
        uploaded = st.file_uploader(
            "Upload resume (PDF, DOCX, or TXT — max 5 MB)",
            type=["pdf", "docx", "txt"],
            key=f"single_resume_upload_{widget_nonce}",
        )
        demo_res_labels = ["(None)"] + [
            f"{r['id']} — {r['path'].split('/')[-1]}" for r in demo_resumes
        ]
        demo_res_choice = st.selectbox(
            "Or load synthetic demo resume",
            options=demo_res_labels,
            key=f"single_demo_res_{widget_nonce}",
        )

    with col_jd:
        st.subheader("2. Job Description")
        demo_jd_labels = ["(None)"] + [f"{j['id']} — {j['title']}" for j in demo_jobs]
        demo_jd_choice = st.selectbox(
            "Optional: load synthetic demo JD",
            options=demo_jd_labels,
            key=f"single_demo_jd_{widget_nonce}",
        )
        default_jd_text = ""
        if demo_jd_choice != "(None)":
            jd_idx = demo_jd_labels.index(demo_jd_choice) - 1
            jd_bytes, _ = read_synthetic_sample_bytes(demo_jobs[jd_idx]["path"])
            default_jd_text = jd_bytes.decode("utf-8")

        jd_text = st.text_area(
            "Paste Job Description text",
            value=default_jd_text,
            height=190,
            key=f"single_jd_text_{widget_nonce}_{demo_jd_choice}",
            placeholder="Paste required skills, preferred skills, experience, and responsibilities...",
        )
        jt_col, jc_col = st.columns(2)
        jd_title = jt_col.text_input("Job Title (optional)", key=f"single_jd_title_{widget_nonce}")
        jd_company = jc_col.text_input("Company (optional)", key=f"single_jd_company_{widget_nonce}")

    if st.button("Analyze Match", type="primary", use_container_width=True):
        file_bytes: bytes | None = None
        filename = ""
        is_demo = demo_jd_choice != "(None)"

        if uploaded is not None:
            file_bytes = uploaded.getvalue()
            filename = uploaded.name
        elif demo_res_choice != "(None)":
            res_idx = demo_res_labels.index(demo_res_choice) - 1
            file_bytes, filename = read_synthetic_sample_bytes(demo_resumes[res_idx]["path"])
            is_demo = True

        if file_bytes is None:
            st.error("Please upload a resume file or select a synthetic demo resume.")
        elif not jd_text.strip():
            st.error("Please paste a job description or load a synthetic demo JD.")
        else:
            try:
                with st.spinner("Parsing resume, extracting skills, and scoring alignment..."):
                    bundle = analyze_single_resume(
                        file_bytes=file_bytes,
                        filename=filename,
                        jd_text=jd_text,
                        jd_title=jd_title,
                        jd_company=jd_company,
                        encoder=encoder,
                        role_classifier=role_classifier,
                        weights=weights,
                        enable_gemini=enable_gemini,
                        gemini_consent=gemini_consent,
                        streamlit_secrets=streamlit_secrets,
                        is_synthetic_demo=is_demo,
                    )
                st.session_state[SINGLE_RESULT_KEY] = bundle
            except (ResumeValidationError, ValueError, FileNotFoundError) as exc:
                st.error(f"Could not analyze resume: {exc}")

    bundle = st.session_state.get(SINGLE_RESULT_KEY)
    if bundle is not None:
        st.divider()
        _render_results(bundle)
