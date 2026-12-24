"""Batch Resume Matching & Ranking Streamlit page."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import streamlit as st

from resume_matcher.embeddings import EmbeddingEncoder
from resume_matcher.genai import HUMAN_IN_THE_LOOP_DISCLAIMER
from resume_matcher.ml import RoleClassifier
from resume_matcher.reporting import build_batch_csv_export
from resume_matcher.ui.charts import (
    create_batch_ranking_chart,
    create_component_breakdown_chart,
    create_skill_gap_chart,
)
from resume_matcher.ui.services import (
    BatchAnalysisBundle,
    analyze_batch_resumes,
    load_synthetic_sample_catalog,
    read_synthetic_sample_bytes,
)

BATCH_RESULT_KEY = "batch_analysis_bundle"


def render_batch_page(
    *,
    encoder: EmbeddingEncoder | None,
    role_classifier: RoleClassifier | None,
    weights: Mapping[str, float],
    widget_nonce: int,
) -> None:
    """Render the Batch Resume Matching & Ranking page."""
    st.header("Batch Resume Matching & Ranking")
    st.caption(HUMAN_IN_THE_LOOP_DISCLAIMER)

    catalog = load_synthetic_sample_catalog()
    demo_jobs = catalog["jobs"]

    uploads = st.file_uploader(
        "Upload multiple resumes (PDF, DOCX, or TXT — max 5 MB each)",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        key=f"batch_resume_upload_{widget_nonce}",
    )
    use_demo_batch = st.checkbox(
        "Use all 8 synthetic demo resumes instead (for quick testing)",
        value=False,
        key=f"batch_use_demo_{widget_nonce}",
    )

    demo_jd_labels = ["(None)"] + [f"{j['id']} — {j['title']}" for j in demo_jobs]
    demo_jd_choice = st.selectbox(
        "Optional: load synthetic demo JD",
        options=demo_jd_labels,
        key=f"batch_demo_jd_{widget_nonce}",
    )
    default_jd = ""
    if demo_jd_choice != "(None)":
        idx = demo_jd_labels.index(demo_jd_choice) - 1
        jd_bytes, _ = read_synthetic_sample_bytes(demo_jobs[idx]["path"])
        default_jd = jd_bytes.decode("utf-8")

    jd_text = st.text_area(
        "Target Job Description",
        value=default_jd,
        height=180,
        key=f"batch_jd_text_{widget_nonce}_{demo_jd_choice}",
    )

    if st.button("Rank Resumes", type="primary"):
        items: list[tuple[bytes, str]] = []
        if use_demo_batch:
            for meta in catalog["resumes"]:
                data, name = read_synthetic_sample_bytes(meta["path"])
                items.append((data, name))
        elif uploads:
            for f in uploads:
                items.append((f.getvalue(), f.name))

        if not items:
            st.error("Upload at least one resume or enable the synthetic demo batch.")
        elif not jd_text.strip():
            st.error("Please provide a target job description.")
        else:
            try:
                with st.spinner(f"Analyzing and ranking {len(items)} resume(s)..."):
                    bundle = analyze_batch_resumes(
                        uploads=items,
                        jd_text=jd_text,
                        encoder=encoder,
                        role_classifier=role_classifier,
                        weights=weights,
                    )
                st.session_state[BATCH_RESULT_KEY] = bundle
            except ValueError as exc:
                st.error(str(exc))

    bundle: BatchAnalysisBundle | None = st.session_state.get(BATCH_RESULT_KEY)
    if bundle is None:
        return

    st.divider()
    if bundle.errors:
        st.warning(f"{len(bundle.errors)} file(s) could not be processed:")
        for fname, err in bundle.errors:
            st.markdown(f"- **{fname}**: {err}")

    if not bundle.ranked_results:
        st.info("No valid resumes were available to rank.")
        return

    labels = [
        f"#{rank} — {bundle.resumes[orig_idx].source_filename}"
        for rank, (orig_idx, _) in enumerate(bundle.ranked_results, start=1)
    ]
    results_only = [res for _, res in bundle.ranked_results]
    st.plotly_chart(create_batch_ranking_chart(labels, results_only))

    table_rows: list[list[Any]] = []
    for rank, (orig_idx, res) in enumerate(bundle.ranked_results, start=1):
        parsed = bundle.resumes[orig_idx]
        table_rows.append(
            [
                rank,
                parsed.source_filename,
                f"{res.overall_score:.1f}",
                f"{res.semantic_score:.1f}",
                f"{res.skill_score:.1f}",
                f"{res.lexical_score:.1f}",
                f"{res.experience_score:.1f}",
                f"{res.ats_report.overall_score:.1f}" if res.ats_report else "—",
                len(res.skill_gap.missing_required),
                f"{parsed.estimated_years_experience:.1f}"
                if parsed.estimated_years_experience is not None
                else "—",
                res.predicted_role_categories[0][0] if res.predicted_role_categories else "—",
            ]
        )
    headers = [
        "Rank",
        "Filename",
        "Overall",
        "Semantic",
        "Skill",
        "Lexical",
        "Experience",
        "ATS",
        "Missing Req",
        "Est. Exp (yrs)",
        "Aux Role",
    ]
    md_lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in table_rows:
        md_lines.append(
            "| " + " | ".join(str(v).replace("|", "\\|").replace("\n", " ") for v in row) + " |"
        )
    st.markdown("\n".join(md_lines))

    csv_bytes = build_batch_csv_export(bundle.ranked_results, bundle.resumes, bundle.job_spec)
    st.download_button(
        label="Download Batch Ranking CSV",
        data=csv_bytes,
        file_name="batch_resume_ranking.csv",
        mime="text/csv",
    )

    st.subheader("Inspect Candidate Details")
    selected_label = st.selectbox("Select ranked resume", options=labels)
    sel_pos = labels.index(selected_label)
    sel_orig_idx, sel_res = bundle.ranked_results[sel_pos]
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(create_component_breakdown_chart(sel_res))
    with c2:
        st.plotly_chart(create_skill_gap_chart(sel_res.skill_gap))
    st.caption(f"Inspecting: {bundle.resumes[sel_orig_idx].source_filename}")
    for note in sel_res.notes:
        st.markdown(f"- {note}")
