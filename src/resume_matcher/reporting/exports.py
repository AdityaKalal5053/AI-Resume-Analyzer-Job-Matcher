"""Privacy-safe in-memory JSON, CSV, and ReportLab PDF export generators.

Privacy & safety invariants:
- `raw_text` and `clean_text` are NEVER included in any export format.
- CSV cells neutralize Excel formula-injection prefixes (=, +, -, @, \\t, \\r).
- ReportLab dynamic text is XML-escaped via xml.sax.saxutils.escape.
- All exports are built in memory (io.BytesIO / str) with zero disk writes.
"""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any
from xml.sax.saxutils import escape

from reportlab.graphics.charts.barcharts import HorizontalBarChart
from reportlab.graphics.shapes import Drawing
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from resume_matcher.ats.checker import ATS_DISCLAIMER
from resume_matcher.genai.fallback import HUMAN_IN_THE_LOOP_DISCLAIMER, MatchExplanation
from resume_matcher.matching.skill_gap import SkillGapDetail
from resume_matcher.schemas import JobSpec, MatchResult, ParsedResume
from resume_matcher.security.pii import detect_pii_counts, redact_pii
from resume_matcher.security.validation import sanitize_filename

EXPORT_SCHEMA_VERSION = "1.0.0"

_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
_PRIMARY_BLUE = colors.HexColor("#2563EB")
_DARK_SLATE = colors.HexColor("#0F172A")
_MUTED_SLATE = colors.HexColor("#475569")
_LIGHT_BG = colors.HexColor("#F8FAFC")
_BORDER_COLOR = colors.HexColor("#CBD5E1")
_ALERT_BG = colors.HexColor("#EFF6FF")


def sanitize_csv_cell(value: Any) -> str:
    """Convert value to CSV-safe string neutralizing spreadsheet formula injection."""
    if value is None:
        return ""
    text = str(value)
    if text and text[0] in _CSV_FORMULA_PREFIXES:
        return "'" + text
    return text


def _safe_xml(value: Any, *, max_chars: int | None = None) -> str:
    text = str(value) if value is not None else ""
    if max_chars is not None and len(text) > max_chars:
        text = text[: max_chars - 3].rstrip() + "..."
    return escape(text).replace("\n", "<br/>")


def _safe_pii_summary(parsed: ParsedResume) -> dict[str, int]:
    """Return aggregate PII redaction counts only (never raw PII values)."""
    source = parsed.clean_text or parsed.raw_text
    if not source:
        return {}
    return detect_pii_counts(source)


def _skill_rows_from_result(
    match_result: MatchResult,
    skill_detail: SkillGapDetail | None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    gap = match_result.skill_gap
    categories = skill_detail.skill_categories if skill_detail is not None else {}
    sections_map = skill_detail.resume_evidence_sections if skill_detail is not None else {}

    for match in gap.exact_matches:
        rows.append(
            {
                "tier": match.tier,
                "skill": match.jd_skill,
                "status": "matched",
                "match_type": "exact",
                "similarity": round(match.similarity, 4),
                "category": categories.get(match.jd_skill, ""),
                "evidence_sections": ", ".join(sections_map.get(match.jd_skill, ())),
            }
        )
    for match in gap.semantic_matches:
        rows.append(
            {
                "tier": match.tier,
                "skill": match.jd_skill,
                "status": "matched",
                "match_type": "semantic",
                "similarity": round(match.similarity, 4),
                "category": categories.get(match.jd_skill, ""),
                "evidence_sections": ", ".join(sections_map.get(match.jd_skill, ())),
            }
        )
    for tier, missing_list in (
        ("required", gap.missing_required),
        ("preferred", gap.missing_preferred),
        ("general", gap.missing_general),
    ):
        for skill in missing_list:
            rows.append(
                {
                    "tier": tier,
                    "skill": skill,
                    "status": "missing",
                    "match_type": "none",
                    "similarity": 0.0,
                    "category": categories.get(skill, ""),
                    "evidence_sections": "",
                }
            )
    return rows


def build_json_export(
    match_result: MatchResult,
    parsed_resume: ParsedResume,
    job_spec: JobSpec,
    explanation: MatchExplanation | None = None,
    *,
    include_redacted_text: bool = False,
    is_synthetic_demo: bool = False,
) -> bytes:
    """Serialize privacy-safe structured analysis output to UTF-8 JSON bytes."""
    safe_name = sanitize_filename(parsed_resume.source_filename or "resume")
    redacted_evidence = [
        {
            "section": str(pair.get("section", "")),
            "similarity": float(pair.get("similarity", 0.0)),
            "method": str(pair.get("method", "")),
            "resume_snippet": redact_pii(str(pair.get("resume_snippet", ""))).redacted_text,
            "jd_snippet": redact_pii(str(pair.get("jd_snippet", ""))).redacted_text,
        }
        for pair in match_result.top_evidence_pairs
    ]

    extracted_profile: dict[str, Any] = {
        "extracted_skills": list(parsed_resume.extracted_skills),
        "estimated_years_experience": parsed_resume.estimated_years_experience,
        "education_levels": list(parsed_resume.education_levels),
        "word_count": parsed_resume.word_count,
        "page_count": parsed_resume.page_count,
        "sections_detected": sorted(k for k, v in parsed_resume.sections.items() if v.strip()),
    }
    if include_redacted_text:
        extracted_profile["redacted_text"] = parsed_resume.redacted_text or redact_pii(
            parsed_resume.clean_text
        ).redacted_text

    ats_payload = match_result.ats_report.model_dump() if match_result.ats_report else None
    explanation_payload = explanation.model_dump() if explanation is not None else None

    payload: dict[str, Any] = {
        "export_schema_version": EXPORT_SCHEMA_VERSION,
        "generated_utc": datetime.now(UTC).isoformat(),
        "is_synthetic_demo": is_synthetic_demo,
        "decision_support_disclaimer": HUMAN_IN_THE_LOOP_DISCLAIMER,
        "privacy_notice": (
            "Raw resume text and unredacted PII are excluded from this export."
        ),
        "resume": {
            "source_filename": safe_name,
            "file_type": parsed_resume.file_type,
            "pii_redacted": True,
            "pii_redaction_counts": _safe_pii_summary(parsed_resume),
            "parse_warnings": list(parsed_resume.parse_warnings),
            **extracted_profile,
        },
        "job_description": {
            "title": redact_pii(job_spec.title).redacted_text,
            "company": redact_pii(job_spec.company).redacted_text,
            "required_skills": list(job_spec.required_skills),
            "preferred_skills": list(job_spec.preferred_skills),
            "all_skills": list(job_spec.all_skills),
            "min_years_experience": job_spec.min_years_experience,
            "education_requirements": list(job_spec.education_requirements),
        },
        "match_result": {
            "overall_score": match_result.overall_score,
            "semantic_score": match_result.semantic_score,
            "skill_score": match_result.skill_score,
            "lexical_score": match_result.lexical_score,
            "experience_score": match_result.experience_score,
            "weights_used": dict(match_result.weights_used),
            "predicted_role_categories": list(match_result.predicted_role_categories),
            "skill_gap": match_result.skill_gap.model_dump(),
            "ats_report": ats_payload,
            "top_evidence_pairs": redacted_evidence,
            "notes": [redact_pii(n).redacted_text for n in match_result.notes],
        },
        "explanation": explanation_payload,
    }
    return json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")


def build_csv_export(
    match_result: MatchResult,
    parsed_resume: ParsedResume,
    job_spec: JobSpec,
    *,
    skill_detail: SkillGapDetail | None = None,
) -> bytes:
    """Export summary metrics and skill-gap rows as formula-safe UTF-8-SIG CSV."""
    safe_name = sanitize_filename(parsed_resume.source_filename or "resume")
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "record_type",
            "resume_filename",
            "job_title",
            "metric_or_skill",
            "value_or_status",
            "tier",
            "match_type",
            "similarity",
            "category",
            "evidence_sections",
        ]
    )

    ats_val = match_result.ats_report.overall_score if match_result.ats_report else ""
    summary_items = [
        ("overall_score", match_result.overall_score),
        ("semantic_score", match_result.semantic_score),
        ("skill_score", match_result.skill_score),
        ("lexical_score", match_result.lexical_score),
        ("experience_score", match_result.experience_score),
        ("ats_readiness_score", ats_val),
        ("estimated_years_experience", parsed_resume.estimated_years_experience),
        ("jd_min_years_experience", job_spec.min_years_experience),
        ("disclaimer", HUMAN_IN_THE_LOOP_DISCLAIMER),
    ]
    for metric_name, metric_val in summary_items:
        writer.writerow(
            [
                sanitize_csv_cell(c)
                for c in (
                    "summary",
                    safe_name,
                    redact_pii(job_spec.title).redacted_text,
                    metric_name,
                    metric_val,
                    "",
                    "",
                    "",
                    "",
                    "",
                )
            ]
        )

    for row in _skill_rows_from_result(match_result, skill_detail):
        writer.writerow(
            [
                sanitize_csv_cell(c)
                for c in (
                    "skill_gap",
                    safe_name,
                    redact_pii(job_spec.title).redacted_text,
                    row["skill"],
                    row["status"],
                    row["tier"],
                    row["match_type"],
                    row["similarity"],
                    row["category"],
                    row["evidence_sections"],
                )
            ]
        )

    return buf.getvalue().encode("utf-8-sig")


def build_batch_csv_export(
    ranked_results: Sequence[tuple[int, MatchResult]],
    resumes: Sequence[ParsedResume],
    job_spec: JobSpec,
) -> bytes:
    """Export batch resume ranking summary as formula-safe UTF-8-SIG CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "rank",
            "resume_filename",
            "job_title",
            "overall_score",
            "semantic_score",
            "skill_score",
            "lexical_score",
            "experience_score",
            "ats_readiness_score",
            "missing_required_count",
            "missing_preferred_count",
            "estimated_years_experience",
            "auxiliary_top_role",
            "note",
        ]
    )

    safe_title = redact_pii(job_spec.title).redacted_text
    for rank, (orig_idx, res) in enumerate(ranked_results, start=1):
        parsed = resumes[orig_idx]
        safe_name = sanitize_filename(parsed.source_filename or f"resume_{orig_idx + 1}")
        ats_score = res.ats_report.overall_score if res.ats_report else ""
        top_role = res.predicted_role_categories[0][0] if res.predicted_role_categories else ""
        writer.writerow(
            [
                sanitize_csv_cell(c)
                for c in (
                    rank,
                    safe_name,
                    safe_title,
                    res.overall_score,
                    res.semantic_score,
                    res.skill_score,
                    res.lexical_score,
                    res.experience_score,
                    ats_score,
                    len(res.skill_gap.missing_required),
                    len(res.skill_gap.missing_preferred),
                    parsed.estimated_years_experience,
                    top_role,
                    "Decision-support ranking only (not automated hiring).",
                )
            ]
        )

    return buf.getvalue().encode("utf-8-sig")


def _make_component_bar_drawing(match_result: MatchResult) -> Drawing:
    drawing = Drawing(460, 130)
    chart = HorizontalBarChart()
    chart.x = 105
    chart.y = 18
    chart.width = 330
    chart.height = 95
    chart.data = [
        [
            match_result.experience_score,
            match_result.lexical_score,
            match_result.skill_score,
            match_result.semantic_score,
        ]
    ]
    chart.categoryAxis.categoryNames = [
        f"Experience ({match_result.weights_used.get('experience', 0.0) * 100:.0f}%)",
        f"Lexical ({match_result.weights_used.get('lexical', 0.0) * 100:.0f}%)",
        f"Skill ({match_result.weights_used.get('skill', 0.0) * 100:.0f}%)",
        f"Semantic ({match_result.weights_used.get('semantic', 0.0) * 100:.0f}%)",
    ]
    chart.categoryAxis.labels.fontSize = 8
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = 100
    chart.valueAxis.valueStep = 25
    chart.valueAxis.labels.fontSize = 8
    chart.bars[0].fillColor = _PRIMARY_BLUE
    chart.bars[0].strokeColor = colors.white
    drawing.add(chart)
    return drawing


def _add_page_footer(canvas: Any, doc: Any) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(_MUTED_SLATE)
    canvas.drawString(
        1.8 * cm,
        1.0 * cm,
        "AI Resume Analyzer & Job Matcher — Local-first, PII-redacted decision-support report",
    )
    canvas.drawRightString(A4[0] - 1.8 * cm, 1.0 * cm, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf_report(
    match_result: MatchResult,
    parsed_resume: ParsedResume,
    job_spec: JobSpec,
    explanation: MatchExplanation | None = None,
    *,
    skill_detail: SkillGapDetail | None = None,
    is_synthetic_demo: bool = False,
) -> bytes:
    """Build a privacy-safe ReportLab PDF report entirely in memory (no kaleido)."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.8 * cm,
        title="AI Resume Analysis Report",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontSize=16,
        textColor=_DARK_SLATE,
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontSize=8.5,
        textColor=_MUTED_SLATE,
        spaceAfter=8,
    )
    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=11,
        textColor=_PRIMARY_BLUE,
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "BodySmall",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11.5,
        textColor=_DARK_SLATE,
    )
    small_style = ParagraphStyle(
        "TinyBody",
        parent=styles["Normal"],
        fontSize=7.5,
        leading=10,
        textColor=_DARK_SLATE,
    )

    safe_name = sanitize_filename(parsed_resume.source_filename or "resume")
    safe_title = redact_pii(job_spec.title or "Untitled Job Description").redacted_text
    safe_company = redact_pii(job_spec.company or "Not specified").redacted_text
    ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    demo_tag = " | SYNTHETIC DEMO DATA" if is_synthetic_demo else ""

    story: list[Any] = [
        Paragraph("AI Resume Analyzer &amp; Job Matcher — Analysis Report", title_style),
        Paragraph(
            f"Resume: {_safe_xml(safe_name)} | Role: {_safe_xml(safe_title)} "
            f"({_safe_xml(safe_company)}) | Generated: {ts}{demo_tag}",
            subtitle_style,
        ),
        HRFlowable(width="100%", thickness=1, color=_PRIMARY_BLUE, spaceAfter=8),
    ]

    disclaimer_tbl = Table([[Paragraph(_safe_xml(HUMAN_IN_THE_LOOP_DISCLAIMER), small_style)]], colWidths=[17.4 * cm])
    disclaimer_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), _ALERT_BG),
                ("BOX", (0, 0), (-1, -1), 0.6, _PRIMARY_BLUE),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(disclaimer_tbl)
    story.append(Spacer(1, 8))

    # Executive score cards
    ats_display = (
        f"{match_result.ats_report.overall_score:.1f}/100"
        if match_result.ats_report is not None
        else "N/A"
    )
    kpi_data = [
        ["Overall Match", "Semantic", "Skills", "Lexical", "Experience", "ATS Heuristic"],
        [
            f"{match_result.overall_score:.1f}/100",
            f"{match_result.semantic_score:.1f}",
            f"{match_result.skill_score:.1f}",
            f"{match_result.lexical_score:.1f}",
            f"{match_result.experience_score:.1f}",
            ats_display,
        ],
    ]
    kpi_tbl = Table(kpi_data, colWidths=[3.0 * cm, 2.7 * cm, 2.7 * cm, 2.7 * cm, 3.0 * cm, 3.3 * cm])
    kpi_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), _DARK_SLATE),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("BACKGROUND", (0, 1), (-1, 1), _LIGHT_BG),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8),
                ("FONTSIZE", (0, 1), (-1, 1), 10),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.5, _BORDER_COLOR),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(kpi_tbl)
    story.append(Spacer(1, 6))

    story.append(Paragraph("Component Score Breakdown", heading_style))
    story.append(_make_component_bar_drawing(match_result))

    # Extracted profile & optional auxiliary role prediction
    exp_str = (
        f"{parsed_resume.estimated_years_experience:.1f} yrs"
        if parsed_resume.estimated_years_experience is not None
        else "Not reliably detected"
    )
    jd_exp_str = (
        f"{job_spec.min_years_experience:.1f}+ yrs"
        if job_spec.min_years_experience is not None
        else "Not specified"
    )
    edu_str = ", ".join(parsed_resume.education_levels) or "Not detected"
    story.append(
        Paragraph(
            f"<b>Experience:</b> {_safe_xml(exp_str)} vs JD requirement {_safe_xml(jd_exp_str)} | "
            f"<b>Education:</b> {_safe_xml(edu_str)}",
            body_style,
        )
    )
    if match_result.predicted_role_categories:
        roles_fmt = ", ".join(f"{cat} ({prob * 100:.0f}%)" for cat, prob in match_result.predicted_role_categories)
        story.append(
            Paragraph(
                f"<b>Auxiliary ML Role Context:</b> {_safe_xml(roles_fmt)} "
                "(does not affect match score).",
                small_style,
            )
        )

    # Skill gap section
    story.append(Paragraph("Skill Gap Analysis", heading_style))
    skill_rows = _skill_rows_from_result(match_result, skill_detail)
    if skill_rows:
        sg_data = [["Tier", "Skill", "Status", "Match Type", "Sim.", "Evidence Sections"]]
        for row in skill_rows[:40]:
            sg_data.append(
                [
                    Paragraph(_safe_xml(row["tier"]), small_style),
                    Paragraph(_safe_xml(row["skill"]), small_style),
                    Paragraph(_safe_xml(row["status"]), small_style),
                    Paragraph(_safe_xml(row["match_type"]), small_style),
                    Paragraph(f"{float(row['similarity']):.2f}", small_style),
                    Paragraph(_safe_xml(row["evidence_sections"]), small_style),
                ]
            )
        sg_tbl = Table(sg_data, colWidths=[2.0 * cm, 4.6 * cm, 2.0 * cm, 2.2 * cm, 1.4 * cm, 5.2 * cm])
        sg_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), _LIGHT_BG),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("GRID", (0, 0), (-1, -1), 0.4, _BORDER_COLOR),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ]
            )
        )
        story.append(sg_tbl)
    else:
        story.append(Paragraph("No taxonomy skills detected in the job description.", body_style))

    # Explanation section
    if explanation is not None:
        source_label = (
            f"Gemini AI ({explanation.model_used or 'configured model'}, PII-redacted input)"
            if explanation.source == "gemini"
            else "Local Deterministic Fallback (no external API used)"
        )
        story.append(Paragraph(f"Explanation Summary — {_safe_xml(source_label)}", heading_style))
        story.append(Paragraph(_safe_xml(explanation.narrative_summary, max_chars=1500), body_style))
        for heading, items in (
            ("Strengths", explanation.strengths),
            ("Skill-Gap Priorities", explanation.skill_gap_priorities),
            ("ATS Tips", explanation.ats_improvement_tips),
        ):
            if items:
                bullets = "<br/>".join(f"• {_safe_xml(it, max_chars=300)}" for it in items[:6])
                story.append(Paragraph(f"<b>{heading}:</b><br/>{bullets}", small_style))
                story.append(Spacer(1, 3))

    # ATS checklist
    if match_result.ats_report is not None:
        story.append(Paragraph("ATS-Readiness Heuristic Checklist", heading_style))
        story.append(Paragraph(_safe_xml(ATS_DISCLAIMER), small_style))
        story.append(Spacer(1, 3))
        ats_data = [["Category", "Check", "Pass", "Score", "Recommendation"]]
        for chk in match_result.ats_report.checks:
            ats_data.append(
                [
                    Paragraph(_safe_xml(chk.category), small_style),
                    Paragraph(_safe_xml(chk.name), small_style),
                    Paragraph("Yes" if chk.passed else "No", small_style),
                    Paragraph(f"{chk.score * 100:.0f}%", small_style),
                    Paragraph(_safe_xml(chk.recommendation or "—", max_chars=180), small_style),
                ]
            )
        ats_tbl = Table(ats_data, colWidths=[2.3 * cm, 4.4 * cm, 1.2 * cm, 1.4 * cm, 8.1 * cm])
        ats_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), _LIGHT_BG),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("GRID", (0, 0), (-1, -1), 0.4, _BORDER_COLOR),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ]
            )
        )
        story.append(ats_tbl)

    # Top evidence pairs (PII-redacted)
    if match_result.top_evidence_pairs:
        story.append(Paragraph("Top Matching Evidence (PII-Redacted)", heading_style))
        ev_data = [["Section", "Sim.", "Resume Snippet", "JD Snippet"]]
        for pair in match_result.top_evidence_pairs[:5]:
            r_snip = redact_pii(str(pair.get("resume_snippet", ""))).redacted_text
            j_snip = redact_pii(str(pair.get("jd_snippet", ""))).redacted_text
            ev_data.append(
                [
                    Paragraph(_safe_xml(pair.get("section", "")), small_style),
                    Paragraph(f"{float(pair.get('similarity', 0.0)):.2f}", small_style),
                    Paragraph(_safe_xml(r_snip, max_chars=200), small_style),
                    Paragraph(_safe_xml(j_snip, max_chars=200), small_style),
                ]
            )
        ev_tbl = Table(ev_data, colWidths=[2.0 * cm, 1.3 * cm, 7.05 * cm, 7.05 * cm])
        ev_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), _LIGHT_BG),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("GRID", (0, 0), (-1, -1), 0.4, _BORDER_COLOR),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ]
            )
        )
        story.append(ev_tbl)

    doc.build(story, onFirstPage=_add_page_footer, onLaterPages=_add_page_footer)
    return buf.getvalue()
