"""Generate the final professional PDF report for AI Resume Analyzer & Job Matcher.

Reads ONLY verified repository documentation, safe aggregate metrics JSONs,
pinned dependency files, and genuine local PNG screenshots/charts.
Never accesses data/raw/ or data/processed/*.csv or .joblib binaries.
Outputs: reports/AI_Resume_Analyzer_Final_Report.pdf
"""

from __future__ import annotations

import io
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PIL import Image as PILImage
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable,
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_PDF = PROJECT_ROOT / "reports" / "AI_Resume_Analyzer_Final_Report.pdf"

GITHUB_URL = "https://github.com/AdityaKalal5053/AI-Resume-Analyzer-Job-Matcher"

# Color palette matching the Streamlit UI aesthetic.
NAVY = colors.HexColor("#0F172A")
SLATE = colors.HexColor("#334155")
MUTED = colors.HexColor("#64748B")
BLUE = colors.HexColor("#2563EB")
BLUE_DARK = colors.HexColor("#1D4ED8")
BLUE_BG = colors.HexColor("#EFF6FF")
AMBER_BG = colors.HexColor("#FFFBEB")
AMBER_BORDER = colors.HexColor("#D97706")
GREEN_TEXT = colors.HexColor("#047857")
RED_TEXT = colors.HexColor("#B91C1C")
LIGHT_BG = colors.HexColor("#F8FAFC")
BORDER = colors.HexColor("#CBD5E1")
WHITE = colors.white

PAGE_W, PAGE_H = A4
LEFT_M = 1.65 * cm
RIGHT_M = 1.65 * cm
TOP_M = 1.75 * cm
BOTTOM_M = 1.65 * cm
CONTENT_W = PAGE_W - LEFT_M - RIGHT_M


def _load_json(rel_path: str) -> dict[str, Any]:
    return json.loads((PROJECT_ROOT / rel_path).read_text(encoding="utf-8"))


def _png_flowable(
    rel_path: str,
    *,
    max_w: float,
    max_h: float,
    border: bool = True,
) -> Any:
    """Load PNG, composite RGBA onto white canvas in memory, and scale proportionally."""
    full_path = PROJECT_ROOT / rel_path
    if not full_path.exists():
        raise FileNotFoundError(f"Required image not found: {full_path}")
    with PILImage.open(full_path) as im:
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = PILImage.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[3])
            rgb = bg
        else:
            rgb = im.convert("RGB")
        iw, ih = rgb.size
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
        buf.seek(0)

    scale = min(max_w / iw, max_h / ih)
    img = Image(buf, width=iw * scale, height=ih * scale)
    img.hAlign = "CENTER"
    if not border:
        return img
    frame = Table([[img]], colWidths=[iw * scale + 6])
    frame.setStyle(
        TableStyle(
            [
                ("BOX", (0, 0), (-1, -1), 0.7, BORDER),
                ("BACKGROUND", (0, 0), (-1, -1), WHITE),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    frame.hAlign = "CENTER"
    return frame


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "cover_title": ParagraphStyle(
            "CoverTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=24,
            leading=30,
            textColor=NAVY,
            alignment=TA_CENTER,
            spaceAfter=10,
        ),
        "cover_sub": ParagraphStyle(
            "CoverSub",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=11.5,
            leading=16,
            textColor=SLATE,
            alignment=TA_CENTER,
            spaceAfter=14,
        ),
        "cover_url": ParagraphStyle(
            "CoverURL",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9,
            leading=13,
            textColor=BLUE_DARK,
            alignment=TA_CENTER,
        ),
        "h1": ParagraphStyle(
            "SecH1",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=13.5,
            leading=17,
            textColor=NAVY,
            spaceBefore=6,
            spaceAfter=5,
            keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "SecH2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=10,
            leading=13,
            textColor=BLUE_DARK,
            spaceBefore=8,
            spaceAfter=3,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "Body",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.7,
            leading=12.4,
            textColor=SLATE,
            alignment=TA_JUSTIFY,
            spaceAfter=5,
        ),
        "body_left": ParagraphStyle(
            "BodyLeft",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.6,
            leading=12.0,
            textColor=SLATE,
            alignment=TA_LEFT,
            spaceAfter=4,
        ),
        "bullet": ParagraphStyle(
            "Bullet",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=11.8,
            textColor=SLATE,
            leftIndent=12,
            firstLineIndent=-7,
            spaceAfter=2.5,
        ),
        "caption": ParagraphStyle(
            "Caption",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=7.6,
            leading=10.2,
            textColor=MUTED,
            alignment=TA_CENTER,
            spaceBefore=3,
            spaceAfter=6,
        ),
        "small": ParagraphStyle(
            "Small",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=7.7,
            leading=10.4,
            textColor=SLATE,
        ),
        "tiny": ParagraphStyle(
            "Tiny",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=7.2,
            leading=9.5,
            textColor=SLATE,
        ),
        "th": ParagraphStyle(
            "TH",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=7.4,
            leading=9.5,
            textColor=WHITE,
            alignment=TA_LEFT,
        ),
        "th_r": ParagraphStyle(
            "THR",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=7.4,
            leading=9.5,
            textColor=WHITE,
            alignment=TA_RIGHT,
        ),
        "code": ParagraphStyle(
            "Code",
            parent=base["Normal"],
            fontName="Courier",
            fontSize=6.5,
            leading=9.4,
            textColor=NAVY,
            backColor=LIGHT_BG,
        ),
        "callout": ParagraphStyle(
            "Callout",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.0,
            leading=11.2,
            textColor=NAVY,
        ),
    }


def _section_header(num_title: str, st: dict[str, ParagraphStyle]) -> list[Any]:
    return [
        Paragraph(num_title, st["h1"]),
        HRFlowable(width="100%", thickness=1.2, color=BLUE, spaceAfter=6),
    ]


def _bullet(text: str, st: dict[str, ParagraphStyle]) -> Paragraph:
    return Paragraph(f"- {text}", st["bullet"])


def _callout(text: str, st: dict[str, ParagraphStyle], *, kind: str = "info") -> Table:
    bg = BLUE_BG if kind == "info" else AMBER_BG
    border = BLUE if kind == "info" else AMBER_BORDER
    tbl = Table([[Paragraph(text, st["callout"])]], colWidths=[CONTENT_W])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), bg),
                ("BOX", (0, 0), (-1, -1), 0.7, border),
                ("LINEBEFORE", (0, 0), (0, -1), 2.5, border),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 5.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5.5),
            ]
        )
    )
    return tbl


def _code_box(lines: list[str], st: dict[str, ParagraphStyle]) -> Table:
    text = "<br/>".join(
        ln.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace(" ", "&nbsp;")
        for ln in lines
    )
    tbl = Table([[Paragraph(text, st["code"])]], colWidths=[CONTENT_W])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
                ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return tbl


def _styled_table(
    headers: list[str],
    rows: list[list[Any]],
    col_widths: list[float],
    st: dict[str, ParagraphStyle],
    *,
    right_cols: set[int] | None = None,
    font_size: float = 7.4,
    pad_v: float = 3.2,
    highlight_rows: set[int] | None = None,
) -> Table:
    rcols = right_cols or set()
    hrows = highlight_rows or set()
    cell_l = ParagraphStyle("CL", parent=st["small"], fontSize=font_size, leading=font_size + 2.4, alignment=TA_LEFT)
    cell_r = ParagraphStyle("CR", parent=st["small"], fontSize=font_size, leading=font_size + 2.4, alignment=TA_RIGHT)

    data: list[list[Any]] = [
        [Paragraph(h, st["th_r"] if i in rcols else st["th"]) for i, h in enumerate(headers)]
    ]
    for row in rows:
        data.append(
            [
                val if hasattr(val, "wrap") else Paragraph(str(val), cell_r if i in rcols else cell_l)
                for i, val in enumerate(row)
            ]
        )

    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    cmds: list[Any] = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
        ("TOPPADDING", (0, 0), (-1, -1), pad_v),
        ("BOTTOMPADDING", (0, 0), (-1, -1), pad_v),
    ]
    for idx in range(1, len(data)):
        if idx in hrows:
            cmds.append(("BACKGROUND", (0, idx), (-1, idx), BLUE_BG))
        elif idx % 2 == 0:
            cmds.append(("BACKGROUND", (0, idx), (-1, idx), LIGHT_BG))
    tbl.setStyle(TableStyle(cmds))
    return tbl


def _architecture_diagram() -> Drawing:
    """Native ReportLab vector diagram of the local-first data flow."""
    w = CONTENT_W
    h = 205
    d = Drawing(w, h)

    def box(x: float, y: float, bw: float, bh: float, title: str, sub: str, fill: Any, stroke: Any, tc: Any = WHITE) -> None:
        d.add(Rect(x, y, bw, bh, rx=4, ry=4, fillColor=fill, strokeColor=stroke, strokeWidth=1.0))
        d.add(String(x + bw / 2, y + bh * 0.56, title, fontName="Helvetica-Bold", fontSize=7.4, fillColor=tc, textAnchor="middle"))
        d.add(String(x + bw / 2, y + bh * 0.25, sub, fontName="Helvetica", fontSize=6.2, fillColor=tc, textAnchor="middle"))

    def arrow(x1: float, y1: float, x2: float, y2: float) -> None:
        d.add(Line(x1, y1, x2, y2, strokeColor=SLATE, strokeWidth=1.0))
        if abs(x2 - x1) >= abs(y2 - y1):
            sgn = 1 if x2 > x1 else -1
            pts = [x2, y2, x2 - sgn * 5, y2 + 2.8, x2 - sgn * 5, y2 - 2.8]
        else:
            sgn = 1 if y2 > y1 else -1
            pts = [x2, y2, x2 - 2.8, y2 - sgn * 5, x2 + 2.8, y2 - sgn * 5]
        d.add(Polygon(pts, fillColor=SLATE, strokeColor=SLATE))

    bw = 104
    bh = 38
    xs = [6, 132, 258, 384]

    # Top row: Resume input -> Parsing/PII -> NLP Profile -> Hybrid Matching/ATS
    box(xs[0], 150, bw, bh, "Resume Upload", "PDF / DOCX / TXT (<=5 MB)", NAVY, NAVY)
    box(xs[1], 150, bw, bh, "Security & Parsing", "Validation + PII Redaction", BLUE, BLUE_DARK)
    box(xs[2], 150, bw, bh, "NLP Enrichment", "242 Skills, Exp, Education", BLUE, BLUE_DARK)
    box(xs[3], 150, bw, bh, "Matching & ATS", "Hybrid 40/30/15/15 + Rubric", NAVY, NAVY)
    arrow(xs[0] + bw, 169, xs[1], 169)
    arrow(xs[1] + bw, 169, xs[2], 169)
    arrow(xs[2] + bw, 169, xs[3], 169)

    # Middle row: JD input -> JD Parser; optional local MiniLM; optional E1 classifier
    box(xs[0], 84, bw, bh, "Job Description", "Pasted Text / Demo JD", SLATE, NAVY)
    box(xs[1], 84, bw, bh, "JD Parser", "Required / Preferred / Exp", BLUE_BG, BLUE, NAVY)
    box(xs[2], 84, bw, bh, "Optional MiniLM", "CPU 384-d + Chunking", LIGHT_BG, SLATE, NAVY)
    box(xs[3], 84, bw, bh, "Optional E1 Role", "Auxiliary Context Only", LIGHT_BG, SLATE, NAVY)
    arrow(xs[0] + bw, 103, xs[1], 103)
    arrow(xs[1] + bw, 118, xs[3] + 8, 150)
    arrow(xs[2] + bw / 2, 122, xs[3] + 28, 150)
    arrow(xs[3] + bw / 2, 122, xs[3] + bw / 2, 150)

    # Bottom row: Explanation Layer -> Streamlit UI -> Exports
    box(xs[0], 18, 146, bh, "Explanation Layer", "Local Fallback | Opt-in Gemini", BLUE_BG, BLUE, NAVY)
    box(xs[0] + 168, 18, 148, bh, "Streamlit Multi-Page UI", "Analyze | Batch | Methodology", NAVY, NAVY)
    box(xs[0] + 338, 18, 144, bh, "Privacy-Safe Exports", "JSON | CSV | ReportLab PDF", SLATE, NAVY)

    # Flow from Matching & ATS down to Explanation Layer (routed cleanly outside right edge)
    rx = xs[3] + bw + 9
    d.add(Line(xs[3] + bw, 160, rx, 160, strokeColor=SLATE, strokeWidth=0.9))
    d.add(Line(rx, 160, rx, 70, strokeColor=SLATE, strokeWidth=0.9))
    d.add(Line(rx, 70, xs[0] + 73, 70, strokeColor=SLATE, strokeWidth=0.9))
    arrow(xs[0] + 73, 70, xs[0] + 73, 56)

    arrow(xs[0] + 146, 37, xs[0] + 168, 37)
    arrow(xs[0] + 316, 37, xs[0] + 338, 37)

    d.add(
        String(
            w / 2,
            4,
            "All parsing, NLP, embeddings, matching, and exports run locally in memory (no cloud resume storage).",
            fontName="Helvetica-Oblique",
            fontSize=6.8,
            fillColor=MUTED,
            textAnchor="middle",
        )
    )
    return d


def _draw_chrome(canvas: Any, doc: Any) -> None:
    """Running header and footer skipped on cover page (page 1)."""
    canvas.saveState()
    if doc.page > 1:
        # Subtle top header
        canvas.setFont("Helvetica-Bold", 7.2)
        canvas.setFillColor(NAVY)
        canvas.drawString(LEFT_M, PAGE_H - 1.05 * cm, "AI Resume Analyzer & Job Matcher")
        canvas.setFont("Helvetica", 7.0)
        canvas.setFillColor(MUTED)
        canvas.drawRightString(PAGE_W - RIGHT_M, PAGE_H - 1.05 * cm, "Technical Project Report")
        canvas.setStrokeColor(BORDER)
        canvas.setLineWidth(0.5)
        canvas.line(LEFT_M, PAGE_H - 1.22 * cm, PAGE_W - RIGHT_M, PAGE_H - 1.22 * cm)

        # Footer
        canvas.line(LEFT_M, 1.15 * cm, PAGE_W - RIGHT_M, 1.15 * cm)
        canvas.setFont("Helvetica", 7.0)
        canvas.setFillColor(MUTED)
        canvas.drawString(
            LEFT_M,
            0.78 * cm,
            "Local-first, explainable, human-in-the-loop decision support  |  Not publicly deployed",
        )
        canvas.setFont("Helvetica-Bold", 7.2)
        canvas.setFillColor(SLATE)
        canvas.drawRightString(PAGE_W - RIGHT_M, 0.78 * cm, f"Page {doc.page} of 16")
    canvas.restoreState()


def build_report(out_path: Path = OUT_PDF) -> Path:
    st = _styles()
    prep = _load_json("data/processed/prep_summary.json")
    tax_meta = _load_json("data/taxonomy/taxonomy_metadata.json")
    final_metrics = _load_json("models/phase3c_final_test_metrics.json")

    e1_m = final_metrics["E1_soft_50_50_test_metrics"]
    b0_m = final_metrics["B0_rf_baseline_test_metrics"]
    delta = final_metrics["delta_E1_minus_B0"]
    leakage = final_metrics["leakage_audit"]
    pii = prep["pii_redaction"]
    cleaning = prep["cleaning"]
    splits = prep["splits"]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=LEFT_M,
        rightMargin=RIGHT_M,
        topMargin=TOP_M,
        bottomMargin=BOTTOM_M,
        title="AI Resume Analyzer & Job Matcher - Final Project Report",
    )

    story: list[Any] = []

    # =========================================================================
    # PAGE 1: COVER PAGE (No personal name or program-status details)
    # =========================================================================
    story.append(Spacer(1, 1.4 * cm))
    story.append(HRFlowable(width="32%", thickness=2.6, color=BLUE, hAlign="CENTER", spaceAfter=18))
    story.append(Paragraph("AI Resume Analyzer &amp; Job Matcher", st["cover_title"]))
    story.append(
        Paragraph(
            "Local-First, Explainable, Human-in-the-Loop System for Resume Parsing,<br/>"
            "Skill-Gap Analysis, Semantic Matching, and Auxiliary Role Classification",
            st["cover_sub"],
        )
    )
    story.append(Spacer(1, 0.6 * cm))
    story.append(
        _png_flowable(
            "reports/app_analyze_overview.png",
            max_w=CONTENT_W - 0.6 * cm,
            max_h=10.6 * cm,
            border=True,
        )
    )
    story.append(
        Paragraph(
            "Genuine screenshot of the locally running Streamlit application (synthetic demo data: SYN-RES-01 vs SYN-JD-01).",
            st["caption"],
        )
    )
    story.append(Spacer(1, 0.85 * cm))

    kpi_tbl = Table(
        [
            ["242", "24", "0.6745", "116 / 117"],
            ["Canonical Skills\n(317 Aliases)", "Role Categories\n(E1 Soft Ensemble)", "E1 Locked Test\nMacro F1", "Offline Tests\n(1 Gated Skipped)"],
        ],
        colWidths=[CONTENT_W / 4] * 4,
    )
    kpi_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
                ("BOX", (0, 0), (-1, -1), 0.7, BORDER),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 15),
                ("TEXTCOLOR", (0, 0), (-1, 0), BLUE_DARK),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica"),
                ("FONTSIZE", (0, 1), (-1, 1), 7.8),
                ("TEXTCOLOR", (0, 1), (-1, 1), SLATE),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, 0), 9),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 3),
                ("TOPPADDING", (0, 1), (-1, 1), 2),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 8),
            ]
        )
    )
    story.append(kpi_tbl)
    story.append(Spacer(1, 1.3 * cm))
    story.append(
        Paragraph(
            f'Public Source Repository: <link href="{GITHUB_URL}" color="#1D4ED8">{GITHUB_URL}</link>',
            st["cover_url"],
        )
    )
    story.append(Spacer(1, 0.25 * cm))
    story.append(
        Paragraph(
            "Verified locally on CPU (not publicly deployed)  |  "
            f"Report generated: {datetime.now(UTC).strftime('%Y-%m-%d')}  |  Version 0.1.0",
            ParagraphStyle("CoverMeta", parent=st["caption"], fontName="Helvetica", fontSize=8),
        )
    )
    story.append(PageBreak())

    # =========================================================================
    # PAGE 2: TABLE OF CONTENTS, SEC 1 ABSTRACT, SEC 2 OBJECTIVES & SCOPE
    # =========================================================================
    p2_body = ParagraphStyle("P2Body", parent=st["body"], fontSize=8.2, leading=11.2, spaceAfter=3.5)
    p2_bullet = ParagraphStyle("P2Bullet", parent=st["bullet"], fontSize=8.0, leading=10.8, spaceAfter=1.8)
    p2_h2 = ParagraphStyle("P2H2", parent=st["h2"], fontSize=9.3, leading=11.8, spaceBefore=5, spaceAfter=2)
    story.extend(_section_header("Contents", st))
    toc_rows = [
        ["1. Abstract and Problem Statement", "2", "9. Skill-Gap Analysis and ATS-Readiness Rubric", "12"],
        ["2. Objectives and Project Scope", "2", "10. Streamlit Interface and Genuine Screenshots", "13"],
        ["3. System Architecture and Workflow", "3", "11. Optional Gemini Integration & Local Fallback", "14"],
        ["4. Technologies and Dependencies", "4", "12. Testing, Coverage, and Lint Results", "15"],
        ["5. Dataset Provenance, Privacy & Synthetic Data", "5", "13. Limitations and Responsible Use", "15"],
        ["6. Resume Parsing, PII Protection & NLP", "7", "14. Installation and Execution Instructions", "16"],
        ["7. ML Role Classification (E1 vs B0 Results)", "8", "15. GitHub Repository and Conclusion", "16"],
        ["8. MiniLM Embeddings & Hybrid Matching", "11", "", ""],
    ]
    toc_tbl = Table(toc_rows, colWidths=[CONTENT_W * 0.42, CONTENT_W * 0.08, CONTENT_W * 0.42, CONTENT_W * 0.08])
    toc_tbl.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.8),
                ("TEXTCOLOR", (0, 0), (0, -1), NAVY),
                ("TEXTCOLOR", (2, 0), (2, -1), NAVY),
                ("TEXTCOLOR", (1, 0), (1, -1), BLUE_DARK),
                ("TEXTCOLOR", (3, 0), (3, -1), BLUE_DARK),
                ("ALIGN", (1, 0), (1, -1), "RIGHT"),
                ("ALIGN", (3, 0), (3, -1), "RIGHT"),
                ("LINEBELOW", (0, 0), (-1, -1), 0.3, BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 2.4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.4),
            ]
        )
    )
    story.append(toc_tbl)
    story.append(Spacer(1, 0.2 * cm))

    story.extend(_section_header("1. Abstract and Problem Statement", st))
    story.append(
        Paragraph(
            "Evaluating resumes against job descriptions manually is time-consuming, inconsistent, and difficult to audit. "
            "Keyword-only filters frequently miss semantically equivalent phrasing (for example, related ML tooling or "
            "responsibilities) while breaking on punctuation-heavy technical skills such as C++, C#, .NET, Node.js, and CI/CD. "
            "Conversely, opaque cloud-based screening tools raise privacy risks when uploading personal documents and often "
            "behave like black boxes that fail to explain why a candidate aligns or falls short.",
            p2_body,
        )
    )
    story.append(
        Paragraph(
            "<b>AI Resume Analyzer &amp; Job Matcher</b> addresses these gaps with a local-first, explainable, "
            "human-in-the-loop decision-support application. The system parses PDF, DOCX, and TXT resumes entirely in memory, "
            "redacts detectable personally identifiable information (PII), extracts taxonomy-normalized skills, experience "
            "intervals, and education levels, computes a transparent hybrid match score combining local CPU MiniLM embeddings "
            "with exact/semantic skill overlap, lexical similarity, and experience relevance, checks a 5-category heuristic "
            "ATS-readiness rubric, optionally displays auxiliary ML role predictions (promoted <b>E1_soft_50_50</b> ensemble, "
            "locked test Macro F1 <b>0.6745</b>), and exports privacy-safe JSON, CSV, and ReportLab PDF summaries.",
            p2_body,
        )
    )
    story.append(Spacer(1, 0.1 * cm))

    story.extend(_section_header("2. Objectives and Project Scope", st))
    story.append(Paragraph("<b>Core Objectives</b>", p2_h2))
    for b in (
        "<b>Local-first privacy:</b> Process resumes, embeddings, matching, and exports strictly in memory with no cloud resume storage or disk caching of raw text.",
        "<b>Deterministic, explainable NLP:</b> Extract canonical skills using punctuation-aware boundaries, exact-match guards, section provenance, interval-merged work history, and ambiguity-guarded degrees.",
        "<b>Leakage-safe auxiliary ML:</b> Train and evaluate a 24-class job-role classifier using group-aware stratified splits, keeping test data locked until a single pre-registered final evaluation.",
        "<b>Transparent hybrid matching:</b> Combine semantic similarity (40%), skill overlap (30%), lexical similarity (15%), and experience relevance (15%) with full evidence snippets and configurable weights.",
        "<b>Human-in-the-loop safety:</b> Provide decision support only — never automatically accept, reject, or disqualify candidates.",
        "<b>Graceful optional integrations:</b> Support optional Gemini API explanations behind an off-by-default toggle and explicit privacy consent, with a fully deterministic local fallback.",
    ):
        story.append(Paragraph(f"- {b}", p2_bullet))

    story.append(Paragraph("<b>Explicit Scope Boundaries (Non-Goals in Current Version)</b>", p2_h2))
    for b in (
        "<b>No public deployment:</b> Verified locally via Streamlit at <i>http://localhost:8501</i>; no public web hosting or multi-user authentication is configured.",
        "<b>No automated hiring decisions:</b> Match scores, ATS heuristics, ML role predictions, and GenAI summaries are informational only.",
        "<b>No proprietary ATS emulation:</b> The ATS-readiness checklist reflects common parsing heuristics, not commercial vendor algorithms (e.g., Workday, Greenhouse, Taleo).",
        "<b>No OCR, job-board scraping, or cloud database:</b> Image-only scanned PDFs are detected and warned about, without OCR in the MVP.",
        "<b>No real-world audited relevance benchmark yet:</b> Matching and ATS weights are configurable initial heuristics pending a future audited 30-50 pair real-world benchmark.",
    ):
        story.append(Paragraph(f"- {b}", p2_bullet))

    story.append(Spacer(1, 0.2 * cm))
    story.append(
        _callout(
            "<b>Key Distinction:</b> This project maintains two strictly separate data assets: "
            "(1) the <b>private/local ML training corpus</b> (<i>opensporks/resumes</i>, gitignored for residual privacy risk) "
            "and (2) the <b>public synthetic demonstration package</b> (<i>data/public_synthetic/</i>, 100% authored fictional data "
            "with zero real PII). All UI screenshots in this report use synthetic demo inputs only.",
            st,
            kind="info",
        )
    )
    story.append(PageBreak())

    # =========================================================================
    # PAGE 3: SEC 3 SYSTEM ARCHITECTURE AND WORKFLOW
    # =========================================================================
    story.extend(_section_header("3. System Architecture and Workflow", st))
    story.append(
        Paragraph(
            "The application follows a modular, layered Python package layout under <i>src/resume_matcher/</i> driven by "
            "a thin Streamlit shell (<i>app.py</i>). Each subsystem communicates through validated Pydantic v2 schemas and "
            "dataclass bundles, isolating I/O, optional models, and external API calls behind explicit interfaces.",
            st["body"],
        )
    )
    story.append(_architecture_diagram())
    story.append(Paragraph("Figure 1: Local-first, in-memory processing pipeline from upload to privacy-safe export.", st["caption"]))

    story.append(Paragraph("<b>Package and Module Summary</b>", st["h2"]))
    mod_rows = [
        ["app.py", "Streamlit shell, sidebar navigation, optional engine toggles, consent gate, Clear Session Data button, automatic src/ import path."],
        ["config.py / schemas.py", "Directory constants, default weights (40/30/15/15 and 20/20/30/15/15), RuntimeSettings, and Pydantic v2 data contracts."],
        ["security/", "validation.py (extension, 5 MB limit, 15-page limit, DOCX ZIP-safety, filename hygiene) and pii.py (idempotent redaction, sanitize_for_external_llm)."],
        ["parsers/", "loaders.py (PyMuPDF, python-docx, TXT), cleaning.py, deterministic section segmentation (sections.py), and parse_resume_bytes pipeline."],
        ["nlp/", "taxonomy.py (242 skills, 317 aliases), skills.py (punctuation-safe longest-phrase + spacy.blank('en')), experience.py, education.py, profile.py."],
        ["ml/", "classifier.py (RoleClassifier joblib wrapper + disclaimer) and train.py (leakage-safe StratifiedGroupKFold CV, baselines, metrics)."],
        ["embeddings/", "chunking.py (tokenizer-aware word-aligned chunking + 120/24 fallback) and encoder.py (lazy CPU MiniLM, L2 norm, SHA-256 LRU cache)."],
        ["matching/ &amp; ats/", "skill_gap.py (tiered exact + semantic >= 0.72), scoring.py (hybrid score, TF-IDF lexical, evidence pairs), engine.py, and 5-category ats/checker.py."],
        ["genai/", "fallback.py (deterministic local MatchExplanation), prompts.py (XML delimiter isolation), advisor.py (optional google-genai + unsafe-verdict filter)."],
        ["reporting/ &amp; ui/", "exports.py (JSON, formula-safe UTF-8-SIG CSV, native ReportLab PDF), charts.py (5 Plotly figures), services.py, pages/{analyze,batch,about}.py."],
    ]
    story.append(_styled_table(["Module / Path", "Primary Responsibility"], mod_rows, [3.6 * cm, CONTENT_W - 3.6 * cm], st, font_size=7.3, pad_v=3.0))

    story.append(Paragraph("<b>Key Architectural Invariants</b>", st["h2"]))
    for b in (
        "<b>In-memory privacy:</b> Uploaded files, raw text, embeddings, and exported bytes stay in memory; raw resume text is never logged or written to disk.",
        "<b>Offline-safe model loading:</b> MiniLM uses <i>local_files_only=True</i> (falling back to lexical/skill-only mode if absent); E1 classifier loads lazily only when toggled on (default off) with no silent fallback to B0.",
        "<b>Immutable factual scores:</b> Generated text narratives (local or Gemini) are validated separately and never overwrite <i>MatchResult</i> numerical outputs.",
        "<b>Escaped Markdown tables:</b> UI pages avoid <i>st.dataframe()</i> to prevent a <i>pyarrow</i> / NumPy 1.26.4 wheel incompatibility while maintaining clean rendering.",
        "<b>Safe batch isolation:</b> Unsupported or corrupted files in batch mode are captured per file without crashing analysis of valid resumes.",
    ):
        story.append(_bullet(b, st))
    story.append(PageBreak())

    # =========================================================================
    # PAGE 4: SEC 4 TECHNOLOGIES AND DEPENDENCIES
    # =========================================================================
    story.extend(_section_header("4. Technologies and Dependencies", st))
    story.append(
        Paragraph(
            "All dependencies are pinned inside an isolated Conda environment (<b>Python 3.11.18</b>, "
            "<i>D:\\conda_envs\\resume-matcher</i>). PyTorch is pinned explicitly to the CPU-only wheel "
            "(<i>torch==2.5.1+cpu</i>) so the application runs predictably on standard Windows workstations without GPU "
            "drivers or CUDA downloads.",
            st["body"],
        )
    )

    dep_rows = [
        ["Core Data &amp; ML", "numpy 1.26.4, scipy 1.14.1, pandas 2.2.3, scikit-learn 1.5.2, joblib 1.4.2", "Numerical computing, tabular handling, TF-IDF, RF/SVC ensemble, model serialization."],
        ["Validation &amp; Config", "pydantic 2.10.6, python-dotenv 1.0.1", "Strict typed schemas, LLM JSON validation, local .env configuration loading."],
        ["Deep Learning (CPU)", "torch 2.5.1+cpu", "CPU-only tensor backend for Sentence Transformers inference (no CUDA required)."],
        ["NLP &amp; Fuzzy Match", "spacy 3.8.21, thinc 8.3.14, rapidfuzz 3.10.1", "Tokenization via spacy.blank('en') (no statistical model download); conservative fuzzy checks."],
        ["Embeddings Stack", "sentence-transformers 3.4.1, transformers 4.46.3, huggingface-hub 0.26.5, tokenizers 0.20.3", "Local CPU loading, WordPiece tokenizer-aware chunking, and 384-d embeddings."],
        ["Document Parsing", "PyMuPDF 1.24.14, python-docx 1.1.2", "In-memory PDF page/text extraction and DOCX paragraph/table loading."],
        ["UI &amp; Visualization", "streamlit 1.69.0, plotly 5.24.1, matplotlib 3.9.2", "Multi-page local web app, 5 interactive Plotly charts, static evaluation figures."],
        ["PDF Reporting", "reportlab 4.2.5", "Native vector PDF export and this final technical report (kaleido excluded)."],
        ["Optional GenAI", "google-genai 1.75.0 (commented out in requirements.txt)", "Optional Gemini narrative explanations; core app works fully offline without it."],
        ["Dev, Test &amp; Lint", "pytest 8.3.4, pytest-cov 5.0.0, ruff 0.8.4 (requirements-dev.txt)", "Offline automated testing, coverage measurement, and lint verification."],
    ]
    story.append(
        _styled_table(
            ["Group", "Pinned Packages &amp; Versions", "Role in Project"],
            dep_rows,
            [2.9 * cm, 6.7 * cm, CONTENT_W - 9.6 * cm],
            st,
            font_size=7.4,
            pad_v=3.8,
        )
    )
    story.append(Spacer(1, 0.35 * cm))

    story.append(Paragraph("<b>Notable Compatibility Decisions</b>", st["h2"]))
    for b in (
        "<b>Explicit CPU PyTorch index:</b> <i>requirements.txt</i> omits global <i>--extra-index-url</i> directives to prevent accidental index mixing. <i>torch==2.5.1+cpu</i> is installed first from PyTorch's CPU wheel index, followed by core pinned packages.",
        "<b>Intentional exclusion of <i>kaleido</i>:</b> Headless Plotly image export via <i>kaleido</i> is excluded due to Windows reliability concerns; exported PDF reports render native ReportLab vector bar charts instead.",
        "<b><i>pyarrow</i> vs. NumPy 1.26.4 handling:</b> Because the environment's <i>pyarrow</i> wheel targets NumPy 2.x while the stack pins <i>numpy==1.26.4</i>, Streamlit pages render escaped Markdown tables rather than <i>st.dataframe()</i>.",
        "<b>Zero spaCy statistical model download:</b> Skill extraction uses <i>spacy.blank('en')</i> paired with curated taxonomy patterns, keeping installation lightweight and deterministic.",
        "<b>Optional Gemini isolation:</b> <i>google-genai==1.75.0</i> remains commented out in <i>requirements.txt</i> (though present in the local Conda environment) so offline local-first setups remain completely self-contained.",
    ):
        story.append(_bullet(b, st))

    story.append(Spacer(1, 0.4 * cm))
    story.append(Paragraph("<b>Reproducible Scripts Included</b>", st["h2"]))
    script_rows = [
        ["scripts/validate_taxonomy.py", "Validates 242 canonical skills, 317 aliases, uniqueness, collisions, and zero external URIs."],
        ["scripts/validate_samples.py", "Validates the 8 synthetic resumes, 5 synthetic JDs, manifest integrity, and 4 benchmark template rows."],
        ["scripts/prepare_dataset.py", "Reproducible cleaning, PII redaction, near-duplicate grouping, and 70/15/15 split for opensporks/resumes."],
        ["scripts/train_role_classifier.py", "Phase 3C baseline CLI (5-fold StratifiedGroupKFold CV, validation selection, optional --eval-test)."],
        ["scripts/run_phase3c_experiments.py", "Isolated train.csv-only ablation runner (TF-IDF cleanup, SVC C tuning, RF+SVC ensembles)."],
        ["scripts/build_public_synthetic_dataset.py", "Deterministically builds the PII-free 40-pair public synthetic package from data/samples/."],
        ["scripts/build_final_report_pdf.py", "Generates this ReportLab PDF directly from verified JSON metrics, docs, and genuine screenshots."],
    ]
    story.append(_styled_table(["Script", "Purpose"], script_rows, [6.2 * cm, CONTENT_W - 6.2 * cm], st, font_size=7.3, pad_v=3.0))
    story.append(PageBreak())

    # =========================================================================
    # PAGE 5: SEC 5 DATASET PROVENANCE (PART 1: PRIVATE/LOCAL ML CORPUS)
    # =========================================================================
    story.extend(_section_header("5. Dataset Provenance, Privacy, and Public Synthetic Dataset", st))
    story.append(
        _callout(
            "<b>Strict Separation Notice:</b> The <b>private/local ML training corpus</b> (<i>opensporks/resumes</i>, "
            "2,481 cleaned rows) is <b>excluded from GitHub</b> via <i>.gitignore</i> due to residual privacy risks. "
            "The <b>public synthetic dataset</b> (<i>data/public_synthetic/</i>, 40 pairs) is authored fictional data "
            "for demonstration and schema review only — it was <b>not</b> used to train E1/B0 and is <b>not</b> real-world evaluation data.",
            st,
            kind="warn",
        )
    )
    story.append(Paragraph("<b>5.1 Private / Local ML Training Corpus (opensporks/resumes)</b>", st["h2"]))
    story.append(
        Paragraph(
            f"The supervised role classifier was trained on the public Hugging Face mirror <i>{prep['source']['dataset_id']}</i> "
            f"(license: <b>{prep['source']['license']}</b>; upstream origin: scraped sample resumes from <i>livecareer.com</i>), "
            f"pinned to revision SHA <i>{prep['source']['pinned_revision_sha'][:16]}...</i>. "
            f"The raw CSV ({prep['raw_file']['raw_rows']:,} rows, {prep['raw_file']['size_bytes'] / (1024*1024):.2f} MB) "
            "was verified unchanged by SHA-256 before and after preparation. <i>Resume_html</i> was dropped to exclude markup links, "
            f"{cleaning['dropped_empty_or_short_rows']} short record (&lt;50 words) and {cleaning['dropped_exact_duplicates']} exact duplicates "
            f"were removed, yielding <b>{cleaning['final_clean_rows']:,} cleaned records</b> "
            f"(word count: min {cleaning['word_count_min']}, median {cleaning['word_count_median']}, "
            f"mean {cleaning['word_count_mean']}, max {cleaning['word_count_max']:,}).",
            st["body"],
        )
    )

    nd = prep["near_duplicates"]
    story.append(
        Paragraph(
            f"To prevent data leakage without discarding legitimate records, near-duplicate clusters were identified using "
            f"TF-IDF (1-2 grams, <i>max_features=20000</i>, cosine &gt;= {nd['threshold']:.2f}) with Union-Find connected components: "
            f"<b>{nd['multi_doc_groups']} multi-document groups</b> ({nd['docs_in_multi_doc_groups']} documents, "
            f"max size {nd['max_group_size']}, <b>{nd['cross_category_groups']} cross-category groups</b>). "
            f"All {nd['total_groups_for_splitting']:,} groups were split intact via group-aware <i>StratifiedShuffleSplit</i> "
            f"(random_state=42) into <b>train: {splits['counts']['train']:,}</b> (70%), "
            f"<b>val: {splits['counts']['val']}</b> (15%), and <b>test: {splits['counts']['test']}</b> (15%) across all 24 categories.",
            st["body"],
        )
    )

    pii_rows = []
    for key, before in pii["matching_rows_before"].items():
        after = pii["matching_rows_after_residual"][key]
        pii_rows.append([key, str(before), str(after)])
    story.append(
        _styled_table(
            ["Automated Regex Pattern", "Rows Before Redaction", "Rows After (Residual)"],
            pii_rows,
            [CONTENT_W * 0.56, CONTENT_W * 0.22, CONTENT_W * 0.22],
            st,
            right_cols={1, 2},
            font_size=7.3,
            pad_v=2.6,
        )
    )
    story.append(
        Paragraph(
            f"Total automated replacements: <b>{pii['total_regex_replacements']}</b> across <b>{pii['rows_with_redactions']}</b> rows. "
            f"<b>Residual privacy caveat:</b> {pii['dob_keyword_rows_before']} rows contained DOB/date-of-birth keywords pre-redaction; "
            "13 matched structured date values and were masked, leaving <b>32 rows</b> with standalone keyword tokens without matching dates. "
            "Indirect identifiers may also persist in free text. Therefore, <b>all raw and processed CSVs remain gitignored</b>.",
            st["small"],
        )
    )
    story.append(Spacer(1, 0.25 * cm))
    story.append(
        _png_flowable(
            "reports/figures/phase1b_category_distribution.png",
            max_w=CONTENT_W - 1.2 * cm,
            max_h=8.0 * cm,
            border=True,
        )
    )
    story.append(Paragraph("Figure 2: Aggregate 24-category distribution across train, validation, and locked test splits (opensporks/resumes).", st["caption"]))
    story.append(PageBreak())

    # =========================================================================
    # PAGE 6: SEC 5 DATASET PROVENANCE (PART 2: PII CHART + PUBLIC SYNTHETIC)
    # =========================================================================
    story.append(Paragraph("<b>5.2 PII Redaction Summary (Aggregate Counts Only)</b>", st["h2"]))
    story.append(
        _png_flowable(
            "reports/figures/phase1b_pii_redaction_summary.png",
            max_w=CONTENT_W - 1.0 * cm,
            max_h=6.8 * cm,
            border=True,
        )
    )
    story.append(Paragraph("Figure 3: Detectable structured PII row counts before vs. after automated regex redaction (zero raw PII exposed).", st["caption"]))

    story.append(Spacer(1, 0.2 * cm))
    story.append(Paragraph("<b>5.3 Public Synthetic Demonstration Package (data/public_synthetic/)</b>", st["h2"]))
    story.append(
        Paragraph(
            "Because the real scraped corpus cannot be published safely to GitHub, the repository includes a clean, "
            "reproducible, <b>100% synthetic tabular dataset package</b> under <i>data/public_synthetic/</i>, generated "
            "deterministically by <i>scripts/build_public_synthetic_dataset.py</i> solely from the 13 authored demo files "
            "in <i>data/samples/</i> (8 resumes and 5 job descriptions, all using explicitly fictional companies and schools).",
            st["body"],
        )
    )
    syn_rows = [
        ["synthetic_resumes.csv", "8", "Structured catalog of SYN-RES-01 to SYN-RES-08. SYN-RES-08 is stored REDACTED ONLY (all fictional PII headers &amp; demo_scenario tokens stripped)."],
        ["synthetic_jobs.csv", "5", "Structured catalog of SYN-JD-01 to SYN-JD-05 with curated required and preferred skill lists."],
        ["synthetic_resume_jd_pairs.jsonl", "40", "Full 8 x 5 matrix strictly validating against data/benchmark/benchmark_schema.json (source_type='synthetic_authored', synthetic=true, is_template=false, pii_checked=true, SHA-256 dedup_hash)."],
        ["synthetic_resume_jd_pairs.csv", "40", "Flat tabular mirror of the JSONL file for direct inspection in Excel or Pandas; formula-injection safe."],
        ["README.md", "-", "Package documentation, schema reference, regeneration command, and explicit synthetic-only disclaimer."],
    ]
    story.append(_styled_table(["File", "Rows", "Contents and Safeguards"], syn_rows, [4.9 * cm, 1.1 * cm, CONTENT_W - 6.0 * cm], st, right_cols={1}, font_size=7.4, pad_v=3.2))

    story.append(Spacer(1, 0.25 * cm))
    story.append(Paragraph("<b>Rubric-Aligned Grade Distribution (40 Synthetic Pairs)</b>", st["h2"]))
    grade_rows = [
        ["Grade 3", "Strong Match", "5", "Direct domain, experience band, and core required skills (e.g., SYN-RES-01 vs SYN-JD-01)."],
        ["Grade 2", "Partial / Good Match", "3", "Transferable core skills with tooling depth or experience gaps (e.g., SYN-RES-07 vs SYN-JD-04)."],
        ["Grade 1", "Weak / Adjacent Match", "17", "Broadly related tech/analytics context but most required skills missing."],
        ["Grade 0", "Poor / Mismatch", "15", "Unrelated domain with negligible required-skill overlap (e.g., marketing vs DevOps)."],
    ]
    story.append(_styled_table(["Grade", "Label", "Pairs", "Criteria Summary"], grade_rows, [1.8 * cm, 3.3 * cm, 1.3 * cm, CONTENT_W - 6.4 * cm], st, right_cols={2}, font_size=7.4, pad_v=3.0))

    story.append(Spacer(1, 0.25 * cm))
    for b in (
        "<b>Automated safety checks (<i>tests/test_public_synthetic_dataset.py</i>):</b> Verified 0 detectable PII patterns, 0 emails, 0 URLs, 0 fictional placeholder strings (<i>jordan taylor</i>, <i>example.com</i>, <i>555-0199</i>, <i>123 example street</i>, <i>01/01/1995</i>), strict JSON Schema conformance, exact CSV-to-JSONL parity, and spreadsheet formula-injection safety.",
        "<b>Source sample note:</b> <i>data/samples/resumes/08_marketing_mismatch_with_fictional_pii.txt</i> retains RFC/FCC-reserved fictional placeholders strictly for Phase 2 PII-redaction unit tests, while <i>data/public_synthetic/</i> stores it exclusively redacted.",
        "<b>Minority classes in ML corpus:</b> Only 3 categories have &lt;70 cleaned rows in <i>opensporks/resumes</i>: <b>AGRICULTURE</b> (63 total: 44/10/9), <b>AUTOMOBILE</b> (36 total: 25/6/5), and <b>BPO</b> (22 total: 15/4/3).",
    ):
        story.append(_bullet(b, st))
    story.append(PageBreak())

    # =========================================================================
    # PAGE 7: SEC 6 PARSING, PII PROTECTION & NLP SKILL EXTRACTION
    # =========================================================================
    story.extend(_section_header("6. Resume Parsing, PII Protection, and NLP Skill Extraction", st))
    story.append(Paragraph("<b>6.1 File Validation and Multi-Format Parsing</b>", st["h2"]))
    for b in (
        "<b>Upload hygiene (<i>security/validation.py</i>):</b> Enforces allowed extensions (<i>.pdf</i>, <i>.docx</i>, <i>.txt</i>), maximum upload size (<b>5 MB</b>), maximum page count (<b>15 pages</b>), DOCX ZIP-bomb/safety checks, and filename sanitization to neutralize path traversal.",
        "<b>Format loaders (<i>parsers/loaders.py</i>):</b> Uses <b>PyMuPDF</b> for PDF text extraction (detecting empty/image-only scanned PDFs with warnings), <b>python-docx</b> for DOCX paragraphs and tables, and multi-encoding TXT loading — strictly in memory.",
        "<b>Cleaning &amp; sectioning:</b> Normalizes bullets, whitespace, and line endings while preserving four separate text views on <i>ParsedResume</i>: <i>raw_text</i>, <i>clean_text</i>, <i>redacted_text</i>, and segmented <i>sections</i> (summary, experience, skills, education, projects, certifications).",
        "<b>Idempotent PII redaction (<i>security/pii.py</i>):</b> Masks emails, US/Indian/international phones, LinkedIn/GitHub/portfolio URLs, generic URLs, SSNs, structured DOB values, labeled names, and street addresses. Only aggregate match counts are returned — raw matched PII is never logged.",
    ):
        story.append(_bullet(b, st))

    story.append(Paragraph("<b>6.2 Curated Local Skill Taxonomy (Phase 1A)</b>", st["h2"]))
    c_type = tax_meta["counts_by_skill_type"]
    story.append(
        Paragraph(
            f"A manually curated ESCO/O*NET-style ontology (<i>data/taxonomy/skills_taxonomy.json</i>, version {tax_meta['taxonomy_version']}) "
            f"covers <b>{tax_meta['total_skills']} canonical skills</b>, <b>{tax_meta['total_aliases']} aliases</b>, and "
            f"<b>{tax_meta['exact_match_only_count']} exact-match-only guards</b> across 8 role families "
            f"(external import: <i>false</i>; verified external URIs: <i>{tax_meta['verified_external_uris']}</i>).",
            st["body"],
        )
    )
    tax_rows = [
        ["Tool", str(c_type["tool"]), "Frameworks, libraries, cloud platforms, BI tools, and DevOps tooling (e.g., PyTorch, Docker, Power BI)."],
        ["Domain", str(c_type["domain"]), "Applied practices and specializations (e.g., NLP, ETL, CI/CD, A/B testing, Web Accessibility)."],
        ["Technical", str(c_type["technical"]), "Core languages and engineering foundations (e.g., Python, C++, C#, SQL, TypeScript, .NET)."],
        ["Soft", str(c_type["soft"]), "Cross-functional skills (e.g., stakeholder management, communication, problem solving, teamwork)."],
    ]
    story.append(_styled_table(["Skill Type", "Count", "Examples"], tax_rows, [2.6 * cm, 1.5 * cm, CONTENT_W - 4.1 * cm], st, right_cols={1}, font_size=7.4, pad_v=3.0))

    story.append(Paragraph("<b>6.3 Punctuation-Safe Skill Extraction</b>", st["h2"]))
    for b in (
        "<b>Beyond naive regex word boundaries:</b> Simple <i>\\b</i> regexes fail on punctuation-sensitive names. The extractor enforces punctuation-aware token boundaries across 16 sensitive skills including <b>C++</b>, <b>C#</b>, <b>.NET</b>, <b>Node.js</b>, <b>Express.js</b>, <b>Next.js</b>, <b>Vue.js</b>, <b>scikit-learn</b>, <b>CI/CD</b>, <b>A/B testing</b>, <b>UI/UX design</b>, <b>TCP/IP</b>, and <b>TLS/SSL</b>.",
        "<b>Deterministic matching order:</b> Longest-phrase-first matching using <i>spacy.blank('en')</i>, respecting case-sensitive aliases (65 skills) and 76 <i>exact_match_only</i> guards to curb false positives on short tokens (e.g., <i>R</i>, <i>C</i>, <i>Go</i>, <i>AI</i>, <i>ML</i>, <i>Git</i>).",
        "<b>Conservative optional fuzzy matching:</b> RapidFuzz threshold &gt;= 92 applies only to long non-guarded phrases; short and guarded skills are never fuzzy-matched.",
        "<b>Provenance metadata:</b> Deduplicates canonical skills while recording <i>matched_surface</i>, <i>match_type</i>, <i>sections_found</i>, <i>confidence</i>, and <i>skill_type</i>. The JD parser separates <i>required_skills</i> from <i>preferred_skills</i>.",
    ):
        story.append(_bullet(b, st))

    story.append(Paragraph("<b>6.4 Experience and Education Extraction</b>", st["h2"]))
    for b in (
        "<b>Interval-merged experience (<i>nlp/experience.py</i>):</b> Scans the experience section only (avoiding double-counting education, certifications, or projects). Parses <i>Mon YYYY</i>, <i>MM/YYYY</i>, and <i>YYYY</i> ranges plus <i>Present/Current/Till Date/Now</i>, merges overlapping or contiguous intervals, supports an injectable <i>reference_date</i> for reproducible tests, and falls back to explicit claims (e.g., <i>3+ years</i>, <i>1-3 years</i>). Missing experience stays <i>None</i> — never fabricated.",
        "<b>Ambiguity-guarded education (<i>nlp/education.py</i>):</b> Classifies 6 degree tiers (<i>phd</i>, <i>masters</i>, <i>bachelors</i>, <i>associate</i>, <i>diploma</i>, <i>high_school</i>) from the education section (full-text fallback only if heading absent), guarding ambiguous abbreviations such as <i>MS</i> and <i>BE</i>.",
    ):
        story.append(_bullet(b, st))
    story.append(PageBreak())

    # =========================================================================
    # PAGE 8: SEC 7 ML ROLE CLASSIFICATION (PART 1: METHOD + AGGREGATE RESULTS)
    # =========================================================================
    story.extend(_section_header("7. ML Role Classification and Verified E1 vs. B0 Results", st))
    story.append(
        Paragraph(
            "An optional 24-class supervised classifier predicts top-3 job-role categories strictly as <b>auxiliary context</b> "
            "(it does <b>not</b> modify hybrid match scores or automate hiring decisions). All feature vectorization occurs inside "
            "scikit-learn <i>Pipeline</i> objects to prevent leakage. Model selection used 5-fold <b>StratifiedGroupKFold</b> "
            "on <i>train.csv</i> and comparison on <i>val.csv</i>; <b><i>test.csv</i> remained locked</b> until a single "
            "pre-registered final evaluation of <b>E1_soft_50_50</b> (primary) against <b>B0_rf_baseline</b> (reference).",
            st["body"],
        )
    )

    story.append(Paragraph("<b>7.1 Leakage Audit (All 9 Pairwise Checks Passed = 0 Overlap)</b>", st["h2"]))
    lk_rows = [
        ["train vs val", str(leakage["train_vs_val_ID"]), str(leakage["train_vs_val_text_hash"]), str(leakage["train_vs_val_near_dup_group_id"])],
        ["train vs test", str(leakage["train_vs_test_ID"]), str(leakage["train_vs_test_text_hash"]), str(leakage["train_vs_test_near_dup_group_id"])],
        ["val vs test", str(leakage["val_vs_test_ID"]), str(leakage["val_vs_test_text_hash"]), str(leakage["val_vs_test_near_dup_group_id"])],
    ]
    story.append(
        _styled_table(
            ["Split Pair", "ID Overlap", "text_hash Overlap", "near_dup_group_id Overlap"],
            lk_rows,
            [CONTENT_W * 0.28, CONTENT_W * 0.22, CONTENT_W * 0.25, CONTENT_W * 0.25],
            st,
            right_cols={1, 2, 3},
            font_size=7.4,
            pad_v=2.8,
        )
    )

    story.append(Paragraph("<b>7.2 CV and Validation Model Selection Leaderboard (Pre-Test)</b>", st["h2"]))
    cv_rows = [
        ["B0_rf_baseline (RandomForest)", "0.6487 +/- 0.0212", "0.6602", "0.6914", "0.7116", "0.9111", "54.83 MB", "Preserved baseline"],
        ["T2_rf_sw_maxdf80 (RF + stop_words + max_df=0.80)", "0.6549 +/- 0.0187", "0.6654", "0.6971", "0.7197", "0.9164", "56.80 MB", "Component of E1"],
        ["S5_svc_C400 (Calib. LinearSVC, C=4.0)", "0.6367 +/- 0.0215", "0.6671", "0.6948", "0.6981", "0.8922", "14.68 MB", "Component of E1"],
        ["E2_soft_60_40 (60% T2 + 40% S5)", "0.6573 +/- 0.0291", "0.6842", "0.7141", "0.7251", "0.9137", "71.47 MB", "Experiment only"],
        ["E1_soft_50_50 (50% T2 + 50% S5)", "0.6597 +/- 0.0326", "0.6919", "0.7219", "0.7305", "0.9084", "71.48 MB", "Promoted active"],
    ]
    story.append(
        _styled_table(
            ["Candidate", "5-Fold CV Macro F1", "Val Macro F1", "Val Wtd F1", "Val Acc", "Val Top-3", "Size", "Role"],
            cv_rows,
            [4.55 * cm, 2.35 * cm, 1.55 * cm, 1.45 * cm, 1.25 * cm, 1.35 * cm, 1.45 * cm, CONTENT_W - 13.95 * cm],
            st,
            right_cols={1, 2, 3, 4, 5, 6},
            font_size=6.8,
            pad_v=2.9,
            highlight_rows={5},
        )
    )
    story.append(
        Paragraph(
            "<b>Baseline CV screening (6 pipelines on train.csv):</b> RandomForest 0.6487, Calibrated LinearSVC 0.6106, "
            "SGD log-loss 0.5922, LogisticRegression 0.5597, ComplementNB 0.4881, DummyClassifier 0.0037. "
            "<b>Rejected ablation:</b> Hardcoded template-stoplist removal (T5/T6) degraded both RF (0.6171 +/- 0.0413) "
            "and SVC (0.6219 +/- 0.0244) on CV and was discarded.",
            st["small"],
        )
    )

    story.append(Paragraph("<b>7.3 One-Time Locked Final Test Evaluation (test.csv, 372 rows)</b>", st["h2"]))
    story.append(
        Paragraph(
            f"Protocol: <i>{final_metrics['evaluation_protocol']}</i>. "
            f"Fit runtime: {final_metrics['fit_runtime_sec']} s; total runtime: {final_metrics['total_runtime_sec']} s. "
            "Aggregate metrics saved to <i>models/phase3c_final_test_metrics.json</i> (no raw resume text, PII, or individual predictions).",
            st["body"],
        )
    )
    test_rows = [
        ["Macro F1 (Primary Metric)", f"{e1_m['macro_f1']:.4f}", f"{b0_m['macro_f1']:.4f}", f"+{delta['macro_f1']:.4f}"],
        ["Weighted F1", f"{e1_m['weighted_f1']:.4f}", f"{b0_m['weighted_f1']:.4f}", f"+{delta['weighted_f1']:.4f}"],
        ["Accuracy", f"{e1_m['accuracy']:.4f}", f"{b0_m['accuracy']:.4f}", f"+{delta['accuracy']:.4f}"],
        ["Top-3 Accuracy", f"{e1_m['top_3_accuracy']:.4f}", f"{b0_m['top_3_accuracy']:.4f}", f"+{delta['top_3_accuracy']:.4f}"],
    ]
    story.append(
        _styled_table(
            ["Locked Test Metric (372 rows, 24 classes)", "E1_soft_50_50 (Primary)", "B0_rf_baseline (Ref.)", "Delta (E1 - B0)"],
            test_rows,
            [CONTENT_W * 0.40, CONTENT_W * 0.22, CONTENT_W * 0.22, CONTENT_W * 0.16],
            st,
            right_cols={1, 2, 3},
            font_size=8.0,
            pad_v=4.0,
            highlight_rows={1},
        )
    )
    story.append(Spacer(1, 0.3 * cm))
    story.append(
        _callout(
            "<b>Promotion Decision &amp; Safety:</b> <i>models/role_classifier_e1.joblib</i> (<b>71.48 MB</b>, gitignored) "
            "is now the default active optional classifier path in <i>src/resume_matcher/ui/services.py</i>. "
            "It loads lazily only when toggled on (default off), with explicit missing/corrupt warnings and <b>no silent fallback to B0</b>. "
            "Baseline <i>models/role_classifier.joblib</i> (<b>54.83 MB</b>) and its metrics JSON remain preserved unchanged.",
            st,
            kind="info",
        )
    )
    story.append(PageBreak())

    # =========================================================================
    # PAGE 9: SEC 7 ML ROLE CLASSIFICATION (PART 2: FULL 24-CLASS TABLE)
    # =========================================================================
    story.append(Paragraph("<b>7.4 Per-Class Locked Test Metrics (All 24 Categories)</b>", st["h2"]))
    story.append(
        Paragraph(
            "The table below reports exact precision, recall, and F1 for <b>E1_soft_50_50</b> compared against "
            "<b>B0_rf_baseline</b> on the locked 372-row test split. Low-support classes (&lt;11 test rows) are flagged.",
            st["body"],
        )
    )

    cls_rows: list[list[Any]] = []
    hl_low: set[int] = set()
    for idx, cls_name in enumerate(e1_m["classes"], start=1):
        em = e1_m["per_class"][cls_name]
        bm = b0_m["per_class"][cls_name]
        df1 = em["f1"] - bm["f1"]
        flag = "LOW" if em["low_support"] else ""
        if em["low_support"]:
            hl_low.add(idx)
        sign = "+" if df1 > 0 else ""
        cls_rows.append(
            [
                cls_name,
                str(em["support"]),
                flag,
                f"{em['precision']:.4f}",
                f"{em['recall']:.4f}",
                f"{em['f1']:.4f}",
                f"{bm['f1']:.4f}",
                f"{sign}{df1:.4f}",
            ]
        )
    story.append(
        _styled_table(
            ["Category", "Support", "Flag", "E1 Prec.", "E1 Rec.", "E1 F1", "B0 F1", "Delta F1"],
            cls_rows,
            [4.8 * cm, 1.45 * cm, 1.25 * cm, 1.95 * cm, 1.95 * cm, 1.95 * cm, 1.95 * cm, CONTENT_W - 15.3 * cm],
            st,
            right_cols={1, 3, 4, 5, 6, 7},
            font_size=7.0,
            pad_v=2.7,
            highlight_rows=hl_low,
        )
    )
    story.append(Spacer(1, 0.3 * cm))
    story.append(
        _callout(
            "<b>Low-Support &amp; Error-Analysis Notes:</b><br/>"
            "- <b>BPO (support=3, LOW):</b> Jumped 0.0000 -&gt; 0.5000 on just <b>1/3 correct</b> prediction. Treat as high variance, not a robust improvement.<br/>"
            "- <b>AUTOMOBILE (support=5, LOW):</b> Scored <b>0.0000</b> F1 for both E1 and B0 (0/5 recalled).<br/>"
            "- <b>AGRICULTURE (support=9, LOW):</b> Unchanged at <b>0.5714</b> F1 (4/9 recalled).<br/>"
            "- <b>Adequately supported shifts:</b> Strongest gain was <b>ARTS</b> (0.0000 -&gt; 0.3158, 3/15 recalled); "
            "largest drops were <b>SALES</b> (-0.1325), <b>CONSULTANT</b> (-0.0986), and <b>BANKING</b> (-0.0918). "
            "Prior read-only <i>train.csv</i> diagnostics identified strong lexical overlap between <b>ARTS &amp; TEACHER</b> "
            "(centroid cosine 0.789; 43.1% of ARTS training docs contain 'teacher') and <b>CONSULTANT &amp; IT</b> (cosine 0.790).",
            st,
            kind="warn",
        )
    )
    story.append(PageBreak())

    # =========================================================================
    # PAGE 10: SEC 7 ML ROLE CLASSIFICATION (PART 3: DIAGNOSTIC FIGURES)
    # =========================================================================
    story.append(Paragraph("<b>7.5 Locked Test Diagnostic Figures (E1_soft_50_50)</b>", st["h2"]))
    story.append(
        _png_flowable(
            "reports/figures/phase3_final_test_confusion_matrix.png",
            max_w=CONTENT_W - 0.8 * cm,
            max_h=11.4 * cm,
            border=True,
        )
    )
    story.append(Paragraph("Figure 4: 24-class confusion matrix on locked test.csv (372 rows) for E1_soft_50_50 (aggregate counts only).", st["caption"]))
    story.append(Spacer(1, 0.25 * cm))
    story.append(
        _png_flowable(
            "reports/figures/phase3_final_test_per_class_f1.png",
            max_w=CONTENT_W - 1.2 * cm,
            max_h=9.6 * cm,
            border=True,
        )
    )
    story.append(Paragraph("Figure 5: Per-class F1 on locked test.csv for E1_soft_50_50. Orange bars mark low-support classes (&lt;11 samples; AUTOMOBILE = 0.0000).", st["caption"]))
    story.append(PageBreak())

    # =========================================================================
    # PAGE 11: SEC 8 MINILM EMBEDDINGS & HYBRID MATCHING FORMULA
    # =========================================================================
    story.extend(_section_header("8. MiniLM Embeddings and Hybrid Matching Formula", st))
    story.append(Paragraph("<b>8.1 Local CPU Semantic Embeddings (Phase 3D)</b>", st["h2"]))
    for b in (
        "<b>Model:</b> <i>sentence-transformers/all-MiniLM-L6-v2</i> (<b>87.34 MB</b>, cached locally under <i>HF_HOME=D:\\hf_cache</i>). Produces <b>384-dimensional, L2-normalized</b> embeddings on CPU with zero fine-tuning and lazy loading.",
        "<b>Tokenizer-aware chunking:</b> MiniLM's effective sequence limit is <b>256 tokens</b> (note: <i>tokenizer.model_max_length</i> reports 512, whereas <i>SentenceTransformer.max_seq_length</i> is 256). Dense technical text reached up to 5.79 WordPiece tokens per word, causing initial 160-word chunks to truncate at 281 tokens. The improved chunker (<i>embeddings/chunking.py</i>) enforces <i>min(max_tokens, model.max_seq_length)</i> with <b>overlap=48 tokens</b>, <b>safety_margin=6</b>, word-aligned splitting, giant unbroken-token re-tokenization verification, and a <b>120-word / 24-overlap</b> fallback.",
        "<b>Verified stress check:</b> Under offline local-cache testing (<i>HF_HUB_OFFLINE=1</i>), all 8 synthetic resumes plus dense-skills and giant unbroken URL stress cases chunked cleanly to <b>&lt;= 250 tokens</b> (strictly below 256) with zero silent truncation.",
        "<b>Aggregation &amp; privacy-safe caching:</b> Chunks are aggregated with word-count-weighted pooling and re-normalized. An in-memory <i>OrderedDict</i> LRU cache keys strictly by <i>(model_name, mode, sha256(text), chunk_params)</i> — never raw text — and never persists embeddings to disk.",
    ):
        story.append(_bullet(b, st))

    story.append(Paragraph("<b>8.2 Hybrid Resume-JD Match Score Formula</b>", st["h2"]))
    story.append(
        Paragraph(
            "All four component scores are validated finite and clamped to <b>0 - 100</b>. Initial default weights "
            "sum to <b>1.00</b> and can be overridden interactively in the sidebar:",
            st["body"],
        )
    )
    story.append(
        _callout(
            "<b>Overall Match Score =</b> &nbsp; "
            "<b>0.40</b> x Semantic &nbsp;+&nbsp; "
            "<b>0.30</b> x Skill Overlap &nbsp;+&nbsp; "
            "<b>0.15</b> x Lexical &nbsp;+&nbsp; "
            "<b>0.15</b> x Experience",
            st,
            kind="info",
        )
    )
    story.append(Spacer(1, 0.25 * cm))
    comp_rows = [
        ["Semantic Similarity", "40%", "Cosine similarity between L2-normalized MiniLM embeddings of resume and JD, scaled to 0-100. Disabled cleanly if local cache is absent."],
        ["Skill Overlap", "30%", "Tiered JD skill alignment (required weighted higher than preferred). Exact canonical matches take priority over semantic fallback (>= 0.72)."],
        ["Lexical Similarity", "15%", "Pair-local TF-IDF cosine similarity between resume and JD text, capturing exact domain vocabulary independently of dense embeddings."],
        ["Experience Relevance", "15%", "Compares interval-merged estimated resume years against JD minimum requirement. Uses neutral policy when experience is missing — never invents years."],
    ]
    story.append(_styled_table(["Component", "Default Weight", "Computation &amp; Safeguards"], comp_rows, [3.3 * cm, 2.2 * cm, CONTENT_W - 5.5 * cm], st, right_cols={1}, font_size=7.4, pad_v=3.4))

    story.append(Paragraph("<b>8.3 Weight Renormalization, Evidence, and Unvalidated Defaults</b>", st["h2"]))
    for b in (
        "<b>Missing-component renormalization:</b> If the local MiniLM encoder is unavailable (or disabled) or experience cannot be reliably extracted, active weights are safely renormalized to sum to 1.00 while recording the exact <i>weights_used</i> map in <i>MatchResult</i>.",
        "<b>Explainable evidence pairs:</b> Extracts up to 5 top matching resume-JD snippet pairs with section label, similarity score, and method (semantic or lexical), alongside human-readable notes explaining why a score is high or low.",
        "<b>Calibration caveat:</b> Initial weights (40/30/15/15) are configurable heuristics not yet validated or ablated against a real-world audited 30-50 pair benchmark. Additionally, raw <i>all-MiniLM-L6-v2</i> cosine similarities between unrelated English texts often land around 0.25-0.35, so semantic scores rarely hit 0 on domain mismatches.",
    ):
        story.append(_bullet(b, st))
    story.append(PageBreak())

    # =========================================================================
    # PAGE 12: SEC 9 SKILL-GAP ANALYSIS, ATS RUBRIC & EXPORTS
    # =========================================================================
    story.extend(_section_header("9. Skill-Gap Analysis, ATS-Readiness Rubric, and Exports", st))
    story.append(Paragraph("<b>9.1 Tiered Skill-Gap Analysis (matching/skill_gap.py)</b>", st["h2"]))
    story.append(
        Paragraph(
            "Every job description skill is partitioned into <b>required</b>, <b>preferred</b>, or <b>general</b> tiers "
            "(when a JD omits explicit required/preferred headings). Skills are matched deterministically against the resume's "
            "extracted canonical set in two stages:",
            st["body"],
        )
    )
    for b in (
        "<b>Stage 1 - Exact canonical match (priority):</b> Checks normalized canonical taxonomy matches first (similarity = 1.00) and records which resume section(s) provided the evidence (e.g., <i>skills</i>, <i>experience</i>, <i>projects</i>).",
        "<b>Stage 2 - Semantic fallback (optional, threshold &gt;= 0.72):</b> When a local MiniLM encoder is enabled, unmatched JD skills are compared against unmatched resume skills; pairs with cosine similarity &gt;= 0.72 are credited at a discounted factor as semantic matches and explicitly labeled separately from exact matches.",
        "<b>Skill category grouping:</b> All matched and missing skills retain their taxonomy type (<i>technical</i>, <i>tool</i>, <i>domain</i>, <i>soft</i>) so reviewers can distinguish missing core tools from minor soft-skill gaps.",
    ):
        story.append(_bullet(b, st))

    story.append(Paragraph("<b>9.2 Transparent Heuristic ATS-Readiness Rubric (ats/checker.py)</b>", st["h2"]))
    ats_rows = [
        ["Parseability", "20%", "Checks readable text presence, absence of empty/scanned-PDF warnings, length hygiene, and clean extraction."],
        ["Section Completeness", "20%", "Detects standard resume headings (summary, experience, skills, education, projects/certifications)."],
        ["JD Keyword / Skill Alignment", "30%", "Evaluates alignment with JD required/preferred taxonomy skills and pair-local lexical overlap (omitted/renormalized in standalone mode)."],
        ["Impact Language", "15%", "Checks presence of action verbs and quantified outcomes (percentages, counts, latencies, dollar/hour savings)."],
        ["Readability", "15%", "Checks balanced line/sentence lengths, word-count band, and structured bullet formatting."],
    ]
    story.append(_styled_table(["ATS Category", "Weight", "Transparent Heuristic Checks"], ats_rows, [4.2 * cm, 1.5 * cm, CONTENT_W - 5.7 * cm], st, right_cols={1}, font_size=7.5, pad_v=3.4))
    story.append(Spacer(1, 0.2 * cm))
    story.append(
        _callout(
            "<b>ATS Disclaimer:</b> The ATS-readiness score is an educational, heuristic checklist reflecting common parsing "
            "and formatting practices. It does <b>not</b> represent or guarantee compatibility with proprietary commercial ATS "
            "software (such as Workday, Taleo, iCIMS, or Greenhouse).",
            st,
            kind="warn",
        )
    )

    story.append(Paragraph("<b>9.3 Privacy-Safe In-Memory Exports (reporting/exports.py)</b>", st["h2"]))
    exp_rows = [
        ["JSON Export", "UTF-8 JSON", "Structured scores, weights_used, skill gap, ATS report, explanation, aggregate PII counts, and disclaimer. Excludes raw_text &amp; clean_text unconditionally (redacted_text excluded by default)."],
        ["Single-Match CSV", "UTF-8-SIG CSV", "Summary KPIs plus per-skill tier/status/match_type/similarity/evidence rows. Formula-injection safe (prefixes leading =, +, -, @, tab, CR with single quote)."],
        ["Batch Ranking CSV", "UTF-8-SIG CSV", "Rank, sanitized filename, overall &amp; component scores, ATS score, missing required count, estimated years, and auxiliary top role. Formula-injection safe."],
        ["ReportLab PDF", "Vector A4 PDF", "Executive KPI cards, native vector component bar chart, skill gap table, explanation summary, ATS checklist, and PII-redacted evidence pairs. All dynamic text XML-escaped; no kaleido."],
    ]
    story.append(_styled_table(["Format", "Encoding", "Contents &amp; Privacy/Security Controls"], exp_rows, [3.0 * cm, 2.3 * cm, CONTENT_W - 5.3 * cm], st, font_size=7.4, pad_v=3.3))
    story.append(PageBreak())

    # =========================================================================
    # PAGE 13: SEC 10 STREAMLIT INTERFACE (PART 1: ANALYZE + BATCH)
    # =========================================================================
    story.extend(_section_header("10. Streamlit Interface and Genuine Application Screenshots", st))
    story.append(
        Paragraph(
            "The web interface was verified live locally at <i>http://localhost:8501</i> using synthetic demo data only "
            "(<i>HF_HOME=D:\\hf_cache</i>, <i>HF_HUB_OFFLINE=1</i>, Gemini disabled). It is <b>not publicly deployed</b>. "
            "All three pages rendered with zero exceptions across desktop and responsive layouts, including all JSON/CSV/PDF "
            "downloads and the <b>Clear Session Data</b> state reset. Below are genuine screenshots captured from the running app.",
            st["body"],
        )
    )
    story.append(
        _png_flowable(
            "reports/app_analyze_overview.png",
            max_w=CONTENT_W - 0.6 * cm,
            max_h=9.2 * cm,
            border=True,
        )
    )
    story.append(
        Paragraph(
            "Figure 6: Analyze Resume - Overview tab (synthetic demo SYN-RES-01 vs SYN-JD-01: Overall 72.5/100; "
            "Semantic 66.5, Skill 92.5, Lexical 21.1, Experience 100.0, ATS Heuristic 89.8). All gauge ticks render cleanly.",
            st["caption"],
        )
    )
    story.append(Spacer(1, 0.25 * cm))
    story.append(
        _png_flowable(
            "reports/app_batch_candidate_details.png",
            max_w=CONTENT_W - 0.6 * cm,
            max_h=9.2 * cm,
            border=True,
        )
    )
    story.append(
        Paragraph(
            "Figure 7: Batch Ranking - Inspect Candidate Details (8 synthetic demo resumes ranked against SYN-JD-01: "
            "#1 01_data_scientist_strong.txt at 72.5 vs #8 08_marketing_mismatch_with_fictional_pii.txt at 30.0). "
            "Note minor cosmetic overlap between 'Skill Count' x-axis label and legend on the right chart.",
            st["caption"],
        )
    )
    story.append(PageBreak())

    # =========================================================================
    # PAGE 14: SEC 10 (PART 2: METHODOLOGY PAGE) + SEC 11 GEMINI & FALLBACK
    # =========================================================================
    story.append(Paragraph("<b>10.1 Methodology, Privacy &amp; Limitations Page (Genuine Screenshot)</b>", st["h2"]))
    story.append(
        _png_flowable(
            "reports/app_methodology_privacy.png",
            max_w=CONTENT_W - 0.6 * cm,
            max_h=9.2 * cm,
            border=True,
        )
    )
    story.append(
        Paragraph(
            "Figure 8: Methodology, Privacy &amp; Limitations page showing transparent weight defaults, ATS heuristic rubric, "
            "auxiliary role classifier caveats, privacy guarantees, and Clear Session Data behavior.",
            st["caption"],
        )
    )
    story.append(Spacer(1, 0.25 * cm))

    story.extend(_section_header("11. Optional Gemini Integration and Local Fallback", st))
    story.append(
        Paragraph(
            "The explanation layer (<i>src/resume_matcher/genai/</i>) separates factual match computation from optional "
            "narrative generation. By default, <b>Gemini is disabled</b> (<i>ENABLE_GEMINI=false</i>) and the application "
            "produces a fast, deterministic local summary using <i>MatchResult</i> scores, matched/missing skills, and ATS items.",
            st["body"],
        )
    )
    for b in (
        "<b>Triple opt-in privacy gate:</b> External Gemini calls require all three conditions simultaneously: (1) sidebar toggle enabled, (2) explicit privacy consent checkbox ticked after reading the warning banner, and (3) a non-placeholder <i>GEMINI_API_KEY</i> via environment variable or Streamlit secrets.",
        "<b>PII sanitization &amp; prompt-injection isolation:</b> Only <i>redacted_text</i> (never <i>raw_text</i>) is passed through <i>sanitize_for_external_llm()</i> and capped at 4,000 characters per excerpt. Untrusted resume/JD text is wrapped in XML-style delimiter tags with closing-tag neutralization.",
        "<b>Strict schema &amp; safety filter:</b> Responses are validated against a strict Pydantic v2 <i>MatchExplanation</i> model (<i>extra='forbid'</i>). An output filter rejects any text attempting to issue automated hiring or rejection verdicts.",
        "<b>Error hygiene &amp; deterministic fallback:</b> Missing key, timeout, rate limit, network error, invalid JSON, or unsafe output triggers a clean fallback to <i>local_fallback</i>. API keys use <i>repr=False</i> and are never logged or leaked into error strings.",
        "<b>Verification status:</b> Live Google Gemini API calls are <b>pending / not yet verified</b> in this project. All Gemini code paths have been tested exclusively with mocked offline responses.",
    ):
        story.append(_bullet(b, st))
    story.append(Spacer(1, 0.2 * cm))
    story.append(
        _callout(
            "<b>Clear Distinction:</b> Narrative explanations — whether local deterministic or optional Gemini — "
            "<b>never modify</b> numeric match scores, skill-gap lists, or ATS check results.",
            st,
            kind="info",
        )
    )
    story.append(PageBreak())

    # =========================================================================
    # PAGE 15: SEC 12 TESTING, COVERAGE & LINT + SEC 13 LIMITATIONS
    # =========================================================================
    story.extend(_section_header("12. Testing, Coverage, and Lint Results", st))
    story.append(
        Paragraph(
            "Verification ran offline inside <i>D:\\conda_envs\\resume-matcher</i> with <i>HF_HUB_OFFLINE=1</i> "
            "(zero external downloads, zero live Gemini API calls). Test coverage snapshots were captured per module "
            "as each phase completed.",
            st["body"],
        )
    )
    test_summary = [
        ["Full Offline Pytest Suite", "116 passed, 1 skipped, 19 warnings (22.88 s)", "Includes new E1 loader/fallback tests and 3 public synthetic dataset safety tests; skipped item is the gated live MiniLM test."],
        ["Live Offline MiniLM Test", "11 passed, 5 warnings (9.26 s)", "HF_HOME=D:\\hf_cache, HF_HUB_OFFLINE=1, RUN_SLOW_EMBEDDING_TESTS=1; verified all chunks <= 250/256 tokens."],
        ["Ruff Static Analysis", "All checks passed!", "Clean on src/, tests/, app.py, and scripts/build_public_synthetic_dataset.py."],
        ["Pre-existing Lint Item", "1 unused import (outside app code)", "scripts/run_phase3c_experiments.py:14 (unused pathlib.Path)."],
        ["Module Coverage Snapshots", "89% - 95%", "parsers/security 93% (Ph 2), embeddings 89%, matching+ats 95%, genai 91%, reporting+ui 92%. Unified post-promotion cov run pending."],
    ]
    story.append(_styled_table(["Check", "Verified Outcome", "Notes"], test_summary, [3.8 * cm, 4.7 * cm, CONTENT_W - 8.5 * cm], st, font_size=7.3, pad_v=3.0))
    story.append(Spacer(1, 0.15 * cm))
    story.append(
        Paragraph(
            "<i>Note on warnings:</i> The 19 warnings in the full offline suite originate from upstream dependencies "
            "(SWIG deprecation warnings in PyMuPDF and <i>pyparsing</i> deprecation warnings in Matplotlib), not project logic.",
            st["small"],
        )
    )
    story.append(Spacer(1, 0.25 * cm))

    story.extend(_section_header("13. Limitations and Responsible Use", st))
    lim_rows = [
        ["Scraped ML Training Corpus", "opensporks/resumes comes from public livecareer.com mock/sample resumes whose formatting differs from real applicant PDFs; metrics reflect this benchmark only."],
        ["Minority-Class Variance", "AGRICULTURE (9 test), AUTOMOBILE (5 test, F1 0.0000), and BPO (3 test, E1 F1 0.5000 on 1/3 correct) have high variance. ARTS and TEACHER overlap heavily (cosine 0.789)."],
        ["Residual Processed-Data PII", "32 processed CSV rows still retain standalone DOB keyword tokens without structured dates. Raw and processed CSVs are strictly excluded from public GitHub."],
        ["Unvalidated Heuristic Weights", "Default match weights (40/30/15/15) and ATS rubric weights (20/20/30/15/15) have not yet been evaluated against an audited 30-50 pair real-world benchmark."],
        ["Uncalibrated Cosine Baseline", "Raw all-MiniLM-L6-v2 cosine similarity between unrelated English texts commonly falls in 0.25-0.35; semantic scores rarely reach 0 on mismatches."],
        ["Pending Verifications", "Live Google Gemini API calls (mocked offline only) and public cloud deployment have not been executed. App verified locally only."],
        ["No OCR / Scraping / Cloud DB", "Image-only scanned PDFs trigger warnings rather than OCR. No job-board scraping or persistent cloud storage is included."],
        ["Minor Known UI Items", "In Batch Candidate Details, 'Skill Count' x-axis label slightly overlaps the chart legend; at narrow 651x578 viewports, Streamlit 1.69.0's sidebar may briefly overlap main controls."],
    ]
    story.append(_styled_table(["Limitation", "Impact and Mitigation"], lim_rows, [4.2 * cm, CONTENT_W - 4.2 * cm], st, font_size=7.3, pad_v=2.9))
    story.append(Spacer(1, 0.25 * cm))
    story.append(
        _callout(
            "<b>Responsible-Use Statement:</b> This software is strictly a <b>human-in-the-loop decision-support tool</b>. "
            "It must <b>not</b> be used to automatically accept, reject, rank-gate, or disqualify job applicants. "
            "<b>Clear Session Data</b> removes uploads, parsed objects, and results from <i>st.session_state</i> only "
            "and does not claim secure physical RAM erasure.",
            st,
            kind="warn",
        )
    )
    story.append(PageBreak())

    # =========================================================================
    # PAGE 16: SEC 14 INSTALLATION & EXECUTION + SEC 15 GITHUB & CONCLUSION
    # =========================================================================
    story.extend(_section_header("14. Installation and Execution Instructions", st))
    story.append(
        Paragraph(
            "Run commands in Windows PowerShell inside the project root directory using a dedicated Python 3.11 environment "
            "(do not modify the base Anaconda environment). Install CPU-only PyTorch <b>first</b>:",
            st["body"],
        )
    )
    story.append(
        _code_box(
            [
                "# 1. Install PyTorch CPU first",
                r"D:\conda_envs\resume-matcher\python.exe -m pip install torch==2.5.1+cpu --index-url https://download.pytorch.org/whl/cpu",
                "",
                "# 2. Install pinned core and optional dev dependencies",
                r"D:\conda_envs\resume-matcher\python.exe -m pip install -r requirements.txt",
                r"D:\conda_envs\resume-matcher\python.exe -m pip install -r requirements-dev.txt",
                "",
                "# 3. Launch Streamlit locally (offline Hugging Face cache)",
                '$env:HF_HOME = "D:\\hf_cache"',
                '$env:HF_HUB_OFFLINE = "1"',
                r"D:\conda_envs\resume-matcher\python.exe -m streamlit run app.py",
                "",
                "# 4. Run offline automated tests and Ruff lint checks",
                r"D:\conda_envs\resume-matcher\python.exe -m pytest -v --tb=short",
                r"D:\conda_envs\resume-matcher\python.exe -m ruff check src tests app.py scripts/build_public_synthetic_dataset.py",
                "",
                "# 5. Optional: regenerate the PII-free public synthetic dataset package",
                '$env:PYTHONPATH = "src"',
                r"D:\conda_envs\resume-matcher\python.exe scripts/build_public_synthetic_dataset.py",
            ],
            st,
        )
    )
    story.append(Spacer(1, 0.2 * cm))
    story.append(
        Paragraph(
            "<b>Optional notes:</b> Standalone scripts under <i>scripts/</i> require <i>$env:PYTHONPATH = 'src'</i> "
            "because the package is not editable-installed. If the local MiniLM cache or <i>models/role_classifier_e1.joblib</i> "
            "is absent in a fresh clone, the application continues cleanly in lexical/skill-only mode with clear warnings. "
            "To enable optional Gemini explanations locally, install <i>google-genai==1.75.0</i>, configure <i>GEMINI_API_KEY</i> "
            "in an untracked <i>.env</i> file, toggle Gemini on, and grant explicit consent in the sidebar.",
            st["body_left"],
        )
    )
    story.append(Spacer(1, 0.35 * cm))

    story.extend(_section_header("15. GitHub Repository and Conclusion", st))
    repo_tbl = Table(
        [
            [
                Paragraph("<b>Public GitHub Repository</b>", st["small"]),
                Paragraph(f'<link href="{GITHUB_URL}" color="#1D4ED8">{GITHUB_URL}</link>', st["small"]),
            ],
            [
                Paragraph("<b>Published Contents</b>", st["small"]),
                Paragraph(
                    "Full Python source code, Streamlit UI, pinned requirements, unit/integration tests, "
                    "curated skill taxonomy, <i>data/public_synthetic/</i> (40 PII-free pairs), aggregate evaluation metrics JSON, "
                    "diagnostic figures, genuine app screenshots, and documentation.",
                    st["small"],
                ),
            ],
            [
                Paragraph("<b>Strictly Excluded (Gitignored)</b>", st["small"]),
                Paragraph(
                    "<i>data/raw/*</i>, <i>data/processed/*.csv</i>, <i>models/**/*.joblib</i>, <i>.env</i>, "
                    "<i>.streamlit/secrets.toml</i>, local model caches, and temporary exports.",
                    st["small"],
                ),
            ],
        ],
        colWidths=[4.2 * cm, CONTENT_W - 4.2 * cm],
    )
    repo_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
                ("BOX", (0, 0), (-1, -1), 0.7, BORDER),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
            ]
        )
    )
    story.append(repo_tbl)
    story.append(Spacer(1, 0.35 * cm))

    story.append(Paragraph("<b>Conclusion</b>", st["h2"]))
    story.append(
        Paragraph(
            "<b>AI Resume Analyzer &amp; Job Matcher</b> delivers a complete, tested, local-first decision-support "
            "application that balances modern NLP/ML capabilities with transparency, privacy, and responsible-use guardrails. "
            "Core achievements include punctuation-safe skill extraction across 242 canonical skills, idempotent PII redaction, "
            "tokenizer-aware CPU MiniLM chunking (&lt;= 250/256 tokens), leakage-safe ML evaluation demonstrating a "
            "<b>+0.0440 Macro F1 improvement</b> from promoting <b>E1_soft_50_50</b> (<b>0.6745</b> vs. <b>0.6305</b> on "
            "locked <i>test.csv</i>), a transparent hybrid matcher and heuristic ATS checklist, consent-gated optional Gemini "
            "explanations with deterministic fallback, privacy-safe JSON/CSV/PDF exports, a genuine verified Streamlit UI, "
            "and a clean 40-pair synthetic public dataset package.",
            st["body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Future work:</b> Conducting a manually audited 30-50 pair real-world resume-JD relevance benchmark for "
            "weight calibration and ablation (Spearman correlation, NDCG@k), live Gemini API validation, minor chart legend "
            "polish on the batch details view, optional OCR for scanned PDFs, and expanded training data for minority role "
            "categories (BPO, AUTOMOBILE, AGRICULTURE).",
            st["body"],
        )
    )
    story.append(Spacer(1, 0.4 * cm))
    story.append(HRFlowable(width="100%", thickness=0.6, color=BORDER, spaceAfter=6))
    story.append(
        Paragraph(
            "All metrics, dataset counts, test results, and screenshots in this report reflect verified local project "
            "artifacts at commit <b>4880bf2</b>. No external API claims, real-world benchmark claims, or public deployment "
            "claims are made.",
            ParagraphStyle("EndNote", parent=st["caption"], fontSize=7.4),
        )
    )

    doc.build(story, onFirstPage=_draw_chrome, onLaterPages=_draw_chrome)
    return out_path


def main() -> int:
    pdf_path = build_report()
    print(f"FINAL REPORT PDF GENERATED: {pdf_path} ({pdf_path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
