"""Unit tests for Phase 2 PDF, DOCX, TXT loaders, cleaning, and sectioning."""

from __future__ import annotations

import io

import docx
import fitz
import pytest

from resume_matcher.parsers import (
    clean_resume_text,
    detect_section_heading,
    load_docx_bytes,
    load_pdf_bytes,
    load_txt_bytes,
    segment_sections,
)
from resume_matcher.security import (
    CorruptedDocumentError,
    EmptyDocumentError,
    EncryptedDocumentError,
    PageLimitExceededError,
)


def _make_pdf_bytes(
    pages_text: list[str],
    encrypt_password: str | None = None,
) -> bytes:
    doc = fitz.open()
    for txt in pages_text:
        page = doc.new_page()
        if txt:
            page.insert_text((72, 72), txt)
    if encrypt_password:
        data = doc.tobytes(
            encryption=fitz.PDF_ENCRYPT_AES_256,
            owner_pw=encrypt_password,
            user_pw=encrypt_password,
        )
    else:
        data = doc.tobytes()
    doc.close()
    return data


def _make_image_only_pdf_bytes() -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 20, 20), 0)
    pix.set_rect(pix.irect, (200, 200, 200))
    page.insert_image(fitz.Rect(50, 50, 150, 150), pixmap=pix)
    data = doc.tobytes()
    doc.close()
    return data


def _make_docx_bytes(paragraphs: list[str], table_rows: list[list[str]] | None = None) -> bytes:
    document = docx.Document()
    for p in paragraphs:
        document.add_paragraph(p)
    if table_rows:
        tbl = document.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row_vals in enumerate(table_rows):
            for c_idx, val in enumerate(row_vals):
                tbl.rows[r_idx].cells[c_idx].text = val
    buf = io.BytesIO()
    document.save(buf)
    return buf.getvalue()


def test_pdf_loader_extracts_text_and_enforces_limits() -> None:
    pdf = _make_pdf_bytes(
        [
            "SUMMARY\n"
            "Python backend developer with 3 years experience\n"
            "building REST APIs and relational SQL schemas.\n"
            "Focused on automated testing, Docker containers,\n"
            "PostgreSQL query optimization, and clear technical docs.\n"
            "Delivered reliable microservices, CI pipelines,\n"
            "and structured logging across multiple product teams."
        ]
    )
    loaded = load_pdf_bytes(pdf, max_pages=5)
    assert loaded.file_type == "pdf"
    assert loaded.page_count == 1
    assert "Python backend developer" in loaded.text
    assert loaded.warnings == []

    # Page limit exceeded
    many_pages = _make_pdf_bytes(["page text"] * 4)
    with pytest.raises(PageLimitExceededError):
        load_pdf_bytes(many_pages, max_pages=3)


def test_pdf_loader_encrypted_corrupted_empty_and_scanned_warnings() -> None:
    encrypted = _make_pdf_bytes(["Secret Resume Content"], encrypt_password="pass123")
    with pytest.raises(EncryptedDocumentError) as enc_exc:
        load_pdf_bytes(encrypted)
    assert "Secret Resume Content" not in str(enc_exc.value)

    with pytest.raises(CorruptedDocumentError):
        load_pdf_bytes(b"%PDF-1.4 CORRUPTED GARBAGE SECRET_TEXT")

    empty_pdf = _make_pdf_bytes([""])
    with pytest.raises(EmptyDocumentError):
        load_pdf_bytes(empty_pdf)

    scanned_pdf = _make_image_only_pdf_bytes()
    loaded_scanned = load_pdf_bytes(scanned_pdf)
    assert any("OCR is outside MVP scope" in w for w in loaded_scanned.warnings)


def test_docx_loader_extracts_paragraphs_and_tables_in_order() -> None:
    data = _make_docx_bytes(
        paragraphs=["SUMMARY", "Data analyst skilled in SQL and Power BI."],
        table_rows=[["Skill", "Level"], ["Python", "Advanced"], ["SQL", "Expert"]],
    )
    loaded = load_docx_bytes(data)
    assert loaded.file_type == "docx"
    assert "Data analyst skilled in SQL" in loaded.text
    assert "Python | Advanced" in loaded.text
    assert "SQL | Expert" in loaded.text


def test_txt_loader_encodings_empty_and_binary_rejection() -> None:
    utf8_bom = "SUMMARY\nPython developer.".encode("utf-8-sig")
    loaded = load_txt_bytes(utf8_bom)
    assert loaded.file_type == "txt"
    assert loaded.text.startswith("SUMMARY")

    latin = "Café engineer — résumé".encode("cp1252")
    loaded_fallback = load_txt_bytes(latin)
    assert "cp1252" in " ".join(loaded_fallback.warnings)

    with pytest.raises(EmptyDocumentError):
        load_txt_bytes(b"   \n\t  ")

    with pytest.raises(CorruptedDocumentError):
        load_txt_bytes(b"abc\x00def")


def test_clean_resume_text_normalizes_unicode_bullets_and_dehyphenation() -> None:
    raw = (
        "\ufeff•\u00a0Built scalable micro-\nservices using \u201cPython\u201d \u2014 2021–2024.\n\n\n\n"
        "▪   Improved API latency by 30%."
    )
    cleaned = clean_resume_text(raw)
    assert "\ufeff" not in cleaned
    assert "\u00a0" not in cleaned
    assert "microservices" in cleaned
    assert '"Python"' in cleaned
    assert "2021-2024" in cleaned
    assert cleaned.startswith("- Built scalable")
    assert "\n\n\n" not in cleaned


def test_section_detection_unusual_headings_and_zero_data_loss() -> None:
    assert detect_section_heading("1. Technical Skills:") == "skills"
    assert detect_section_heading("II. WORK EXPERIENCE") == "experience"
    assert detect_section_heading("**Projects**") == "projects"
    assert detect_section_heading("--- EDUCATION ---") == "education"
    assert detect_section_heading("Skills & Technologies") == "skills"
    assert detect_section_heading("Built REST APIs in FastAPI") is None

    text = (
        "Candidate Intro Line\n"
        "1. Technical Skills:\nPython, SQL\n"
        "--- EDUCATION ---\nB.Tech CS\n"
        "Custom Unclassified Note\n"
        "**Projects**\nResume Matcher App"
    )
    sections, warnings = segment_sections(text)
    assert warnings == []
    assert sections["header"] == "Candidate Intro Line"
    assert "Python, SQL" in sections["skills"]
    assert "B.Tech CS" in sections["education"]
    assert "Custom Unclassified Note" in sections["education"]
    assert "Resume Matcher App" in sections["projects"]


def test_section_detection_preserves_all_text_when_no_headings_exist() -> None:
    unstructured = "Experienced developer specializing in Python, Docker, and cloud deployments."
    sections, warnings = segment_sections(unstructured)
    assert list(sections.keys()) == ["full_text"]
    assert sections["full_text"] == unstructured
    assert any("full_text" in w for w in warnings)


def test_section_detection_concatenates_duplicate_sections() -> None:
    text = "PROJECTS\nProject One\n\nACADEMIC PROJECTS\nProject Two"
    sections, _ = segment_sections(text)
    assert "Project One" in sections["projects"]
    assert "Project Two" in sections["projects"]
