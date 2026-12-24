"""Integration tests for end-to-end Phase 2 parsing pipeline."""

from __future__ import annotations

import io
from pathlib import Path

import docx
import fitz

from resume_matcher.parsers import parse_resume_bytes, parse_resume_file
from resume_matcher.schemas import ParsedResume

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_RESUMES_DIR = PROJECT_ROOT / "data" / "samples" / "resumes"


def test_parse_all_8_synthetic_sample_resumes() -> None:
    files = sorted(SAMPLE_RESUMES_DIR.glob("*.txt"))
    assert len(files) == 8

    for path in files:
        parsed = parse_resume_file(path)
        assert isinstance(parsed, ParsedResume)
        assert parsed.file_type == "txt"
        assert parsed.page_count == 1
        assert parsed.pii_redacted is True
        assert parsed.word_count >= 100
        assert len(parsed.sections) >= 2
        assert parsed.clean_text != ""
        assert parsed.redacted_text != ""


def test_sample_08_fictional_pii_is_redacted_and_not_in_warnings() -> None:
    sample_08 = SAMPLE_RESUMES_DIR / "08_marketing_mismatch_with_fictional_pii.txt"
    parsed = parse_resume_file(sample_08)

    fictional_secrets = [
        "Jordan Taylor",
        "jordan.taylor@example.com",
        "+1-555-0199",
        "123 Example Street",
        "linkedin.example.com/in/jordan-taylor-demo",
        "portfolio.example.com/jordan-taylor",
        "01/01/1995",
    ]
    warnings_joined = " ".join(parsed.parse_warnings)
    for secret in fictional_secrets:
        assert secret not in parsed.redacted_text
        assert secret not in warnings_joined

    assert parsed.pii_redacted is True
    assert "[EMAIL]" in parsed.redacted_text
    assert "[PHONE]" in parsed.redacted_text
    assert "[PROFILE_URL]" in parsed.redacted_text
    assert "[ADDRESS]" in parsed.redacted_text
    assert "[DOB_REDACTED]" in parsed.redacted_text


def test_parse_resume_bytes_pdf_and_docx_round_trip() -> None:
    # PDF round-trip
    pdf_doc = fitz.open()
    page = pdf_doc.new_page()
    page.insert_text(
        (72, 72),
        "SUMMARY\nSenior Python Engineer\n\nSKILLS\nPython, FastAPI, Docker, SQL, Git\n\n"
        "EXPERIENCE\nBackend Engineer building APIs, pipelines, and automated tests for 4 years.",
    )
    pdf_bytes = pdf_doc.tobytes()
    pdf_doc.close()

    parsed_pdf = parse_resume_bytes(pdf_bytes, "../../folder/demo_resume.pdf")
    assert parsed_pdf.source_filename == "demo_resume.pdf"
    assert parsed_pdf.file_type == "pdf"
    assert parsed_pdf.pii_redacted is True
    assert "skills" in parsed_pdf.sections

    # DOCX round-trip
    docx_doc = docx.Document()
    docx_doc.add_paragraph("SUMMARY")
    docx_doc.add_paragraph("Email: test.user@example.com | Phone: +91 98765 43210")
    docx_doc.add_paragraph("SKILLS")
    docx_doc.add_paragraph("Python, PostgreSQL, pytest")
    buf = io.BytesIO()
    docx_doc.save(buf)

    parsed_docx = parse_resume_bytes(buf.getvalue(), "candidate.docx")
    assert parsed_docx.file_type == "docx"
    assert parsed_docx.pii_redacted is True
    assert "test.user@example.com" not in parsed_docx.redacted_text
    assert "+91 98765 43210" not in parsed_docx.redacted_text
    assert "skills" in parsed_docx.sections
