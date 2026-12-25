"""Unit tests for Phase 2 upload validation, zip-bomb defense, and PII security."""

from __future__ import annotations

import io
import zipfile

import pytest

from resume_matcher.security import (
    CorruptedDocumentError,
    EmptyDocumentError,
    FileTooLargeError,
    UnsupportedFileTypeError,
    detect_pii_counts,
    redact_pii,
    sanitize_filename,
    sanitize_for_external_llm,
    validate_docx_zip_safety,
    validate_upload_bytes,
)


@pytest.mark.parametrize(
    "phone",
    [
        "+91 98765 43210",
        "+91-9876543210",
        "+919876543210",
        "91 9876543210",
        "91-98765-43210",
        "09876543210",
        "0 98765 43210",
        "9876543210",
        "+1-555-0199",
        "+1 (555) 123-4567",
        "(555) 123-4567",
        "555-123-4567",
        "555.123.4567",
        "+44 20 7946 0958",
    ],
)
def test_redact_pii_supports_indian_us_and_international_phones(phone: str) -> None:
    text = f"Call me at {phone} regarding the role."
    result = redact_pii(text)
    assert phone not in result.redacted_text
    assert "[PHONE]" in result.redacted_text
    assert result.counts_by_type.get("phone") == 1


def test_redact_pii_avoids_false_positives_on_dates_years_and_numbers() -> None:
    text = (
        "Worked 2020-2024 and 1998 - 2002. Released on 01/01/2024 and 2024-05-12. "
        "Improved latency by 99.5%, handled 1200000 records, budget ₹1200000, "
        "team of 15, sprint 100-200, PIN 560001, salary 50000."
    )
    result = redact_pii(text)
    assert result.total_replacements == 0
    assert result.redacted_text == text
    assert result.counts_by_type == {}


def test_redact_pii_ordering_profile_urls_before_generic_urls() -> None:
    text = (
        "LinkedIn: https://linkedin.com/in/alex-demo\n"
        "GitHub: github.com/alex-demo\n"
        "Portfolio: https://portfolio.example.com/alex\n"
        "Website: https://example.org/projects."
    )
    result = redact_pii(text)
    assert "linkedin.com/in/alex-demo" not in result.redacted_text
    assert "github.com/alex-demo" not in result.redacted_text
    assert "portfolio.example.com/alex" not in result.redacted_text
    assert "https://example.org/projects" not in result.redacted_text
    assert result.counts_by_type.get("profile_url") == 3
    assert result.counts_by_type.get("url") == 1
    assert "[URL]." in result.redacted_text


def test_redact_pii_idempotency_and_no_raw_pii_in_repr() -> None:
    secret_email = "private.person@example.com"
    secret_phone = "+91 98765 43210"
    secret_name = "Alex Morgan"
    raw = (
        f"Name: {secret_name}\n"
        f"Email: {secret_email}\n"
        f"Phone: {secret_phone}\n"
        "Address: 42 Sample Road, Apt 3A\n"
        "DOB: 15/08/1996\n"
        "SSN: 123-45-6789\n"
    )
    first = redact_pii(raw)
    assert first.total_replacements == 6
    for secret in (secret_email, secret_phone, secret_name, "42 Sample Road", "15/08/1996", "123-45-6789"):
        assert secret not in first.redacted_text
        assert secret not in repr(first)

    second = redact_pii(first.redacted_text)
    assert second.redacted_text == first.redacted_text
    assert second.total_replacements == 0
    assert detect_pii_counts(first.redacted_text) == {}


def test_sanitize_for_external_llm_strips_controls_redacts_and_truncates() -> None:
    dirty = "Name: Jordan Demo\x00\x07\nEmail: jordan@example.com\n" + ("python " * 100)
    sanitized = sanitize_for_external_llm(dirty, max_chars=80)
    assert "\x00" not in sanitized
    assert "\x07" not in sanitized
    assert "jordan@example.com" not in sanitized
    assert "Jordan Demo" not in sanitized
    assert len(sanitized) <= 80


@pytest.mark.parametrize(
    ("raw_name", "expected_contains_not"),
    [
        ("../../etc/passwd.txt", ".."),
        (r"C:\Windows\System32\..\evil.pdf", "\\"),
        ("resume\x00.pdf", "\x00"),
        ("../../../", ".."),
    ],
)
def test_sanitize_filename_blocks_traversal_and_control_chars(
    raw_name: str, expected_contains_not: str
) -> None:
    safe = sanitize_filename(raw_name)
    assert expected_contains_not not in safe
    assert "/" not in safe
    assert len(safe) > 0


def test_validate_upload_bytes_rejects_bad_type_empty_oversize_and_fake_magic() -> None:
    with pytest.raises(UnsupportedFileTypeError):
        validate_upload_bytes(b"abc", "malware.exe")

    with pytest.raises(EmptyDocumentError):
        validate_upload_bytes(b"", "empty.txt")

    with pytest.raises(FileTooLargeError):
        validate_upload_bytes(b"a" * (6 * 1024 * 1024), "huge.txt", max_upload_mb=5)

    with pytest.raises(CorruptedDocumentError):
        validate_upload_bytes(b"not a real pdf SECRET_TEXT", "fake.pdf")

    with pytest.raises(CorruptedDocumentError):
        validate_upload_bytes(b"hello\x00world", "binary.txt")


def test_validate_upload_error_never_echoes_document_contents() -> None:
    secret_payload = b"CONFIDENTIAL_RESUME_CONTENT_XYZ"
    with pytest.raises(CorruptedDocumentError) as exc_info:
        validate_upload_bytes(secret_payload, "fake.pdf")
    assert "CONFIDENTIAL_RESUME_CONTENT_XYZ" not in str(exc_info.value)


def test_validate_docx_zip_malformed_and_uncompressed_size_limit() -> None:
    # Random bytes claiming to be .docx
    with pytest.raises(CorruptedDocumentError):
        validate_upload_bytes(b"NOT_A_ZIP_DATA", "broken.docx")

    # Valid ZIP missing required OOXML entries
    buf_missing = io.BytesIO()
    with zipfile.ZipFile(buf_missing, "w") as zf:
        zf.writestr("hello.txt", "world")
    with pytest.raises(CorruptedDocumentError):
        validate_upload_bytes(buf_missing.getvalue(), "missing_xml.docx")

    # Valid OOXML zip exceeding uncompressed size cap (simulated zip-bomb)
    buf_bomb = io.BytesIO()
    with zipfile.ZipFile(buf_bomb, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
        zf.writestr("word/document.xml", "A" * 200_000)
    with pytest.raises(FileTooLargeError):
        validate_docx_zip_safety(buf_bomb.getvalue(), max_uncompressed_bytes=50_000)

    # Valid OOXML zip exceeding entry-count limit
    buf_entries = io.BytesIO()
    with zipfile.ZipFile(buf_entries, "w") as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
        zf.writestr("word/document.xml", "<w:document/>")
        for i in range(10):
            zf.writestr(f"word/extra_{i}.xml", "<x/>")
    with pytest.raises(FileTooLargeError, match="too many entries"):
        validate_docx_zip_safety(buf_entries.getvalue(), max_entries=5)
