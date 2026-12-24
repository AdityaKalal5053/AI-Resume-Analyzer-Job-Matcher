"""End-to-end Phase 2 resume parsing pipeline returning schemas.ParsedResume.

Privacy & field semantics:
- raw_text: Exact in-memory text extracted from the uploaded file before cleaning
  or redaction. Kept in memory only; never written to disk or logs.
- clean_text: Unicode/whitespace/bullet-normalized version of raw_text used for
  local-only parsing, section detection, and Phase 3 NLP/ML feature extraction.
- redacted_text: PII-scrubbed version of clean_text safe for privacy-preserving
  display, export, and any optional Phase 5 external API call.
"""

from __future__ import annotations

from pathlib import Path

from resume_matcher.config import RuntimeSettings, get_runtime_settings
from resume_matcher.parsers.cleaning import clean_resume_text
from resume_matcher.parsers.loaders import (
    LoadedDocument,
    load_docx_bytes,
    load_pdf_bytes,
    load_txt_bytes,
)
from resume_matcher.parsers.sections import segment_sections
from resume_matcher.schemas import ParsedResume
from resume_matcher.security.pii import redact_pii
from resume_matcher.security.validation import (
    CorruptedDocumentError,
    UnsupportedFileTypeError,
    validate_upload_bytes,
)


def _load_by_extension(data: bytes, ext: str, max_pages: int) -> LoadedDocument:
    if ext == ".pdf":
        return load_pdf_bytes(data, max_pages=max_pages)
    if ext == ".docx":
        return load_docx_bytes(data)
    if ext == ".txt":
        return load_txt_bytes(data)
    raise UnsupportedFileTypeError(f"Unsupported file extension: {ext!r}")


def parse_resume_bytes(
    data: bytes,
    filename: str,
    settings: RuntimeSettings | None = None,
) -> ParsedResume:
    """Validate, load, clean, segment, and PII-redact an in-memory resume."""
    runtime = settings if settings is not None else get_runtime_settings()
    safe_name, ext = validate_upload_bytes(
        data=data,
        filename=filename,
        max_upload_mb=runtime.max_upload_mb,
    )

    loaded = _load_by_extension(bytes(data), ext, max_pages=runtime.max_pages)
    raw_text = loaded.text
    clean_text = clean_resume_text(raw_text)
    if not clean_text:
        raise CorruptedDocumentError("Resume text became empty after normalization.")

    sections, section_warnings = segment_sections(clean_text)
    redaction = redact_pii(clean_text)

    warnings = list(loaded.warnings) + list(section_warnings)
    if redaction.total_replacements > 0:
        summary = ", ".join(f"{k}:{v}" for k, v in redaction.counts_by_type.items())
        warnings.append(f"PII redacted ({redaction.total_replacements} replacements: {summary}).")

    return ParsedResume(
        source_filename=safe_name,
        file_type=loaded.file_type,
        page_count=loaded.page_count,
        raw_text=raw_text,
        clean_text=clean_text,
        redacted_text=redaction.redacted_text,
        sections=sections,
        word_count=len(clean_text.split()),
        parse_warnings=warnings,
        pii_redacted=True,
    )


def parse_resume_file(
    path: Path | str,
    settings: RuntimeSettings | None = None,
) -> ParsedResume:
    """Read a local resume file into memory and run the Phase 2 parsing pipeline."""
    target = Path(path)
    if not target.exists() or not target.is_file():
        raise FileNotFoundError(f"Resume file not found: {target.name}")
    return parse_resume_bytes(
        data=target.read_bytes(),
        filename=target.name,
        settings=settings,
    )
