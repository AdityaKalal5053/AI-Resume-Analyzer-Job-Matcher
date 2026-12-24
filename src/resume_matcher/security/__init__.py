"""PII redaction, upload hygiene, and prompt/input sanitization modules."""

from resume_matcher.security.pii import (
    RedactionResult,
    detect_pii_counts,
    redact_pii,
    sanitize_for_external_llm,
)
from resume_matcher.security.validation import (
    CorruptedDocumentError,
    EmptyDocumentError,
    EncryptedDocumentError,
    FileTooLargeError,
    PageLimitExceededError,
    ResumeValidationError,
    UnsupportedFileTypeError,
    sanitize_filename,
    validate_docx_zip_safety,
    validate_upload_bytes,
)

__all__ = [
    "CorruptedDocumentError",
    "EmptyDocumentError",
    "EncryptedDocumentError",
    "FileTooLargeError",
    "PageLimitExceededError",
    "RedactionResult",
    "ResumeValidationError",
    "UnsupportedFileTypeError",
    "detect_pii_counts",
    "redact_pii",
    "sanitize_filename",
    "sanitize_for_external_llm",
    "validate_docx_zip_safety",
    "validate_upload_bytes",
]
