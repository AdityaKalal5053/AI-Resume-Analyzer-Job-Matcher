"""Upload hygiene, filename sanitization, and binary signature validation.

All checks operate strictly in memory without writing uploaded content to disk
or echoing document text inside exception messages.
"""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

from resume_matcher.config import ALLOWED_UPLOAD_EXTENSIONS

DEFAULT_MAX_DOCX_UNCOMPRESSED_BYTES = 25 * 1024 * 1024  # 25 MB zip-bomb guard
DEFAULT_MAX_DOCX_ENTRIES = 500  # guard against huge empty-entry ZIP archives
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_UNSAFE_FILENAME_CHARS_RE = re.compile(r"[^A-Za-z0-9._\- ()]")
_PDF_MAGIC = b"%PDF-"
_ZIP_MAGICS = (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")


class ResumeValidationError(ValueError):
    """Base exception for safe, content-free resume validation failures."""


class UnsupportedFileTypeError(ResumeValidationError):
    """Raised when the uploaded file extension or content type is not allowed."""


class FileTooLargeError(ResumeValidationError):
    """Raised when an uploaded file exceeds configured byte or ZIP size limits."""


class EmptyDocumentError(ResumeValidationError):
    """Raised when an uploaded file contains zero bytes or no readable content."""


class CorruptedDocumentError(ResumeValidationError):
    """Raised when a PDF, DOCX, or TXT payload cannot be parsed safely."""


class EncryptedDocumentError(ResumeValidationError):
    """Raised when a PDF document is password-protected or encrypted."""


class PageLimitExceededError(ResumeValidationError):
    """Raised when a PDF exceeds the configured maximum page limit."""


def sanitize_filename(raw_name: str, max_length: int = 120) -> str:
    """Return a safe basename without path traversal, null bytes, or control chars."""
    if not isinstance(raw_name, str):
        return "resume"
    cleaned = _CONTROL_CHARS_RE.sub("", raw_name).replace("\\", "/")
    # Strip any directory components (handles POSIX and Windows paths)
    base = cleaned.rsplit("/", maxsplit=1)[-1]
    # Remove explicit traversal tokens
    while ".." in base:
        base = base.replace("..", "")
    base = _UNSAFE_FILENAME_CHARS_RE.sub("_", base).strip(" ._")
    if not base:
        return "resume"
    if len(base) > max_length:
        stem = Path(base).stem[: max(1, max_length - 10)]
        suffix = Path(base).suffix[:10]
        base = f"{stem}{suffix}"
    return base


def validate_docx_zip_safety(
    data: bytes,
    max_uncompressed_bytes: int = DEFAULT_MAX_DOCX_UNCOMPRESSED_BYTES,
    max_entries: int = DEFAULT_MAX_DOCX_ENTRIES,
) -> None:
    """Verify DOCX bytes form a safe, bounded ZIP archive with required OOXML marker."""
    if not data.startswith(_ZIP_MAGICS):
        raise CorruptedDocumentError("Uploaded .docx file does not have a valid ZIP signature.")
    try:
        with zipfile.ZipFile(io.BytesIO(data), mode="r") as zf:
            infos = zf.infolist()
            if not infos:
                raise CorruptedDocumentError("Uploaded .docx archive is empty.")
            if len(infos) > max_entries:
                raise FileTooLargeError(
                    "Uploaded .docx archive contains too many entries."
                )
            names = {info.filename for info in infos}
            if "[Content_Types].xml" not in names or "word/document.xml" not in names:
                raise CorruptedDocumentError(
                    "Uploaded .docx archive is missing required OOXML document entries."
                )
            total_uncompressed = 0
            for info in infos:
                if info.file_size < 0:
                    raise CorruptedDocumentError("Uploaded .docx archive contains invalid entry metadata.")
                total_uncompressed += info.file_size
                if total_uncompressed > max_uncompressed_bytes:
                    raise FileTooLargeError(
                        "Uploaded .docx uncompressed content exceeds the safety limit."
                    )
    except (zipfile.BadZipFile, zipfile.LargeZipFile, OSError, ValueError) as exc:
        if isinstance(exc, ResumeValidationError):
            raise
        raise CorruptedDocumentError("Uploaded .docx file is corrupted or unreadable.") from exc


def validate_upload_bytes(
    data: bytes,
    filename: str,
    max_upload_mb: int = 5,
    max_docx_uncompressed_bytes: int = DEFAULT_MAX_DOCX_UNCOMPRESSED_BYTES,
) -> tuple[str, str]:
    """Validate uploaded bytes and return (sanitized_filename, normalized_extension).

    Raises subclasses of ResumeValidationError with safe messages that never
    include document contents.
    """
    if not isinstance(data, bytes | bytearray):
        raise CorruptedDocumentError("Upload payload must be raw bytes.")

    raw_bytes = bytes(data)
    safe_name = sanitize_filename(filename)

    # Check extension against allowlist using raw filename suffix safely
    raw_cleaned = _CONTROL_CHARS_RE.sub("", filename or "").replace("\\", "/")
    raw_base = raw_cleaned.rsplit("/", maxsplit=1)[-1]
    ext = Path(raw_base).suffix.lower()

    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        allowed = ", ".join(ALLOWED_UPLOAD_EXTENSIONS)
        raise UnsupportedFileTypeError(
            f"Unsupported file type {ext or '(none)'!r}. Allowed types: {allowed}."
        )

    if len(raw_bytes) == 0:
        raise EmptyDocumentError("Uploaded file is empty (0 bytes).")

    max_bytes = max_upload_mb * 1024 * 1024
    if len(raw_bytes) > max_bytes:
        raise FileTooLargeError(
            f"Uploaded file exceeds the maximum allowed size of {max_upload_mb} MB."
        )

    if ext == ".pdf":
        # Allow minor leading whitespace before PDF header
        if not raw_bytes[:1024].lstrip().startswith(_PDF_MAGIC):
            raise CorruptedDocumentError("Uploaded .pdf file does not have a valid PDF signature.")
    elif ext == ".docx":
        validate_docx_zip_safety(raw_bytes, max_uncompressed_bytes=max_docx_uncompressed_bytes)
    elif ext == ".txt" and b"\x00" in raw_bytes:
        raise CorruptedDocumentError("Uploaded .txt file appears to contain binary null bytes.")

    return safe_name, ext
