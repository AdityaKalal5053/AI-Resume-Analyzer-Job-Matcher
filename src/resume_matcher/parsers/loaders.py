"""In-memory loaders for PDF, DOCX, and TXT resume files.

Never writes uploaded content to disk or includes document contents in exceptions.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field

import docx
import fitz
from docx.document import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from resume_matcher.security.validation import (
    DEFAULT_MAX_DOCX_UNCOMPRESSED_BYTES,
    CorruptedDocumentError,
    EmptyDocumentError,
    EncryptedDocumentError,
    PageLimitExceededError,
    validate_docx_zip_safety,
)

LOW_TEXT_WORD_THRESHOLD = 30


@dataclass(frozen=True)
class LoadedDocument:
    """Result of extracting raw text from an in-memory resume file."""

    text: str = field(repr=False)
    page_count: int = 0
    file_type: str = ""
    warnings: list[str] = field(default_factory=list)


def load_pdf_bytes(data: bytes, max_pages: int = 15) -> LoadedDocument:
    """Extract selectable text from an in-memory PDF using PyMuPDF."""
    warnings: list[str] = []
    doc: fitz.Document | None = None
    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise CorruptedDocumentError("Uploaded .pdf file is corrupted or unreadable.") from exc

    try:
        if doc.needs_pass or doc.is_encrypted:
            raise EncryptedDocumentError(
                "Uploaded .pdf file is password-protected or encrypted."
            )

        page_count = int(doc.page_count)
        if page_count == 0:
            raise EmptyDocumentError("Uploaded .pdf file contains zero pages.")
        if page_count > max_pages:
            raise PageLimitExceededError(
                f"Uploaded .pdf has {page_count} pages, exceeding the limit of {max_pages}."
            )

        page_texts: list[str] = []
        has_images = False
        for page in doc:
            page_texts.append(page.get_text("text", sort=True) or "")
            if not has_images and page.get_images(full=False):
                has_images = True

        full_text = "\n\n".join(t.strip() for t in page_texts if t.strip())
        word_count = len(full_text.split())

        if word_count == 0 and not has_images:
            raise EmptyDocumentError("Uploaded .pdf file contains no extractable text.")
        if word_count < LOW_TEXT_WORD_THRESHOLD:
            warnings.append(
                "PDF contains very little selectable text (possibly a scanned image). "
                "OCR is outside MVP scope."
            )

        return LoadedDocument(
            text=full_text,
            page_count=page_count,
            file_type="pdf",
            warnings=warnings,
        )
    finally:
        if doc is not None:
            doc.close()


def _iter_docx_blocks(document: DocxDocument):
    """Yield Paragraph and Table objects in true document body order."""
    body = document.element.body
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, document)
        elif isinstance(child, CT_Tbl):
            yield Table(child, document)


def load_docx_bytes(
    data: bytes,
    max_uncompressed_bytes: int = DEFAULT_MAX_DOCX_UNCOMPRESSED_BYTES,
) -> LoadedDocument:
    """Extract paragraph and table text in order from an in-memory DOCX file."""
    validate_docx_zip_safety(data, max_uncompressed_bytes=max_uncompressed_bytes)
    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:
        raise CorruptedDocumentError("Uploaded .docx file could not be parsed.") from exc

    lines: list[str] = []
    for block in _iter_docx_blocks(document):
        if isinstance(block, Paragraph):
            txt = block.text.strip()
            if txt:
                lines.append(txt)
        elif isinstance(block, Table):
            for row in block.rows:
                seen_tc: set[int] = set()
                row_parts: list[str] = []
                for cell in row.cells:
                    tc_id = id(cell._tc)
                    if tc_id in seen_tc:
                        continue
                    seen_tc.add(tc_id)
                    cell_text = " ".join(
                        p.text.strip() for p in cell.paragraphs if p.text.strip()
                    )
                    if cell_text:
                        row_parts.append(cell_text)
                if row_parts:
                    lines.append(" | ".join(row_parts))

    full_text = "\n".join(lines).strip()
    if not full_text:
        raise EmptyDocumentError("Uploaded .docx file contains no extractable text.")

    return LoadedDocument(
        text=full_text,
        page_count=1,
        file_type="docx",
        warnings=[],
    )


def load_txt_bytes(data: bytes) -> LoadedDocument:
    """Decode an in-memory TXT resume using UTF-8 with safe fallback encodings."""
    if b"\x00" in data:
        raise CorruptedDocumentError("Uploaded .txt file appears to contain binary null bytes.")

    warnings: list[str] = []
    text: str | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = data.decode(encoding)
            if encoding in ("cp1252", "latin-1"):
                warnings.append(f"TXT file was not valid UTF-8; decoded using {encoding} fallback.")
            break
        except UnicodeDecodeError:
            continue

    if text is None or not text.strip():
        raise EmptyDocumentError("Uploaded .txt file contains no readable text.")

    return LoadedDocument(
        text=text,
        page_count=1,
        file_type="txt",
        warnings=warnings,
    )
