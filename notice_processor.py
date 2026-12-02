"""
Multi-Format Notice Processor for NoticeIQ.

Handles PDF upload validation & page-preserved extraction via PyMuPDF (`pymupdf`)
as well as direct pasted text validation and cleaning.
Detects empty documents, corrupted PDFs, password-protected PDFs, and
scanned PDFs with no extractable text.
"""

from __future__ import annotations

import re
from typing import List, Optional

import pymupdf

from schemas import PageContent, ProcessedNotice

MAX_PDF_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB limit
MAX_TEXT_CHARS = 50_000
MIN_NOTICE_CHARS = 20

SAMPLE_ACADEMIC_NOTICE = (
    "The Department of Information Technology is organizing a two-day AI and Machine Learning "
    "workshop on December 15 and 16, 2026. Second-year and third-year students are eligible. "
    "Interested participants must register before December 10, 2026. "
    "Participants must bring their laptops. The venue will be announced later."
)


class NoticeProcessingError(ValueError):
    """Raised when an uploaded PDF or text input fails validation or extraction."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def clean_notice_text(raw_text: str) -> str:
    """
    Normalize line endings and excessive spacing without silently dropping notice content.
    """
    if not raw_text:
        return ""
    # Remove null bytes and non-printable control characters except tab/newline
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", raw_text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse runs of spaces/tabs per line while preserving paragraph structure
    cleaned_lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    # Collapse 3+ consecutive blank lines down to 2
    joined = "\n".join(cleaned_lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def process_pdf_bytes(
    file_bytes: bytes,
    filename: str = "notice.pdf",
    max_size_bytes: int = MAX_PDF_SIZE_BYTES,
) -> ProcessedNotice:
    """
    Validate and extract page-numbered text from PDF bytes using PyMuPDF.

    Raises:
        NoticeProcessingError: For empty files, oversized files, corrupted PDFs,
            password-protected PDFs, or scanned PDFs with no extractable text.
    """
    if not file_bytes:
        raise NoticeProcessingError("empty_file", "The uploaded PDF file is empty (0 bytes).")

    if len(file_bytes) > max_size_bytes:
        limit_mb = max_size_bytes / (1024 * 1024)
        actual_mb = len(file_bytes) / (1024 * 1024)
        raise NoticeProcessingError(
            "file_too_large",
            f"PDF size ({actual_mb:.2f} MB) exceeds the maximum allowed limit of {limit_mb:.0f} MB.",
        )

    try:
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise NoticeProcessingError(
            "corrupted_pdf",
            f"Could not open '{filename}' as a valid PDF document. The file may be corrupted.",
        ) from exc

    try:
        if getattr(doc, "needs_pass", False) or getattr(doc, "is_encrypted", False):
            raise NoticeProcessingError(
                "password_protected",
                f"'{filename}' is password-protected/encrypted. Please upload an unlocked PDF or paste the text directly.",
            )

        total_pages = len(doc)
        if total_pages == 0:
            raise NoticeProcessingError(
                "empty_document",
                f"'{filename}' contains zero pages.",
            )

        pages: List[PageContent] = []
        image_count = 0
        for idx, page in enumerate(doc):
            raw_page_text = page.get_text("text") or ""
            cleaned_page = clean_notice_text(raw_page_text)
            if not cleaned_page:
                try:
                    image_count += len(page.get_images(full=False))
                except Exception:
                    pass
            pages.append(
                PageContent(
                    page_number=idx + 1,
                    text=cleaned_page,
                    char_count=len(cleaned_page),
                )
            )
    finally:
        doc.close()

    non_empty_pages = [p for p in pages if p.text.strip()]
    combined_text = "\n\n".join(
        f"[Page {p.page_number}]\n{p.text}" for p in non_empty_pages
    ).strip()

    if not non_empty_pages:
        if image_count > 0 or total_pages > 0:
            raise NoticeProcessingError(
                "scanned_pdf",
                (
                    f"No extractable text was found in '{filename}' ({total_pages} page(s)). "
                    "It appears to be a scanned or image-only PDF, and OCR is not supported in this initial prototype. "
                    "Please paste the notice text directly instead."
                ),
            )
        raise NoticeProcessingError(
            "empty_document",
            f"'{filename}' contains no readable text.",
        )

    warnings: List[str] = []
    if len(non_empty_pages) < total_pages:
        blank_nums = [str(p.page_number) for p in pages if not p.text.strip()]
        warnings.append(
            f"Page(s) {', '.join(blank_nums)} contained no extractable text (may be blank or scanned images)."
        )

    if len(combined_text) > MAX_TEXT_CHARS:
        raise NoticeProcessingError(
            "text_too_long",
            f"Extracted text ({len(combined_text):,} chars) exceeds the {MAX_TEXT_CHARS:,}-character prototype limit.",
        )

    return ProcessedNotice(
        source_type="pdf",
        filename=filename,
        file_size_bytes=len(file_bytes),
        total_pages=total_pages,
        pages=pages,
        cleaned_text=combined_text,
        char_count=len(combined_text),
        is_empty=False,
        is_scanned=False,
        warnings=warnings,
    )


def process_direct_text(
    raw_text: str,
    min_chars: int = MIN_NOTICE_CHARS,
    max_chars: int = MAX_TEXT_CHARS,
) -> ProcessedNotice:
    """
    Validate and normalize directly pasted notice text.
    """
    cleaned = clean_notice_text(raw_text or "")
    if not cleaned:
        raise NoticeProcessingError("empty_input", "Notice text is empty. Please paste an announcement or upload a PDF.")

    if len(cleaned) < min_chars:
        raise NoticeProcessingError(
            "input_too_short",
            f"Notice text is too short ({len(cleaned)} characters). Please provide at least {min_chars} characters of notice content.",
        )

    if len(cleaned) > max_chars:
        raise NoticeProcessingError(
            "text_too_long",
            f"Notice text ({len(cleaned):,} characters) exceeds the {max_chars:,}-character limit.",
        )

    page = PageContent(page_number=1, text=cleaned, char_count=len(cleaned))
    return ProcessedNotice(
        source_type="text",
        filename=None,
        file_size_bytes=len(cleaned.encode("utf-8")),
        total_pages=1,
        pages=[page],
        cleaned_text=cleaned,
        char_count=len(cleaned),
        is_empty=False,
        is_scanned=False,
        warnings=[],
    )

