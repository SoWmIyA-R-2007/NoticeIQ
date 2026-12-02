"""
Unit tests for `notice_processor.py` covering valid PDF, pasted text, empty input,
corrupted PDF, password-protected PDF, scanned PDF, and size/length validation.
"""

import sys
from pathlib import Path

import pymupdf
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from notice_processor import (
    NoticeProcessingError,
    SAMPLE_ACADEMIC_NOTICE,
    process_direct_text,
    process_pdf_bytes,
)


def _create_text_pdf_bytes(pages_text: list[str]) -> bytes:
    doc = pymupdf.open()
    for content in pages_text:
        page = doc.new_page()
        page.insert_text((72, 72), content)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _create_encrypted_pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes(
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner123",
        user_pw="user123",
    )
    doc.close()
    return pdf_bytes


def _create_scanned_blank_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    doc.new_page()  # page with no extractable text
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_valid_multipage_pdf_preserves_pages():
    pdf_bytes = _create_text_pdf_bytes([
        "Page one: AI Workshop on December 15, 2026.",
        "Page two: Venue is Main Auditorium. Bring your laptop.",
    ])
    processed = process_pdf_bytes(pdf_bytes, filename="workshop.pdf")
    assert processed.source_type == "pdf"
    assert processed.total_pages == 2
    assert len(processed.pages) == 2
    assert processed.pages[0].page_number == 1
    assert processed.pages[1].page_number == 2
    assert "[Page 1]" in processed.cleaned_text
    assert "[Page 2]" in processed.cleaned_text
    assert processed.is_empty is False
    assert processed.is_scanned is False


def test_pasted_notice_text_processing():
    processed = process_direct_text(SAMPLE_ACADEMIC_NOTICE)
    assert processed.source_type == "text"
    assert processed.total_pages == 1
    assert "December 15 and 16, 2026" in processed.cleaned_text


def test_empty_and_short_text_rejected():
    with pytest.raises(NoticeProcessingError) as exc1:
        process_direct_text("   \n  ")
    assert exc1.value.code == "empty_input"

    with pytest.raises(NoticeProcessingError) as exc2:
        process_direct_text("Too short")
    assert exc2.value.code == "input_too_short"


def test_empty_and_oversized_pdf_rejected():
    with pytest.raises(NoticeProcessingError) as exc_empty:
        process_pdf_bytes(b"", filename="empty.pdf")
    assert exc_empty.value.code == "empty_file"

    with pytest.raises(NoticeProcessingError) as exc_big:
        process_pdf_bytes(b"1234567890", filename="big.pdf", max_size_bytes=5)
    assert exc_big.value.code == "file_too_large"


def test_corrupted_pdf_rejected():
    with pytest.raises(NoticeProcessingError) as exc:
        process_pdf_bytes(b"%PDF-corrupted-garbage-bytes", filename="broken.pdf")
    assert exc.value.code == "corrupted_pdf"


def test_password_protected_pdf_rejected():
    locked_bytes = _create_encrypted_pdf_bytes("Confidential exam schedule")
    with pytest.raises(NoticeProcessingError) as exc:
        process_pdf_bytes(locked_bytes, filename="locked.pdf")
    assert exc.value.code == "password_protected"


def test_scanned_pdf_detected_with_ocr_message():
    scanned_bytes = _create_scanned_blank_pdf_bytes()
    with pytest.raises(NoticeProcessingError) as exc:
        process_pdf_bytes(scanned_bytes, filename="scanned.pdf")
    assert exc.value.code == "scanned_pdf"
    assert "ocr is not supported" in exc.value.message.lower()

