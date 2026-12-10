"""Unit tests for document extraction, text cleaning, and chunking."""

import pytest

from app.core.exceptions import DocumentExtractionError
from app.ingestion.chunker import chunk_document
from app.ingestion.cleaner import clean_text
from app.ingestion.extractors import ExtractedDocument, ExtractedSegment, extract_document
from app.schemas.documents import FileType
from tests.conftest import make_docx_bytes, make_pdf_bytes, make_scanned_pdf_bytes


def test_clean_text_normalizes_and_removes_control_chars() -> None:
    raw = "Hello\x00   World\r\n\r\n\r\nLine\t\t2   \n"
    cleaned = clean_text(raw)
    assert cleaned == "Hello World\n\nLine 2"


def test_extract_pdf_preserves_pages_and_strips_repeated_headers() -> None:
    pages = [
        "CONFIDENTIAL HEADER\nPage one content discusses architecture.",
        "CONFIDENTIAL HEADER\nPage two content covers Qdrant indexing.",
        "CONFIDENTIAL HEADER\nPage three content explains citations.",
    ]
    extracted = extract_document(make_pdf_bytes(pages), FileType.PDF)
    assert extracted.page_count == 3
    assert len(extracted.segments) == 3
    assert [seg.page_number for seg in extracted.segments] == [1, 2, 3]
    for seg in extracted.segments:
        assert "CONFIDENTIAL HEADER" not in seg.text


def test_extract_scanned_pdf_raises_explicit_error() -> None:
    scanned = make_scanned_pdf_bytes()
    with pytest.raises(DocumentExtractionError) as exc_info:
        extract_document(scanned, FileType.PDF)
    assert exc_info.value.code == "SCANNED_PDF_UNSUPPORTED"


def test_extract_corrupted_pdf_raises_error() -> None:
    with pytest.raises(DocumentExtractionError) as exc_info:
        extract_document(b"%PDF-1.4\nnot-valid-pdf-objects", FileType.PDF)
    assert exc_info.value.code == "CORRUPTED_DOCUMENT"


def test_extract_docx_preserves_sections_and_tables() -> None:
    docx_bytes = make_docx_bytes(
        sections=[("Retention Policy", "Logs are retained for 365 days.")],
        table_rows=[["Tier", "Quota"], ["Free", "1 GB"], ["Enterprise", "500 GB"]],
    )
    extracted = extract_document(docx_bytes, FileType.DOCX)
    assert len(extracted.segments) >= 1
    combined = "\n".join(seg.text for seg in extracted.segments)
    assert "365 days" in combined
    assert "Enterprise | 500 GB" in combined
    assert extracted.segments[0].section_title == "Retention Policy"


def test_extract_corrupted_docx_and_bad_txt_encoding() -> None:
    with pytest.raises(DocumentExtractionError) as docx_err:
        extract_document(b"PK\x03\x04corruptzip", FileType.DOCX)
    assert docx_err.value.code == "CORRUPTED_DOCUMENT"

    with pytest.raises(DocumentExtractionError) as txt_err:
        extract_document(b"\xff\xfe\xfa\xfb", FileType.TXT)
    assert txt_err.value.code == "UNSUPPORTED_ENCODING"

    with pytest.raises(DocumentExtractionError) as empty_err:
        extract_document(b"   \n\t  ", FileType.TXT)
    assert empty_err.value.code == "EMPTY_DOCUMENT"


def test_chunk_document_respects_boundaries_overlap_and_metadata() -> None:
    text = ("Sentence one explains architecture. " * 20).strip()
    extracted = ExtractedDocument(
        segments=[ExtractedSegment(text=text, page_number=4, section_title="Design")],
        page_count=4,
    )
    chunks = chunk_document(extracted, chunk_size_chars=250, chunk_overlap_chars=40)
    assert len(chunks) > 2
    for idx, chunk in enumerate(chunks):
        assert chunk.chunk_index == idx
        assert len(chunk.content) <= 250
        assert chunk.page_number == 4
        assert chunk.section_title == "Design"
        assert len(chunk.content_hash) == 64
