"""Text cleaning, multi-format document extraction, and structure-aware chunking."""

import hashlib
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from io import BytesIO
from zipfile import BadZipFile

import docx
import pymupdf
from docx.opc.exceptions import PackageNotFoundError
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.exceptions import DocumentExtractionError
from app.schemas.documents import FileType

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")


def clean_text(raw_text: str) -> str:
    """Normalize Unicode, strip control bytes, and collapse excessive whitespace."""
    normalized = unicodedata.normalize("NFKC", raw_text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _CONTROL_CHARS_RE.sub("", normalized)

    lines = [_MULTI_SPACE_RE.sub(" ", line).rstrip() for line in normalized.split("\n")]
    joined = "\n".join(lines)
    joined = _MULTI_NEWLINE_RE.sub("\n\n", joined)
    return joined.strip()


@dataclass(frozen=True)
class ExtractedSegment:
    """Logical text unit preserving page number or heading section context."""

    text: str
    page_number: int | None = None
    section_title: str | None = None


@dataclass(frozen=True)
class ExtractedDocument:
    """Result of extracting structured text from a binary document."""

    segments: list[ExtractedSegment]
    page_count: int


@dataclass(frozen=True)
class TextChunk:
    """Chunk ready for embedding generation and vector database indexing."""

    chunk_index: int
    content: str
    page_number: int | None
    section_title: str | None
    char_start: int
    char_end: int
    content_hash: str


def _format_table_markdown(rows: Sequence[Sequence[str | None]]) -> str:
    """Convert extracted table rows into compact Markdown pipe lines."""
    cleaned_rows: list[list[str]] = []
    for row in rows:
        cells = [clean_text(cell or "").replace("\n", " ") for cell in row]
        if any(cells):
            cleaned_rows.append(cells)
    if not cleaned_rows:
        return ""

    col_count = max(len(r) for r in cleaned_rows)
    padded: list[list[str]] = [r + [""] * (col_count - len(r)) for r in cleaned_rows]
    lines: list[str] = [" | ".join(padded[0])]
    if len(padded) > 1:
        lines.append(" | ".join(["---"] * col_count))
        for row in padded[1:]:
            lines.append(" | ".join(row))
    return "\n".join(lines)


def _detect_repeated_headers_footers(
    pages_dicts: list[dict],
    page_heights: list[float],
) -> set[str]:
    """Identify short edge text lines repeated across >=60% of pages."""
    if len(pages_dicts) < 3:
        return set()

    edge_counts: Counter[str] = Counter()
    for page_dict, height in zip(pages_dicts, page_heights, strict=True):
        if height <= 0:
            continue
        seen_on_page: set[str] = set()
        top_cutoff = height * 0.11
        bottom_cutoff = height * 0.89
        for block in page_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                bbox = line.get("bbox", (0.0, 0.0, 0.0, 0.0))
                y0, y1 = float(bbox[1]), float(bbox[3])
                if y0 > top_cutoff and y1 < bottom_cutoff:
                    continue
                line_text = clean_text(
                    "".join(span.get("text", "") for span in line.get("spans", []))
                )
                if line_text and len(line_text) <= 120:
                    seen_on_page.add(line_text)
        for line_text in seen_on_page:
            edge_counts[line_text] += 1

    threshold = max(3, int(len(pages_dicts) * 0.6))
    return {text for text, count in edge_counts.items() if count >= threshold}


def _extract_pdf(content: bytes, max_pdf_pages: int) -> ExtractedDocument:
    """Extract per-page text and tables from digitally generated PDFs."""
    try:
        doc = pymupdf.open(stream=content, filetype="pdf")
    except Exception as exc:
        raise DocumentExtractionError(
            code="CORRUPTED_DOCUMENT",
            message="Unable to parse PDF file; the file appears corrupted.",
        ) from exc

    try:
        if doc.is_encrypted:
            raise DocumentExtractionError(
                code="ENCRYPTED_PDF_UNSUPPORTED",
                message="Password-protected or encrypted PDFs are not supported.",
            )
        if doc.page_count == 0:
            raise DocumentExtractionError(
                code="EMPTY_DOCUMENT",
                message="Uploaded PDF contains zero pages.",
            )
        if doc.page_count > max_pdf_pages:
            raise DocumentExtractionError(
                code="PDF_PAGE_LIMIT_EXCEEDED",
                message=f"PDF exceeds maximum supported page count ({max_pdf_pages}).",
            )

        pages_dicts: list[dict] = []
        page_heights: list[float] = []
        image_pages = 0
        raw_char_total = 0

        for page_idx in range(doc.page_count):
            page = doc.load_page(page_idx)
            page_heights.append(float(page.rect.height))
            pages_dicts.append(page.get_text("dict"))
            page_text = clean_text(page.get_text("text"))
            raw_char_total += len(page_text)
            if page.get_images(full=False):
                image_pages += 1

        if raw_char_total == 0 and image_pages == 0:
            raise DocumentExtractionError(
                code="EMPTY_DOCUMENT",
                message="Uploaded PDF contains no extractable text.",
            )

        avg_chars = raw_char_total / doc.page_count
        if avg_chars < 30 and image_pages > 0:
            raise DocumentExtractionError(
                code="SCANNED_PDF_UNSUPPORTED",
                message=(
                    "Uploaded PDF appears to be scanned or image-only. "
                    "OCR is not enabled in v1.0; please upload a text-selectable PDF."
                ),
            )

        boilerplate = _detect_repeated_headers_footers(pages_dicts, page_heights)
        segments: list[ExtractedSegment] = []

        for page_idx in range(doc.page_count):
            page = doc.load_page(page_idx)
            page_num = page_idx + 1
            text = clean_text(page.get_text("text"))
            if boilerplate and text:
                filtered_lines = [
                    line for line in text.split("\n") if line.strip() not in boilerplate
                ]
                text = "\n".join(filtered_lines).strip()

            table_chunks: list[str] = []
            try:
                tables = page.find_tables()
                for table in getattr(tables, "tables", []):
                    md_table = _format_table_markdown(table.extract())
                    if md_table:
                        table_chunks.append(md_table)
            except Exception:
                pass

            combined = text
            if table_chunks:
                tables_block = "\n\n".join(table_chunks)
                combined = f"{text}\n\n{tables_block}".strip() if text else tables_block

            if combined:
                segments.append(ExtractedSegment(text=combined, page_number=page_num))

        if not segments:
            raise DocumentExtractionError(
                code="EMPTY_DOCUMENT",
                message="Uploaded PDF contains no readable text after cleaning.",
            )

        return ExtractedDocument(segments=segments, page_count=doc.page_count)
    finally:
        doc.close()


def _extract_docx(content: bytes) -> ExtractedDocument:
    """Extract paragraphs and tables in reading order from a DOCX document."""
    try:
        document = docx.Document(BytesIO(content))
    except (BadZipFile, PackageNotFoundError, ValueError) as exc:
        raise DocumentExtractionError(
            code="CORRUPTED_DOCUMENT",
            message="Unable to parse DOCX file; the file appears corrupted.",
        ) from exc

    segments: list[ExtractedSegment] = []
    current_section: str | None = None
    buffer: list[str] = []

    def _flush_buffer() -> None:
        if buffer:
            merged = clean_text("\n\n".join(buffer))
            if merged:
                segments.append(
                    ExtractedSegment(text=merged, page_number=None, section_title=current_section)
                )
            buffer.clear()

    for item in document.iter_inner_content():
        if isinstance(item, Paragraph):
            text = clean_text(item.text)
            if not text:
                continue
            style_name = (item.style.name or "").lower() if item.style else ""
            if style_name.startswith("heading"):
                _flush_buffer()
                current_section = text[:200]
                buffer.append(text)
            else:
                buffer.append(text)
        elif isinstance(item, Table):
            rows = [[cell.text for cell in row.cells] for row in item.rows]
            md_table = _format_table_markdown(rows)
            if md_table:
                buffer.append(md_table)

    _flush_buffer()

    if not segments:
        raise DocumentExtractionError(
            code="EMPTY_DOCUMENT",
            message="Uploaded DOCX contains no extractable text.",
        )

    return ExtractedDocument(segments=segments, page_count=1)


def _extract_txt(content: bytes) -> ExtractedDocument:
    """Decode and validate UTF-8 plain text files."""
    if b"\x00" in content:
        raise DocumentExtractionError(
            code="CORRUPTED_DOCUMENT",
            message="Uploaded TXT file contains binary null bytes.",
        )
    try:
        decoded = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DocumentExtractionError(
            code="UNSUPPORTED_ENCODING",
            message="TXT file must be valid UTF-8 encoded text.",
        ) from exc

    cleaned = clean_text(decoded)
    if not cleaned:
        raise DocumentExtractionError(
            code="EMPTY_DOCUMENT",
            message="Uploaded TXT file is empty.",
        )

    return ExtractedDocument(
        segments=[ExtractedSegment(text=cleaned, page_number=None, section_title=None)],
        page_count=1,
    )


def extract_document(
    content: bytes,
    file_type: FileType,
    *,
    max_pdf_pages: int = 300,
) -> ExtractedDocument:
    """Route extraction by validated FileType."""
    if file_type == FileType.PDF:
        return _extract_pdf(content, max_pdf_pages=max_pdf_pages)
    if file_type == FileType.DOCX:
        return _extract_docx(content)
    if file_type == FileType.TXT:
        return _extract_txt(content)
    raise DocumentExtractionError(
        code="UNSUPPORTED_FILE_TYPE",
        message=f"Unsupported file type: {file_type}",
    )


def _split_recursive(text: str, max_chars: int, separators: tuple[str, ...]) -> list[str]:
    """Recursively split text into pieces <= max_chars respecting natural boundaries."""
    if len(text) <= max_chars:
        return [text]

    if not separators or separators[0] == "":
        return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]

    sep = separators[0]
    parts = text.split(sep)
    if len(parts) == 1:
        return _split_recursive(text, max_chars, separators[1:])

    merged: list[str] = []
    current = ""
    for part in parts:
        candidate = part if not current else f"{current}{sep}{part}"
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                merged.append(current)
            if len(part) > max_chars:
                merged.extend(_split_recursive(part, max_chars, separators[1:]))
                current = ""
            else:
                current = part
    if current:
        merged.append(current)
    return merged


def _apply_overlap(pieces: list[str], max_chars: int, overlap_chars: int) -> list[str]:
    """Carry trailing context into subsequent pieces within the same segment."""
    if overlap_chars <= 0 or len(pieces) <= 1:
        return pieces

    overlapped: list[str] = [pieces[0]]
    for piece in pieces[1:]:
        prev = overlapped[-1]
        tail = prev[-overlap_chars:].lstrip()
        if " " in tail and len(prev) > overlap_chars:
            tail = tail.split(" ", 1)[1]
        combined = f"{tail} {piece}".strip() if tail else piece
        if len(combined) > max_chars:
            combined = combined[-max_chars:]
        overlapped.append(combined)
    return overlapped


def chunk_document(
    extracted: ExtractedDocument,
    *,
    chunk_size_chars: int,
    chunk_overlap_chars: int,
) -> list[TextChunk]:
    """Split extracted document segments into indexed, metadata-rich TextChunks."""
    if chunk_overlap_chars >= chunk_size_chars:
        raise ValueError("chunk_overlap_chars must be less than chunk_size_chars")

    chunks: list[TextChunk] = []
    chunk_idx = 0
    running_offset = 0

    for segment in extracted.segments:
        raw_text = segment.text.strip()
        if not raw_text:
            continue
        pieces = _split_recursive(raw_text, chunk_size_chars, _SEPARATORS)
        pieces = _apply_overlap(pieces, chunk_size_chars, chunk_overlap_chars)

        for piece in pieces:
            cleaned_piece = piece.strip()
            if not cleaned_piece:
                continue
            char_start = running_offset
            char_end = running_offset + len(cleaned_piece)
            running_offset = char_end + 1
            content_hash = hashlib.sha256(cleaned_piece.encode("utf-8")).hexdigest()
            chunks.append(
                TextChunk(
                    chunk_index=chunk_idx,
                    content=cleaned_piece,
                    page_number=segment.page_number,
                    section_title=segment.section_title,
                    char_start=char_start,
                    char_end=char_end,
                    content_hash=content_hash,
                )
            )
            chunk_idx += 1

    return chunks
