"""Structure-aware recursive text chunker preserving page and section boundaries."""

import hashlib
from dataclasses import dataclass

from app.ingestion.extractors import ExtractedDocument

_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")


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
        # Trim to word boundary where possible so overlap doesn't start mid-word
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
