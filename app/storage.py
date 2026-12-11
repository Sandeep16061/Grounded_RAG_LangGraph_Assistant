"""Validated file storage, multi-format parsing, recursive chunking, and Qdrant index."""

import asyncio
import contextlib
import hashlib
import logging
import re
import unicodedata
import uuid
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Protocol
from uuid import UUID
from zipfile import BadZipFile

import docx
import pymupdf
from docx.opc.exceptions import PackageNotFoundError
from docx.table import Table
from docx.text.paragraph import Paragraph
from fastapi import UploadFile
from qdrant_client import QdrantClient
from qdrant_client import models as qdrant_models

from app.core import (
    ConfigurationError,
    DocumentExtractionError,
    FileTooLargeError,
    Settings,
    UnsupportedFileTypeError,
    UpstreamProviderError,
    ValidationError,
)
from app.models import FileType

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 1. File Upload Validation & Local Storage Backend
# ---------------------------------------------------------------------------

_CHUNK_READ_SIZE = 64 * 1024  # 64 KB streaming buffer


class StoredFileResult:
    """Metadata produced after validating and persisting an uploaded file."""

    def __init__(self, storage_key: str, file_size_bytes: int, sha256_hash: str) -> None:
        self.storage_key = storage_key
        self.file_size_bytes = file_size_bytes
        self.sha256_hash = sha256_hash


class StorageBackend(Protocol):
    async def save_upload(
        self,
        *,
        upload_file: UploadFile,
        user_id: UUID,
        document_id: UUID,
        extension: str,
        max_bytes: int,
    ) -> StoredFileResult: ...

    async def read_bytes(self, storage_key: str) -> bytes: ...

    async def delete(self, storage_key: str) -> bool: ...


def detect_and_validate_file_type(filename: str | None) -> FileType:
    if not filename or "." not in filename:
        raise UnsupportedFileTypeError()
    ext = filename.rsplit(".", 1)[-1].strip().lower()
    try:
        return FileType(ext)
    except ValueError as exc:
        raise UnsupportedFileTypeError() from exc


def validate_magic_bytes(header: bytes, file_type: FileType) -> None:
    if not header:
        raise ValidationError("Uploaded file is empty.", code="EMPTY_FILE")
    if file_type == FileType.PDF and b"%PDF-" not in header[:16]:
        raise UnsupportedFileTypeError(
            "File extension is .pdf, but file header is not a valid PDF signature."
        )
    if file_type == FileType.DOCX and not header.startswith(b"PK\x03\x04"):
        raise UnsupportedFileTypeError(
            "File extension is .docx, but file header is not a valid DOCX archive."
        )
    if file_type == FileType.TXT and b"\x00" in header:
        raise UnsupportedFileTypeError(
            "File extension is .txt, but binary null bytes were detected."
        )


class LocalFileStorage:
    """Stores raw uploaded documents under `{upload_dir}/{user_id}/{document_id}.{ext}`."""

    def __init__(self, base_dir: str | Path) -> None:
        self.base_dir = Path(base_dir).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _resolve_key(self, storage_key: str) -> Path:
        candidate = (self.base_dir / storage_key).resolve()
        if not candidate.is_relative_to(self.base_dir):
            raise ValidationError("Invalid storage key path.", code="INVALID_STORAGE_KEY")
        return candidate

    async def save_upload(
        self,
        *,
        upload_file: UploadFile,
        user_id: UUID,
        document_id: UUID,
        extension: str,
        max_bytes: int,
    ) -> StoredFileResult:
        storage_key = f"{user_id}/{document_id}.{extension}"
        target_path = self._resolve_key(storage_key)
        target_path.parent.mkdir(parents=True, exist_ok=True)

        hasher = hashlib.sha256()
        total_bytes = 0
        first_chunk_checked = False
        file_type = FileType(extension)

        try:
            with target_path.open("wb") as out_file:
                while True:
                    chunk = await upload_file.read(_CHUNK_READ_SIZE)
                    if not chunk:
                        break
                    if not first_chunk_checked:
                        validate_magic_bytes(chunk[:64], file_type)
                        first_chunk_checked = True
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        raise FileTooLargeError(max_bytes)
                    hasher.update(chunk)
                    out_file.write(chunk)

            if total_bytes == 0:
                raise ValidationError("Uploaded file is empty.", code="EMPTY_FILE")
        except Exception:
            if target_path.exists():
                target_path.unlink(missing_ok=True)
            raise

        return StoredFileResult(
            storage_key=storage_key,
            file_size_bytes=total_bytes,
            sha256_hash=hasher.hexdigest(),
        )

    async def read_bytes(self, storage_key: str) -> bytes:
        return await asyncio.to_thread(self._resolve_key(storage_key).read_bytes)

    async def delete(self, storage_key: str) -> bool:
        target_path = self._resolve_key(storage_key)
        if target_path.exists():
            await asyncio.to_thread(target_path.unlink, missing_ok=True)
            return True
        return False


# ---------------------------------------------------------------------------
# 2. Text Cleaning, Extraction (PDF / DOCX / TXT) & Recursive Chunking
# ---------------------------------------------------------------------------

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
    return _MULTI_NEWLINE_RE.sub("\n\n", "\n".join(lines)).strip()


@dataclass(frozen=True)
class ExtractedSegment:
    text: str
    page_number: int | None = None
    section_title: str | None = None


@dataclass(frozen=True)
class ExtractedDocument:
    segments: list[ExtractedSegment]
    page_count: int


@dataclass(frozen=True)
class TextChunk:
    chunk_index: int
    content: str
    page_number: int | None
    section_title: str | None
    char_start: int
    char_end: int
    content_hash: str


def _format_table_markdown(rows: Sequence[Sequence[str | None]]) -> str:
    cleaned_rows: list[list[str]] = []
    for row in rows:
        cells = [clean_text(cell or "").replace("\n", " ") for cell in row]
        if any(cells):
            cleaned_rows.append(cells)
    if not cleaned_rows:
        return ""
    col_count = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (col_count - len(r)) for r in cleaned_rows]
    lines = [" | ".join(padded[0])]
    if len(padded) > 1:
        lines.append(" | ".join(["---"] * col_count))
        lines.extend(" | ".join(row) for row in padded[1:])
    return "\n".join(lines)


def _detect_repeated_headers_footers(
    pages_dicts: list[dict], page_heights: list[float]
) -> set[str]:
    if len(pages_dicts) < 3:
        return set()
    edge_counts: Counter[str] = Counter()
    for page_dict, height in zip(pages_dicts, page_heights, strict=True):
        if height <= 0:
            continue
        seen_on_page: set[str] = set()
        top_cutoff, bottom_cutoff = height * 0.11, height * 0.89
        for block in page_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                bbox = line.get("bbox", (0.0, 0.0, 0.0, 0.0))
                if float(bbox[1]) > top_cutoff and float(bbox[3]) < bottom_cutoff:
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
    try:
        doc = pymupdf.open(stream=content, filetype="pdf")
    except Exception as exc:
        raise DocumentExtractionError(
            "CORRUPTED_DOCUMENT", "Unable to parse PDF file; the file appears corrupted."
        ) from exc

    try:
        if doc.is_encrypted:
            raise DocumentExtractionError(
                "ENCRYPTED_PDF_UNSUPPORTED",
                "Password-protected or encrypted PDFs are not supported.",
            )
        if doc.page_count == 0:
            raise DocumentExtractionError("EMPTY_DOCUMENT", "Uploaded PDF contains zero pages.")
        if doc.page_count > max_pdf_pages:
            raise DocumentExtractionError(
                "PDF_PAGE_LIMIT_EXCEEDED",
                f"PDF exceeds maximum supported page count ({max_pdf_pages}).",
            )

        pages_dicts: list[dict] = []
        page_heights: list[float] = []
        image_pages, raw_char_total = 0, 0
        for page_idx in range(doc.page_count):
            page = doc.load_page(page_idx)
            page_heights.append(float(page.rect.height))
            pages_dicts.append(page.get_text("dict"))
            raw_char_total += len(clean_text(page.get_text("text")))
            if page.get_images(full=False):
                image_pages += 1

        if raw_char_total == 0 and image_pages == 0:
            raise DocumentExtractionError(
                "EMPTY_DOCUMENT", "Uploaded PDF contains no extractable text."
            )
        if (raw_char_total / doc.page_count) < 30 and image_pages > 0:
            raise DocumentExtractionError(
                "SCANNED_PDF_UNSUPPORTED",
                "Uploaded PDF appears to be scanned or image-only. "
                "OCR is not enabled in v1.0; please upload a text-selectable PDF.",
            )

        boilerplate = _detect_repeated_headers_footers(pages_dicts, page_heights)
        segments: list[ExtractedSegment] = []
        for page_idx in range(doc.page_count):
            page = doc.load_page(page_idx)
            text = clean_text(page.get_text("text"))
            if boilerplate and text:
                text = "\n".join(
                    line for line in text.split("\n") if line.strip() not in boilerplate
                ).strip()
            table_chunks: list[str] = []
            try:
                for table in getattr(page.find_tables(), "tables", []):
                    md_table = _format_table_markdown(table.extract())
                    if md_table:
                        table_chunks.append(md_table)
            except Exception:
                pass
            combined = (
                f"{text}\n\n" + "\n\n".join(table_chunks) if table_chunks else text
            ).strip()
            if combined:
                segments.append(ExtractedSegment(text=combined, page_number=page_idx + 1))

        if not segments:
            raise DocumentExtractionError(
                "EMPTY_DOCUMENT", "Uploaded PDF contains no readable text after cleaning."
            )
        return ExtractedDocument(segments=segments, page_count=doc.page_count)
    finally:
        doc.close()


def _extract_docx(content: bytes) -> ExtractedDocument:
    try:
        document = docx.Document(BytesIO(content))
    except (BadZipFile, PackageNotFoundError, ValueError) as exc:
        raise DocumentExtractionError(
            "CORRUPTED_DOCUMENT", "Unable to parse DOCX file; the file appears corrupted."
        ) from exc

    segments: list[ExtractedSegment] = []
    current_section: str | None = None
    buffer: list[str] = []

    def _flush() -> None:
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
                _flush()
                current_section = text[:200]
            buffer.append(text)
        elif isinstance(item, Table):
            md_table = _format_table_markdown([[c.text for c in r.cells] for r in item.rows])
            if md_table:
                buffer.append(md_table)
    _flush()

    if not segments:
        raise DocumentExtractionError(
            "EMPTY_DOCUMENT", "Uploaded DOCX contains no extractable text."
        )
    return ExtractedDocument(segments=segments, page_count=1)


def _extract_txt(content: bytes) -> ExtractedDocument:
    if b"\x00" in content:
        raise DocumentExtractionError(
            "CORRUPTED_DOCUMENT", "Uploaded TXT file contains binary null bytes."
        )
    try:
        decoded = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DocumentExtractionError(
            "UNSUPPORTED_ENCODING", "TXT file must be valid UTF-8 encoded text."
        ) from exc
    cleaned = clean_text(decoded)
    if not cleaned:
        raise DocumentExtractionError("EMPTY_DOCUMENT", "Uploaded TXT file is empty.")
    return ExtractedDocument(segments=[ExtractedSegment(text=cleaned)], page_count=1)


def extract_document(
    content: bytes, file_type: FileType, *, max_pdf_pages: int = 300
) -> ExtractedDocument:
    if file_type == FileType.PDF:
        return _extract_pdf(content, max_pdf_pages=max_pdf_pages)
    if file_type == FileType.DOCX:
        return _extract_docx(content)
    if file_type == FileType.TXT:
        return _extract_txt(content)
    raise DocumentExtractionError("UNSUPPORTED_FILE_TYPE", f"Unsupported file type: {file_type}")


def _split_recursive(text: str, max_chars: int, separators: tuple[str, ...]) -> list[str]:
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
    if overlap_chars <= 0 or len(pieces) <= 1:
        return pieces
    overlapped: list[str] = [pieces[0]]
    for piece in pieces[1:]:
        prev = overlapped[-1]
        tail = prev[-overlap_chars:].lstrip()
        if " " in tail and len(prev) > overlap_chars:
            tail = tail.split(" ", 1)[1]
        combined = f"{tail} {piece}".strip() if tail else piece
        overlapped.append(combined[-max_chars:] if len(combined) > max_chars else combined)
    return overlapped


def chunk_document(
    extracted: ExtractedDocument, *, chunk_size_chars: int, chunk_overlap_chars: int
) -> list[TextChunk]:
    if chunk_overlap_chars >= chunk_size_chars:
        raise ValueError("chunk_overlap_chars must be less than chunk_size_chars")
    chunks: list[TextChunk] = []
    chunk_idx, running_offset = 0, 0
    for segment in extracted.segments:
        raw_text = segment.text.strip()
        if not raw_text:
            continue
        pieces = _apply_overlap(
            _split_recursive(raw_text, chunk_size_chars, _SEPARATORS),
            chunk_size_chars,
            chunk_overlap_chars,
        )
        for piece in pieces:
            cleaned_piece = piece.strip()
            if not cleaned_piece:
                continue
            char_start, char_end = running_offset, running_offset + len(cleaned_piece)
            running_offset = char_end + 1
            chunks.append(
                TextChunk(
                    chunk_index=chunk_idx,
                    content=cleaned_piece,
                    page_number=segment.page_number,
                    section_title=segment.section_title,
                    char_start=char_start,
                    char_end=char_end,
                    content_hash=hashlib.sha256(cleaned_piece.encode("utf-8")).hexdigest(),
                )
            )
            chunk_idx += 1
    return chunks


# ---------------------------------------------------------------------------
# 3. Qdrant Vector Store
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_ref: str
    document_id: UUID
    filename: str
    chunk_index: int
    page_number: int | None
    section_title: str | None
    content: str
    content_hash: str
    score: float


class QdrantVectorStore:
    """Manages Qdrant collection initialization, UUIDv5 upserts, search, and deletion."""

    def __init__(self, settings: Settings, client: QdrantClient | None = None) -> None:
        self.collection_name = settings.qdrant_collection_name
        self.dimension = settings.embedding_dimension
        self.is_local = not bool(settings.qdrant_url)
        if client is not None:
            self.client = client
        elif settings.qdrant_url:
            api_key = (
                settings.qdrant_api_key.get_secret_value()
                if settings.qdrant_api_key
                else None
            )
            self.client = QdrantClient(
                url=settings.qdrant_url,
                api_key=api_key,
                timeout=int(settings.qdrant_timeout_seconds),
            )
        else:
            local_path = Path(settings.qdrant_local_path or "./data/qdrant_local")
            local_path.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(local_path))

    def _ensure_collection_sync(self) -> None:
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=qdrant_models.VectorParams(
                    size=self.dimension, distance=qdrant_models.Distance.COSINE
                ),
            )
            logger.info(
                "Created Qdrant collection=%s dimension=%s distance=COSINE",
                self.collection_name,
                self.dimension,
            )
        else:
            info = self.client.get_collection(self.collection_name)
            vectors_cfg = info.config.params.vectors
            if vectors_cfg is None:
                raise ConfigurationError(
                    f"Qdrant collection '{self.collection_name}' has no vector configuration."
                )
            vec_params = (
                next(iter(vectors_cfg.values()))
                if isinstance(vectors_cfg, dict)
                else vectors_cfg
            )
            if (
                vec_params.size != self.dimension
                or vec_params.distance != qdrant_models.Distance.COSINE
            ):
                raise ConfigurationError(
                    f"Qdrant collection '{self.collection_name}' dimension/metric mismatch."
                )
        if not self.is_local:
            for field in ("user_id", "document_id"):
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field,
                    field_schema=qdrant_models.PayloadSchemaType.KEYWORD,
                )

    async def ensure_collection(self) -> None:
        await asyncio.to_thread(self._ensure_collection_sync)

    @staticmethod
    def build_point_id(document_id: UUID, chunk_index: int) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{document_id}:{chunk_index}"))

    def _upsert_sync(
        self,
        *,
        user_id: UUID,
        document_id: UUID,
        filename: str,
        chunks: list[TextChunk],
        vectors: list[list[float]],
    ) -> None:
        points = [
            qdrant_models.PointStruct(
                id=self.build_point_id(document_id, chunk.chunk_index),
                vector=vector,
                payload={
                    "user_id": str(user_id),
                    "document_id": str(document_id),
                    "filename": filename,
                    "chunk_index": chunk.chunk_index,
                    "page_number": chunk.page_number,
                    "section_title": chunk.section_title,
                    "content": chunk.content,
                    "content_hash": chunk.content_hash,
                },
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        for start in range(0, len(points), 100):
            self.client.upsert(
                collection_name=self.collection_name,
                points=points[start : start + 100],
                wait=True,
            )

    async def upsert_chunks(
        self,
        *,
        user_id: UUID,
        document_id: UUID,
        filename: str,
        chunks: list[TextChunk],
        vectors: list[list[float]],
    ) -> None:
        if not chunks:
            return
        try:
            await asyncio.to_thread(
                self._upsert_sync,
                user_id=user_id,
                document_id=document_id,
                filename=filename,
                chunks=chunks,
                vectors=vectors,
            )
        except Exception as exc:
            logger.exception("Qdrant upsert failed for document_id=%s", document_id)
            raise UpstreamProviderError(
                "Failed to store chunk embeddings in vector database.", code="QDRANT_UPSERT_ERROR"
            ) from exc

    def _search_sync(
        self,
        *,
        query_vector: list[float],
        user_id: UUID,
        document_ids: list[UUID] | None,
        top_k: int,
        score_threshold: float,
    ) -> list[RetrievedChunk]:
        conditions: list[qdrant_models.Condition] = [
            qdrant_models.FieldCondition(
                key="user_id", match=qdrant_models.MatchValue(value=str(user_id))
            )
        ]
        if document_ids:
            conditions.append(
                qdrant_models.FieldCondition(
                    key="document_id",
                    match=qdrant_models.MatchAny(any=[str(d) for d in document_ids]),
                )
            )
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=qdrant_models.Filter(must=conditions),
            limit=top_k * 2,
            score_threshold=score_threshold,
            with_payload=True,
        )
        deduped: list[RetrievedChunk] = []
        seen_hashes: set[str] = set()
        for point in response.points:
            payload = point.payload or {}
            content_hash = str(payload.get("content_hash", ""))
            if content_hash and content_hash in seen_hashes:
                continue
            if content_hash:
                seen_hashes.add(content_hash)
            deduped.append(
                RetrievedChunk(
                    chunk_ref=f"C{len(deduped) + 1}",
                    document_id=UUID(str(payload["document_id"])),
                    filename=str(payload["filename"]),
                    chunk_index=int(payload["chunk_index"]),
                    page_number=payload.get("page_number"),
                    section_title=payload.get("section_title"),
                    content=str(payload["content"]),
                    content_hash=content_hash,
                    score=float(min(max(point.score, 0.0), 1.0)),
                )
            )
            if len(deduped) >= top_k:
                break
        return deduped

    async def search(
        self,
        *,
        query_vector: list[float],
        user_id: UUID,
        document_ids: list[UUID] | None = None,
        top_k: int = 6,
        score_threshold: float = 0.38,
    ) -> list[RetrievedChunk]:
        try:
            return await asyncio.to_thread(
                self._search_sync,
                query_vector=query_vector,
                user_id=user_id,
                document_ids=document_ids,
                top_k=top_k,
                score_threshold=score_threshold,
            )
        except Exception as exc:
            logger.exception("Qdrant search failed for user_id=%s", user_id)
            raise UpstreamProviderError(
                "Vector search failed in Qdrant.", code="QDRANT_SEARCH_ERROR"
            ) from exc

    def _delete_document_sync(self, *, user_id: UUID, document_id: UUID) -> None:
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=qdrant_models.FilterSelector(
                filter=qdrant_models.Filter(
                    must=[
                        qdrant_models.FieldCondition(
                            key="user_id", match=qdrant_models.MatchValue(value=str(user_id))
                        ),
                        qdrant_models.FieldCondition(
                            key="document_id",
                            match=qdrant_models.MatchValue(value=str(document_id)),
                        ),
                    ]
                )
            ),
            wait=True,
        )

    async def delete_document_chunks(self, *, user_id: UUID, document_id: UUID) -> None:
        try:
            await asyncio.to_thread(
                self._delete_document_sync, user_id=user_id, document_id=document_id
            )
        except Exception as exc:
            logger.exception("Qdrant delete failed for document_id=%s", document_id)
            raise UpstreamProviderError(
                "Failed to delete document vectors from Qdrant.", code="QDRANT_DELETE_ERROR"
            ) from exc

    async def check_ready(self) -> tuple[bool, str]:
        try:
            exists = await asyncio.to_thread(
                self.client.collection_exists, self.collection_name
            )
            return (True, "ok") if exists else (False, "collection missing")
        except Exception as exc:
            return False, type(exc).__name__

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.client.close()
