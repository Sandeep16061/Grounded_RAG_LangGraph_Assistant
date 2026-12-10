"""Safe local filesystem storage backend using UUID keys to block path traversal."""

import asyncio
import hashlib
from pathlib import Path
from uuid import UUID

from fastapi import UploadFile

from app.core.exceptions import FileTooLargeError, UnsupportedFileTypeError, ValidationError
from app.schemas.documents import FileType
from app.storage.base import StoredFileResult

_CHUNK_READ_SIZE = 64 * 1024  # 64 KB streaming buffer


def detect_and_validate_file_type(filename: str | None) -> FileType:
    """Validate and return normalized FileType from an uploaded filename."""
    if not filename or "." not in filename:
        raise UnsupportedFileTypeError()
    ext = filename.rsplit(".", 1)[-1].strip().lower()
    try:
        return FileType(ext)
    except ValueError as exc:
        raise UnsupportedFileTypeError() from exc


def validate_magic_bytes(header: bytes, file_type: FileType) -> None:
    """Verify file magic bytes match the declared extension."""
    if not header:
        raise ValidationError("Uploaded file is empty.", code="EMPTY_FILE")

    if file_type == FileType.PDF:
        if b"%PDF-" not in header[:16]:
            raise UnsupportedFileTypeError(
                "File extension is .pdf, but file header is not a valid PDF signature."
            )
    elif file_type == FileType.DOCX:
        if not header.startswith(b"PK\x03\x04"):
            raise UnsupportedFileTypeError(
                "File extension is .docx, but file header is not a valid DOCX archive."
            )
    elif file_type == FileType.TXT and b"\x00" in header:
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
        target_path = self._resolve_key(storage_key)
        return await asyncio.to_thread(target_path.read_bytes)

    async def delete(self, storage_key: str) -> bool:
        target_path = self._resolve_key(storage_key)

        def _unlink() -> bool:
            if not target_path.exists():
                return False
            target_path.unlink(missing_ok=True)
            return True

        return await asyncio.to_thread(_unlink)
