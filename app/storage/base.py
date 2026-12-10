"""Protocol defining raw document storage operations."""

from typing import Protocol
from uuid import UUID

from fastapi import UploadFile


class StoredFileResult:
    """Metadata produced after validating and persisting an uploaded file."""

    def __init__(self, storage_key: str, file_size_bytes: int, sha256_hash: str) -> None:
        self.storage_key = storage_key
        self.file_size_bytes = file_size_bytes
        self.sha256_hash = sha256_hash


class StorageBackend(Protocol):
    """Pluggable storage interface (local disk for dev, S3/GCS for production)."""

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
