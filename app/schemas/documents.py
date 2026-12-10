"""Document upload, status, metadata, and deletion Pydantic schemas."""

from datetime import datetime
from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class DocumentStatus(StrEnum):
    """Lifecycle status of an uploaded document."""

    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class JobStatus(StrEnum):
    """Lifecycle status of an ingestion processing job."""

    QUEUED = "QUEUED"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class FileType(StrEnum):
    """Supported upload document formats."""

    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"


class DocumentUploadResponse(BaseModel):
    """Response returned immediately when a document is accepted for ingestion."""

    document_id: UUID
    job_id: UUID
    filename: str
    file_type: FileType
    file_size_bytes: int = Field(gt=0)
    status: DocumentStatus
    created_at: datetime


class DocumentJobResponse(BaseModel):
    """Ingestion job execution details."""

    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    job_id: UUID = Field(validation_alias="id")
    status: JobStatus
    stage: str
    attempt_count: int = Field(ge=1)
    error_code: str | None = None
    error_detail: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    created_at: datetime


class DocumentMetadataResponse(BaseModel):
    """Summary metadata for a document."""

    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    document_id: UUID = Field(validation_alias="id")
    filename: str = Field(validation_alias="original_filename")
    file_type: FileType
    file_size_bytes: int = Field(ge=0)
    status: DocumentStatus
    page_count: int | None = None
    chunk_count: int | None = None
    embedding_model: str | None = None
    embedding_dimension: int | None = None
    error_code: str | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime


class DocumentDetailResponse(DocumentMetadataResponse):
    """Detailed document view including its latest processing job."""

    latest_job: DocumentJobResponse | None = None


class DocumentListResponse(BaseModel):
    """Paginated list of user-owned documents."""

    items: list[DocumentMetadataResponse]
    total: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)


class DocumentDeleteResponse(BaseModel):
    """Confirmation payload after deleting a document across all stores."""

    document_id: UUID
    deleted: bool
    vectors_deleted: bool
    file_deleted: bool
