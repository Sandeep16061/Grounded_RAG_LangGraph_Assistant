"""Repository for Document and DocumentProcessingJob persistence."""

from uuid import UUID

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.db.base import utc_now
from app.db.models import Document, DocumentProcessingJob
from app.schemas.documents import DocumentStatus, JobStatus


class DocumentRepository:
    """User-scoped SQL operations for documents and ingestion jobs."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create_document_with_job(
        self,
        *,
        document_id: UUID,
        user_id: UUID,
        original_filename: str,
        storage_key: str,
        file_type: str,
        file_size_bytes: int,
        sha256_hash: str,
    ) -> tuple[Document, DocumentProcessingJob]:
        document = Document(
            id=document_id,
            user_id=user_id,
            original_filename=original_filename,
            storage_key=storage_key,
            file_type=file_type,
            file_size_bytes=file_size_bytes,
            sha256_hash=sha256_hash,
            status=DocumentStatus.PENDING,
        )
        job = DocumentProcessingJob(
            document_id=document_id,
            status=JobStatus.QUEUED,
            stage="QUEUED",
            attempt_count=1,
        )
        self.session.add(document)
        self.session.add(job)
        await self.session.flush()
        return document, job

    async def get_user_document(
        self, document_id: UUID, user_id: UUID, *, include_jobs: bool = False
    ) -> Document | None:
        stmt = select(Document).where(
            Document.id == document_id,
            Document.user_id == user_id,
        )
        if include_jobs:
            stmt = stmt.options(selectinload(Document.jobs))
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_document_and_job_internal(
        self, document_id: UUID, job_id: UUID
    ) -> tuple[Document | None, DocumentProcessingJob | None]:
        """Fetch document & job inside trusted background ingestion worker."""
        doc = await self.session.get(Document, document_id)
        job = await self.session.get(DocumentProcessingJob, job_id)
        return doc, job

    async def list_user_documents(
        self,
        user_id: UUID,
        *,
        limit: int = 20,
        offset: int = 0,
        status: DocumentStatus | None = None,
    ) -> tuple[list[Document], int]:
        filters = [Document.user_id == user_id]
        if status is not None:
            filters.append(Document.status == status)

        count_stmt = select(func.count()).select_from(Document).where(*filters)
        total = int((await self.session.execute(count_stmt)).scalar_one())

        list_stmt = (
            select(Document)
            .where(*filters)
            .order_by(Document.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        items = list((await self.session.execute(list_stmt)).scalars().all())
        return items, total

    async def get_user_ready_document_ids(
        self, user_id: UUID, requested_ids: list[UUID] | None = None
    ) -> list[UUID]:
        """Return subset of COMPLETED document IDs owned by user_id."""
        stmt = select(Document.id).where(
            Document.user_id == user_id,
            Document.status == DocumentStatus.COMPLETED,
        )
        if requested_ids is not None:
            stmt = stmt.where(Document.id.in_(requested_ids))
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_user_existing_document_ids(
        self, user_id: UUID, requested_ids: list[UUID]
    ) -> set[UUID]:
        """Return which of requested_ids exist and belong to user_id."""
        stmt = select(Document.id).where(
            Document.user_id == user_id,
            Document.id.in_(requested_ids),
        )
        result = await self.session.execute(stmt)
        return set(result.scalars().all())

    async def mark_processing(
        self, doc: Document, job: DocumentProcessingJob, stage: str = "EXTRACTING"
    ) -> None:
        now = utc_now()
        doc.status = DocumentStatus.PROCESSING
        doc.updated_at = now
        job.status = JobStatus.PROCESSING
        job.stage = stage
        if job.started_at is None:
            job.started_at = now
        await self.session.flush()

    async def update_job_stage(self, job: DocumentProcessingJob, stage: str) -> None:
        job.stage = stage
        await self.session.flush()

    async def mark_completed(
        self,
        doc: Document,
        job: DocumentProcessingJob,
        *,
        page_count: int,
        chunk_count: int,
        embedding_model: str,
        embedding_dimension: int,
    ) -> None:
        now = utc_now()
        doc.status = DocumentStatus.COMPLETED
        doc.page_count = page_count
        doc.chunk_count = chunk_count
        doc.embedding_model = embedding_model
        doc.embedding_dimension = embedding_dimension
        doc.error_code = None
        doc.error_message = None
        doc.updated_at = now

        job.status = JobStatus.COMPLETED
        job.stage = "INDEXED"
        job.finished_at = now
        await self.session.flush()

    async def mark_failed(
        self,
        doc: Document,
        job: DocumentProcessingJob,
        *,
        error_code: str,
        error_message: str,
        error_detail: str | None = None,
    ) -> None:
        now = utc_now()
        doc.status = DocumentStatus.FAILED
        doc.error_code = error_code[:64]
        doc.error_message = error_message[:512]
        doc.updated_at = now

        job.status = JobStatus.FAILED
        job.stage = "FAILED"
        job.error_code = error_code[:64]
        job.error_detail = error_detail or error_message
        job.finished_at = now
        await self.session.flush()

    async def mark_stale_jobs_failed(self) -> int:
        """Recover orphaned PENDING/PROCESSING jobs left by an abrupt worker shutdown."""
        now = utc_now()
        doc_stmt = (
            update(Document)
            .where(Document.status.in_([DocumentStatus.PENDING, DocumentStatus.PROCESSING]))
            .values(
                status=DocumentStatus.FAILED,
                error_code="WORKER_INTERRUPTED",
                error_message="Server restarted before document ingestion completed.",
                updated_at=now,
            )
        )
        job_stmt = (
            update(DocumentProcessingJob)
            .where(
                DocumentProcessingJob.status.in_([JobStatus.QUEUED, JobStatus.PROCESSING])
            )
            .values(
                status=JobStatus.FAILED,
                stage="FAILED",
                error_code="WORKER_INTERRUPTED",
                error_detail="Worker process terminated before job finished.",
                finished_at=now,
            )
        )
        res_doc = await self.session.execute(doc_stmt)
        await self.session.execute(job_stmt)
        await self.session.flush()
        rowcount = getattr(res_doc, "rowcount", 0)
        return int(rowcount or 0)

    async def delete_document(self, doc: Document) -> None:
        await self.session.delete(doc)
        await self.session.flush()
