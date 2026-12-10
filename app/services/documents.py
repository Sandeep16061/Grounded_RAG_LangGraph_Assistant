"""Document upload validation, background ingestion, listing, and deletion service."""

import asyncio
import logging
import uuid
from uuid import UUID

from fastapi import UploadFile
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload

from app.config import Settings
from app.db.base import utc_now
from app.db.models import Document, DocumentProcessingJob
from app.exceptions import (
    ConflictError,
    DocumentExtractionError,
    NotFoundError,
    UpstreamProviderError,
)
from app.ingestion import chunk_document, extract_document
from app.providers.base import EmbeddingProvider
from app.schemas.documents import (
    DocumentDeleteResponse,
    DocumentDetailResponse,
    DocumentJobResponse,
    DocumentListResponse,
    DocumentMetadataResponse,
    DocumentStatus,
    DocumentUploadResponse,
    FileType,
    JobStatus,
)
from app.storage import StorageBackend, detect_and_validate_file_type
from app.vectorstore import QdrantVectorStore

logger = logging.getLogger(__name__)


class DocumentService:
    """Handles upload validation, indexing lifecycle, user-scoped queries, and deletion."""

    def __init__(
        self,
        *,
        settings: Settings,
        storage: StorageBackend,
        embedding_provider: EmbeddingProvider,
        vector_store: QdrantVectorStore,
        session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store
        self.session_factory = session_factory

    @staticmethod
    async def get_user_ready_document_ids(
        db: AsyncSession, user_id: UUID, requested_ids: list[UUID] | None = None
    ) -> list[UUID]:
        stmt = select(Document.id).where(
            Document.user_id == user_id,
            Document.status == DocumentStatus.COMPLETED,
        )
        if requested_ids is not None:
            stmt = stmt.where(Document.id.in_(requested_ids))
        return list((await db.execute(stmt)).scalars().all())

    @staticmethod
    async def get_user_existing_document_ids(
        db: AsyncSession, user_id: UUID, requested_ids: list[UUID]
    ) -> set[UUID]:
        stmt = select(Document.id).where(
            Document.user_id == user_id,
            Document.id.in_(requested_ids),
        )
        return set((await db.execute(stmt)).scalars().all())

    @staticmethod
    async def mark_stale_jobs_failed(db: AsyncSession) -> int:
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
            .where(DocumentProcessingJob.status.in_([JobStatus.QUEUED, JobStatus.PROCESSING]))
            .values(
                status=JobStatus.FAILED,
                stage="FAILED",
                error_code="WORKER_INTERRUPTED",
                error_detail="Worker process terminated before job finished.",
                finished_at=now,
            )
        )
        res_doc = await db.execute(doc_stmt)
        await db.execute(job_stmt)
        await db.flush()
        return int(getattr(res_doc, "rowcount", 0) or 0)

    async def stage_upload(
        self,
        *,
        db: AsyncSession,
        user_id: UUID,
        upload_file: UploadFile,
    ) -> DocumentUploadResponse:
        """Validate, persist raw file, create DB records, and return upload metadata."""
        file_type = detect_and_validate_file_type(upload_file.filename)
        document_id = uuid.uuid4()
        safe_filename = (upload_file.filename or f"document.{file_type}")[:255]

        stored = await self.storage.save_upload(
            upload_file=upload_file,
            user_id=user_id,
            document_id=document_id,
            extension=file_type.value,
            max_bytes=self.settings.max_upload_bytes,
        )

        try:
            doc = Document(
                id=document_id,
                user_id=user_id,
                original_filename=safe_filename,
                storage_key=stored.storage_key,
                file_type=file_type.value,
                file_size_bytes=stored.file_size_bytes,
                sha256_hash=stored.sha256_hash,
                status=DocumentStatus.PENDING,
            )
            job = DocumentProcessingJob(
                document_id=document_id,
                status=JobStatus.QUEUED,
                stage="QUEUED",
                attempt_count=1,
            )
            db.add(doc)
            db.add(job)
            await db.commit()
        except Exception:
            await db.rollback()
            await self.storage.delete(stored.storage_key)
            raise

        logger.info(
            "Staged upload document_id=%s job_id=%s file_type=%s size_bytes=%d",
            doc.id,
            job.id,
            file_type.value,
            stored.file_size_bytes,
        )
        return DocumentUploadResponse(
            document_id=doc.id,
            job_id=job.id,
            filename=doc.original_filename,
            file_type=FileType(doc.file_type),
            file_size_bytes=doc.file_size_bytes,
            status=DocumentStatus(doc.status),
            created_at=doc.created_at,
        )

    async def process_document_job(self, document_id: UUID, job_id: UUID) -> None:
        """Execute extraction -> chunking -> embedding -> Qdrant indexing in background."""
        vectors_upserted = False
        async with self.session_factory() as db:
            doc = await db.get(Document, document_id)
            job = await db.get(DocumentProcessingJob, job_id)
            if doc is None or job is None:
                logger.warning("Skipping missing document/job doc=%s job=%s", document_id, job_id)
                return

            user_id = doc.user_id
            try:
                now = utc_now()
                doc.status = DocumentStatus.PROCESSING
                doc.updated_at = now
                job.status = JobStatus.PROCESSING
                job.stage = "EXTRACTING"
                job.started_at = job.started_at or now
                await db.commit()

                raw_bytes = await self.storage.read_bytes(doc.storage_key)
                extracted = await asyncio.to_thread(
                    extract_document,
                    raw_bytes,
                    FileType(doc.file_type),
                    max_pdf_pages=self.settings.max_pdf_pages,
                )

                job.stage = "CHUNKING"
                await db.commit()

                chunks = await asyncio.to_thread(
                    chunk_document,
                    extracted,
                    chunk_size_chars=self.settings.chunk_size_chars,
                    chunk_overlap_chars=self.settings.chunk_overlap_chars,
                )
                if not chunks:
                    raise DocumentExtractionError(
                        code="EMPTY_DOCUMENT",
                        message="No non-empty chunks were produced from document.",
                    )

                job.stage = "EMBEDDING"
                await db.commit()

                all_vectors: list[list[float]] = []
                batch_size = self.settings.embedding_batch_size
                texts = [c.content for c in chunks]
                for start in range(0, len(texts), batch_size):
                    all_vectors.extend(
                        await self.embedding_provider.embed_documents(
                            texts[start : start + batch_size], title=doc.original_filename
                        )
                    )

                job.stage = "INDEXING"
                await db.commit()

                await self.vector_store.upsert_chunks(
                    user_id=user_id,
                    document_id=doc.id,
                    filename=doc.original_filename,
                    chunks=chunks,
                    vectors=all_vectors,
                )
                vectors_upserted = True

                done_at = utc_now()
                doc.status = DocumentStatus.COMPLETED
                doc.page_count = extracted.page_count
                doc.chunk_count = len(chunks)
                doc.embedding_model = self.embedding_provider.model_name
                doc.embedding_dimension = self.embedding_provider.dimension
                doc.error_code = None
                doc.error_message = None
                doc.updated_at = done_at
                job.status = JobStatus.COMPLETED
                job.stage = "INDEXED"
                job.finished_at = done_at
                await db.commit()
                logger.info(
                    "Ingestion completed document_id=%s pages=%d chunks=%d",
                    doc.id,
                    extracted.page_count,
                    len(chunks),
                )
            except DocumentExtractionError as exc:
                await db.rollback()
                await self._mark_failed(db, doc, job, exc.code, exc.message)
                logger.warning(
                    "Ingestion extraction rejected document_id=%s code=%s",
                    document_id,
                    exc.code,
                )
            except UpstreamProviderError as exc:
                await db.rollback()
                if vectors_upserted:
                    await self._compensate_vectors(user_id=user_id, document_id=document_id)
                await self._mark_failed(db, doc, job, exc.code, exc.message)
                logger.error(
                    "Ingestion upstream failure document_id=%s code=%s",
                    document_id,
                    exc.code,
                )
            except Exception as exc:
                await db.rollback()
                if vectors_upserted:
                    await self._compensate_vectors(user_id=user_id, document_id=document_id)
                await self._mark_failed(
                    db,
                    doc,
                    job,
                    "INGESTION_FAILED",
                    "Unexpected error during document ingestion.",
                    error_detail=type(exc).__name__,
                )
                logger.exception("Unexpected ingestion failure document_id=%s", document_id)

    @staticmethod
    async def _mark_failed(
        db: AsyncSession,
        doc: Document,
        job: DocumentProcessingJob,
        error_code: str,
        error_message: str,
        *,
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
        await db.commit()

    async def _compensate_vectors(self, *, user_id: UUID, document_id: UUID) -> None:
        try:
            await self.vector_store.delete_document_chunks(
                user_id=user_id, document_id=document_id
            )
        except Exception:
            logger.exception(
                "Compensating vector cleanup failed for document_id=%s", document_id
            )

    async def list_documents(
        self,
        *,
        db: AsyncSession,
        user_id: UUID,
        limit: int = 20,
        offset: int = 0,
        status: DocumentStatus | None = None,
    ) -> DocumentListResponse:
        filters = [Document.user_id == user_id]
        if status is not None:
            filters.append(Document.status == status)
        count_stmt = select(func.count()).select_from(Document).where(*filters)
        total = int((await db.execute(count_stmt)).scalar_one())
        rows = (
            (
                await db.execute(
                    select(Document)
                    .where(*filters)
                    .order_by(Document.created_at.desc())
                    .limit(limit)
                    .offset(offset)
                )
            )
            .scalars()
            .all()
        )
        return DocumentListResponse(
            items=[DocumentMetadataResponse.model_validate(d) for d in rows],
            total=total,
            limit=limit,
            offset=offset,
        )

    async def get_document_detail(
        self,
        *,
        db: AsyncSession,
        user_id: UUID,
        document_id: UUID,
    ) -> DocumentDetailResponse:
        stmt = (
            select(Document)
            .where(Document.id == document_id, Document.user_id == user_id)
            .options(selectinload(Document.jobs))
        )
        doc = (await db.execute(stmt)).scalar_one_or_none()
        if doc is None:
            raise NotFoundError("Document not found.")
        base = DocumentMetadataResponse.model_validate(doc)
        latest_job = DocumentJobResponse.model_validate(doc.jobs[0]) if doc.jobs else None
        return DocumentDetailResponse(**base.model_dump(), latest_job=latest_job)

    async def delete_document(
        self,
        *,
        db: AsyncSession,
        user_id: UUID,
        document_id: UUID,
    ) -> DocumentDeleteResponse:
        stmt = select(Document).where(Document.id == document_id, Document.user_id == user_id)
        doc = (await db.execute(stmt)).scalar_one_or_none()
        if doc is None:
            raise NotFoundError("Document not found.")
        if doc.status in {DocumentStatus.PENDING, DocumentStatus.PROCESSING}:
            raise ConflictError(
                "Cannot delete a document while ingestion is currently in progress."
            )
        await self.vector_store.delete_document_chunks(
            user_id=user_id, document_id=document_id
        )
        file_deleted = await self.storage.delete(doc.storage_key)
        await db.delete(doc)
        await db.commit()
        return DocumentDeleteResponse(
            document_id=document_id,
            deleted=True,
            vectors_deleted=True,
            file_deleted=file_deleted,
        )
