"""Document ingestion orchestration with safe background processing and rollback."""

import asyncio
import logging
import uuid
from uuid import UUID

from fastapi import UploadFile
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.core.exceptions import DocumentExtractionError, UpstreamProviderError
from app.ingestion.chunker import chunk_document
from app.ingestion.extractors import extract_document
from app.providers.base import EmbeddingProvider
from app.repositories.document_repo import DocumentRepository
from app.schemas.documents import DocumentStatus, DocumentUploadResponse, FileType
from app.storage.base import StorageBackend
from app.storage.local import detect_and_validate_file_type
from app.vectorstore.qdrant_store import QdrantVectorStore

logger = logging.getLogger(__name__)


class IngestionService:
    """Coordinates file validation, raw storage, extraction, embedding, and indexing."""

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

    async def stage_upload(
        self,
        *,
        db: AsyncSession,
        user_id: UUID,
        upload_file: UploadFile,
    ) -> DocumentUploadResponse:
        """Validate, store raw file, create DB records, and return upload metadata."""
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

        repo = DocumentRepository(db)
        try:
            doc, job = await repo.create_document_with_job(
                document_id=document_id,
                user_id=user_id,
                original_filename=safe_filename,
                storage_key=stored.storage_key,
                file_type=file_type.value,
                file_size_bytes=stored.file_size_bytes,
                sha256_hash=stored.sha256_hash,
            )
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
        """Execute full extraction -> chunking -> embedding -> Qdrant upsert in background."""
        vectors_upserted = False
        async with self.session_factory() as db:
            repo = DocumentRepository(db)
            doc, job = await repo.get_document_and_job_internal(document_id, job_id)
            if doc is None or job is None:
                logger.warning("Skipping missing document/job doc=%s job=%s", document_id, job_id)
                return

            user_id = doc.user_id
            try:
                await repo.mark_processing(doc, job, stage="EXTRACTING")
                await db.commit()

                raw_bytes = await self.storage.read_bytes(doc.storage_key)
                extracted = await asyncio.to_thread(
                    extract_document,
                    raw_bytes,
                    FileType(doc.file_type),
                    max_pdf_pages=self.settings.max_pdf_pages,
                )

                await repo.update_job_stage(job, "CHUNKING")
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

                await repo.update_job_stage(job, "EMBEDDING")
                await db.commit()

                all_vectors: list[list[float]] = []
                batch_size = self.settings.embedding_batch_size
                texts = [c.content for c in chunks]
                for start in range(0, len(texts), batch_size):
                    batch = texts[start : start + batch_size]
                    batch_vectors = await self.embedding_provider.embed_documents(
                        batch, title=doc.original_filename
                    )
                    all_vectors.extend(batch_vectors)

                await repo.update_job_stage(job, "INDEXING")
                await db.commit()

                await self.vector_store.upsert_chunks(
                    user_id=user_id,
                    document_id=doc.id,
                    filename=doc.original_filename,
                    chunks=chunks,
                    vectors=all_vectors,
                )
                vectors_upserted = True

                await repo.mark_completed(
                    doc,
                    job,
                    page_count=extracted.page_count,
                    chunk_count=len(chunks),
                    embedding_model=self.embedding_provider.model_name,
                    embedding_dimension=self.embedding_provider.dimension,
                )
                await db.commit()
                logger.info(
                    "Ingestion completed document_id=%s pages=%d chunks=%d",
                    doc.id,
                    extracted.page_count,
                    len(chunks),
                )
            except DocumentExtractionError as exc:
                await db.rollback()
                await repo.mark_failed(
                    doc,
                    job,
                    error_code=exc.code,
                    error_message=exc.message,
                )
                await db.commit()
                logger.warning(
                    "Ingestion extraction rejected document_id=%s code=%s",
                    document_id,
                    exc.code,
                )
            except UpstreamProviderError as exc:
                await db.rollback()
                if vectors_upserted:
                    await self._compensate_vectors(user_id=user_id, document_id=document_id)
                await repo.mark_failed(
                    doc,
                    job,
                    error_code=exc.code,
                    error_message=exc.message,
                )
                await db.commit()
                logger.error(
                    "Ingestion upstream failure document_id=%s code=%s",
                    document_id,
                    exc.code,
                )
            except Exception as exc:
                await db.rollback()
                if vectors_upserted:
                    await self._compensate_vectors(user_id=user_id, document_id=document_id)
                await repo.mark_failed(
                    doc,
                    job,
                    error_code="INGESTION_FAILED",
                    error_message="Unexpected error during document ingestion.",
                    error_detail=type(exc).__name__,
                )
                await db.commit()
                logger.exception("Unexpected ingestion failure document_id=%s", document_id)

    async def _compensate_vectors(self, *, user_id: UUID, document_id: UUID) -> None:
        """Delete partial Qdrant points if DB finalization fails."""
        try:
            await self.vector_store.delete_document_chunks(
                user_id=user_id, document_id=document_id
            )
        except Exception:
            logger.exception(
                "Compensating vector cleanup failed for document_id=%s", document_id
            )
