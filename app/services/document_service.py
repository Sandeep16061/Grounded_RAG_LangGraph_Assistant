"""Document listing, status lookup, and cross-store deletion service."""

from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import ConflictError, NotFoundError
from app.repositories.document_repo import DocumentRepository
from app.schemas.documents import (
    DocumentDeleteResponse,
    DocumentDetailResponse,
    DocumentJobResponse,
    DocumentListResponse,
    DocumentMetadataResponse,
    DocumentStatus,
)
from app.storage.base import StorageBackend
from app.vectorstore.qdrant_store import QdrantVectorStore


class DocumentService:
    """User-scoped document query and consistent deletion across stores."""

    def __init__(
        self,
        *,
        storage: StorageBackend,
        vector_store: QdrantVectorStore,
    ) -> None:
        self.storage = storage
        self.vector_store = vector_store

    async def list_documents(
        self,
        *,
        db: AsyncSession,
        user_id: UUID,
        limit: int = 20,
        offset: int = 0,
        status: DocumentStatus | None = None,
    ) -> DocumentListResponse:
        repo = DocumentRepository(db)
        docs, total = await repo.list_user_documents(
            user_id=user_id, limit=limit, offset=offset, status=status
        )
        return DocumentListResponse(
            items=[DocumentMetadataResponse.model_validate(d) for d in docs],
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
        repo = DocumentRepository(db)
        doc = await repo.get_user_document(document_id, user_id, include_jobs=True)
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
        repo = DocumentRepository(db)
        doc = await repo.get_user_document(document_id, user_id)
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
        await repo.delete_document(doc)
        await db.commit()

        return DocumentDeleteResponse(
            document_id=document_id,
            deleted=True,
            vectors_deleted=True,
            file_deleted=file_deleted,
        )
