"""Document upload, listing, status inspection, and deletion endpoints."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, File, Query, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import (
    get_current_user,
    get_db_session,
    get_document_service,
    get_ingestion_service,
)
from app.db.models import User
from app.schemas.documents import (
    DocumentDeleteResponse,
    DocumentDetailResponse,
    DocumentListResponse,
    DocumentStatus,
    DocumentUploadResponse,
)
from app.services.document_service import DocumentService
from app.services.ingestion_service import IngestionService

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: Annotated[UploadFile, File(...)],
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
    ingestion_service: Annotated[IngestionService, Depends(get_ingestion_service)],
) -> DocumentUploadResponse:
    """Validate and accept a PDF, DOCX, or TXT file for background indexing."""
    staged = await ingestion_service.stage_upload(
        db=db,
        user_id=current_user.id,
        upload_file=file,
    )
    background_tasks.add_task(
        ingestion_service.process_document_job,
        staged.document_id,
        staged.job_id,
    )
    return staged


@router.get("", response_model=DocumentListResponse)
async def list_documents(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
    document_service: Annotated[DocumentService, Depends(get_document_service)],
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
    doc_status: Annotated[DocumentStatus | None, Query(alias="status")] = None,
) -> DocumentListResponse:
    """List documents owned by the authenticated user."""
    return await document_service.list_documents(
        db=db,
        user_id=current_user.id,
        limit=limit,
        offset=offset,
        status=doc_status,
    )


@router.get("/{document_id}", response_model=DocumentDetailResponse)
async def get_document(
    document_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
    document_service: Annotated[DocumentService, Depends(get_document_service)],
) -> DocumentDetailResponse:
    """Get document metadata and latest ingestion job status."""
    return await document_service.get_document_detail(
        db=db,
        user_id=current_user.id,
        document_id=document_id,
    )


@router.delete("/{document_id}", response_model=DocumentDeleteResponse)
async def delete_document(
    document_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
    document_service: Annotated[DocumentService, Depends(get_document_service)],
) -> DocumentDeleteResponse:
    """Delete a document, its stored raw file, and its Qdrant vectors."""
    return await document_service.delete_document(
        db=db,
        user_id=current_user.id,
        document_id=document_id,
    )
