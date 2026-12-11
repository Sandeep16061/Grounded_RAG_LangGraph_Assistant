"""Application business services: AuthService, DocumentService, ChatService, AdminService."""

import asyncio
import json
import logging
import re
import uuid
from collections import Counter
from pathlib import Path
from typing import Any
from uuid import UUID

from fastapi import UploadFile
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload

from app.core import (
    AuthenticationError,
    ConflictError,
    DocumentExtractionError,
    NotFoundError,
    Settings,
    UpstreamProviderError,
    ValidationError,
    hash_api_key,
    hash_password,
    redact_secrets,
    user_id_ctx,
    verify_password,
)
from app.models import (
    AdminLogDetailResponse,
    AdminLogListResponse,
    AdminUserListResponse,
    AdminUserSummary,
    AskQuestionRequest,
    AskQuestionResponse,
    ChatCitation,
    ChatMessage,
    ChatMode,
    ChatSession,
    ChatSessionDetailResponse,
    ChatSessionResponse,
    CitationCreateInput,
    CitationSchema,
    Document,
    DocumentDeleteResponse,
    DocumentDetailResponse,
    DocumentJobResponse,
    DocumentListResponse,
    DocumentMetadataResponse,
    DocumentProcessingJob,
    DocumentStatus,
    DocumentUploadResponse,
    FileType,
    JobStatus,
    LogEntrySummary,
    MessageRole,
    PredictionContextSchema,
    ResponseMode,
    User,
    UserRole,
    utc_now,
)
from app.rag import EmbeddingProvider, RAGPipeline
from app.storage import (
    QdrantVectorStore,
    StorageBackend,
    chunk_document,
    detect_and_validate_file_type,
    extract_document,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. AuthService (Signup, Login, API-Key Lookup, Bootstrap)
# ---------------------------------------------------------------------------


class AuthService:
    """User account registration, authentication, and development seeding."""

    @staticmethod
    async def get_by_id(db: AsyncSession, user_id: UUID) -> User | None:
        stmt = select(User).where(User.id == user_id, User.is_active.is_(True))
        return (await db.execute(stmt)).scalar_one_or_none()

    @staticmethod
    async def get_by_email(db: AsyncSession, email: str) -> User | None:
        stmt = select(User).where(User.email == email.strip().lower())
        return (await db.execute(stmt)).scalar_one_or_none()

    @staticmethod
    async def get_by_api_key(db: AsyncSession, raw_api_key: str) -> User | None:
        key_hash = hash_api_key(raw_api_key)
        stmt = select(User).where(User.api_key_hash == key_hash, User.is_active.is_(True))
        return (await db.execute(stmt)).scalar_one_or_none()

    @staticmethod
    async def ensure_api_user(
        db: AsyncSession,
        *,
        email: str,
        raw_api_key: str | None = None,
        password: str | None = None,
        full_name: str | None = None,
        role: str = UserRole.USER,
    ) -> User:
        normalized = email.strip().lower()
        existing = await AuthService.get_by_email(db, normalized)
        key_hash = hash_api_key(raw_api_key) if raw_api_key else None
        if existing is not None:
            changed = False
            if key_hash and existing.api_key_hash != key_hash:
                existing.api_key_hash = key_hash
                changed = True
            if password and not existing.password_hash:
                existing.password_hash = hash_password(password)
                changed = True
            if role == UserRole.ADMIN and existing.role != UserRole.ADMIN:
                existing.role = UserRole.ADMIN
                changed = True
            if full_name and not existing.full_name:
                existing.full_name = full_name
                changed = True
            if changed:
                await db.flush()
            return existing

        user = User(
            email=normalized,
            full_name=full_name,
            role=role,
            password_hash=hash_password(password) if password else None,
            api_key_hash=key_hash,
            is_active=True,
        )
        db.add(user)
        await db.flush()
        return user

    @staticmethod
    async def bootstrap_dev_accounts(db: AsyncSession, settings: Settings) -> None:
        await AuthService.ensure_api_user(
            db,
            email=settings.dev_bootstrap_email,
            raw_api_key=settings.dev_bootstrap_api_key.get_secret_value(),
            password=settings.dev_bootstrap_password.get_secret_value(),
            full_name="Standard User",
            role=UserRole.USER,
        )
        await AuthService.ensure_api_user(
            db,
            email=settings.admin_bootstrap_email,
            password=settings.admin_bootstrap_password.get_secret_value(),
            full_name="System Admin",
            role=UserRole.ADMIN,
        )

    @staticmethod
    async def register_user(
        db: AsyncSession, *, email: str, password: str, full_name: str | None = None
    ) -> User:
        normalized = email.strip().lower()
        if await AuthService.get_by_email(db, normalized) is not None:
            raise ConflictError("An account with this email already exists.")
        user = User(
            email=normalized,
            full_name=full_name,
            role=UserRole.USER,
            password_hash=hash_password(password),
            is_active=True,
        )
        db.add(user)
        await db.flush()
        await db.commit()
        user_id_ctx.set(str(user.id))
        logger.info("Registered new user email=%s role=%s", user.email, user.role)
        return user

    @staticmethod
    async def authenticate_user(db: AsyncSession, *, email: str, password: str) -> User:
        user = await AuthService.get_by_email(db, email)
        if user is None or not user.is_active or not verify_password(password, user.password_hash):
            logger.warning("Failed login attempt for email=%s", email.strip().lower())
            raise AuthenticationError("Invalid email or password.")
        user_id_ctx.set(str(user.id))
        logger.info("User logged in email=%s role=%s", user.email, user.role)
        return user


# ---------------------------------------------------------------------------
# 2. DocumentService (Upload Validation, Ingestion, List, Detail, Delete)
# ---------------------------------------------------------------------------


class DocumentService:
    """Coordinates document ingestion, status tracking, and cross-store deletion."""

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
            Document.user_id == user_id, Document.status == DocumentStatus.COMPLETED
        )
        if requested_ids is not None:
            stmt = stmt.where(Document.id.in_(requested_ids))
        return list((await db.execute(stmt)).scalars().all())

    @staticmethod
    async def get_user_existing_document_ids(
        db: AsyncSession, user_id: UUID, requested_ids: list[UUID]
    ) -> set[UUID]:
        stmt = select(Document.id).where(
            Document.user_id == user_id, Document.id.in_(requested_ids)
        )
        return set((await db.execute(stmt)).scalars().all())

    @staticmethod
    async def mark_stale_jobs_failed(db: AsyncSession) -> int:
        now = utc_now()
        res_doc = await db.execute(
            update(Document)
            .where(Document.status.in_([DocumentStatus.PENDING, DocumentStatus.PROCESSING]))
            .values(
                status=DocumentStatus.FAILED,
                error_code="WORKER_INTERRUPTED",
                error_message="Server restarted before document ingestion completed.",
                updated_at=now,
            )
        )
        await db.execute(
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
        await db.flush()
        return int(getattr(res_doc, "rowcount", 0) or 0)

    async def stage_upload(
        self, *, db: AsyncSession, user_id: UUID, upload_file: UploadFile
    ) -> DocumentUploadResponse:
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
                document_id=document_id, status=JobStatus.QUEUED, stage="QUEUED", attempt_count=1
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
        vectors_upserted = False
        async with self.session_factory() as db:
            doc = await db.get(Document, document_id)
            job = await db.get(DocumentProcessingJob, job_id)
            if doc is None or job is None:
                return
            user_id = doc.user_id
            try:
                now = utc_now()
                doc.status, doc.updated_at = DocumentStatus.PROCESSING, now
                job.status, job.stage = JobStatus.PROCESSING, "EXTRACTING"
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
                        "EMPTY_DOCUMENT", "No non-empty chunks were produced from document."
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
                doc.page_count, doc.chunk_count = extracted.page_count, len(chunks)
                doc.embedding_model = self.embedding_provider.model_name
                doc.embedding_dimension = self.embedding_provider.dimension
                doc.error_code = doc.error_message = None
                doc.updated_at = done_at
                job.status, job.stage, job.finished_at = JobStatus.COMPLETED, "INDEXED", done_at
                await db.commit()
                logger.info(
                    "Ingestion completed document_id=%s pages=%d chunks=%d",
                    doc.id,
                    extracted.page_count,
                    len(chunks),
                )
            except (DocumentExtractionError, UpstreamProviderError) as exc:
                await db.rollback()
                if vectors_upserted:
                    await self._compensate_vectors(user_id=user_id, document_id=document_id)
                await self._mark_failed(db, doc, job, exc.code, exc.message)
                logger.warning("Ingestion rejected/failed doc=%s code=%s", document_id, exc.code)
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
        doc.status, doc.error_code, doc.error_message, doc.updated_at = (
            DocumentStatus.FAILED,
            error_code[:64],
            error_message[:512],
            now,
        )
        job.status, job.stage = JobStatus.FAILED, "FAILED"
        job.error_code, job.error_detail, job.finished_at = (
            error_code[:64],
            error_detail or error_message,
            now,
        )
        await db.commit()

    async def _compensate_vectors(self, *, user_id: UUID, document_id: UUID) -> None:
        try:
            await self.vector_store.delete_document_chunks(
                user_id=user_id, document_id=document_id
            )
        except Exception:
            logger.exception("Compensating vector cleanup failed doc=%s", document_id)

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
        self, *, db: AsyncSession, user_id: UUID, document_id: UUID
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
        self, *, db: AsyncSession, user_id: UUID, document_id: UUID
    ) -> DocumentDeleteResponse:
        stmt = select(Document).where(Document.id == document_id, Document.user_id == user_id)
        doc = (await db.execute(stmt)).scalar_one_or_none()
        if doc is None:
            raise NotFoundError("Document not found.")
        if doc.status in {DocumentStatus.PENDING, DocumentStatus.PROCESSING}:
            raise ConflictError(
                "Cannot delete a document while ingestion is currently in progress."
            )
        await self.vector_store.delete_document_chunks(user_id=user_id, document_id=document_id)
        file_deleted = await self.storage.delete(doc.storage_key)
        await db.delete(doc)
        await db.commit()
        return DocumentDeleteResponse(
            document_id=document_id,
            deleted=True,
            vectors_deleted=True,
            file_deleted=file_deleted,
        )


# ---------------------------------------------------------------------------
# 3. ChatService (Sessions, History & RAG Orchestration)
# ---------------------------------------------------------------------------


class ChatService:
    """Manages user chat sessions, scope checks, and grounded RAG Q&A."""

    def __init__(self, *, settings: Settings, rag_pipeline: RAGPipeline) -> None:
        self.settings = settings
        self.rag_pipeline = rag_pipeline

    @staticmethod
    async def _get_user_session(
        db: AsyncSession, session_id: UUID, user_id: UUID, *, include_messages: bool = False
    ) -> ChatSession | None:
        stmt = select(ChatSession).where(
            ChatSession.id == session_id, ChatSession.user_id == user_id
        )
        if include_messages:
            stmt = stmt.options(
                selectinload(ChatSession.messages).selectinload(ChatMessage.citations)
            )
        return (await db.execute(stmt)).scalar_one_or_none()

    @staticmethod
    async def _get_recent_messages(
        db: AsyncSession, session_id: UUID, limit: int
    ) -> list[ChatMessage]:
        if limit <= 0:
            return []
        stmt = (
            select(ChatMessage)
            .where(ChatMessage.session_id == session_id)
            .order_by(ChatMessage.created_at.desc())
            .limit(limit)
        )
        rows = list((await db.execute(stmt)).scalars().all())
        rows.reverse()
        return rows

    @staticmethod
    async def _add_turn(
        db: AsyncSession,
        *,
        chat_session: ChatSession,
        question: str,
        answer: str,
        is_grounded: bool,
        response_mode: str,
        model_used: str,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        latency_ms: int,
        citations: list[CitationCreateInput],
        web_sources: list[dict[str, Any]] | None = None,
        node_trace: list[str] | None = None,
        prediction_context: dict[str, Any] | None = None,
        verification_report: dict[str, Any] | None = None,
    ) -> ChatMessage:
        now = utc_now()
        user_msg = ChatMessage(
            session_id=chat_session.id, role=MessageRole.USER, content=question, created_at=now
        )
        assistant_msg = ChatMessage(
            session_id=chat_session.id,
            role=MessageRole.ASSISTANT,
            content=answer,
            is_grounded=is_grounded,
            response_mode=response_mode,
            web_sources=web_sources or [],
            node_trace=node_trace or [],
            prediction_context=prediction_context,
            verification_report=verification_report,
            model_used=model_used,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
        )
        db.add(user_msg)
        db.add(assistant_msg)
        await db.flush()
        for cite in citations:
            db.add(
                ChatCitation(
                    message_id=assistant_msg.id,
                    document_id=cite.document_id,
                    document_filename=cite.document_filename,
                    chunk_index=cite.chunk_index,
                    page_number=cite.page_number,
                    section_title=cite.section_title,
                    similarity_score=cite.similarity_score,
                    excerpt=cite.excerpt,
                )
            )
        if not chat_session.title:
            chat_session.title = question[:80].strip()
        chat_session.updated_at = utc_now()
        await db.flush()
        return assistant_msg

    async def create_session(
        self, *, db: AsyncSession, user_id: UUID, title: str | None = None
    ) -> ChatSessionResponse:
        chat_session = ChatSession(user_id=user_id, title=title)
        db.add(chat_session)
        await db.commit()
        await db.refresh(chat_session)
        return ChatSessionResponse.model_validate(chat_session)

    async def get_session_detail(
        self, *, db: AsyncSession, user_id: UUID, session_id: UUID
    ) -> ChatSessionDetailResponse:
        chat_session = await self._get_user_session(db, session_id, user_id, include_messages=True)
        if chat_session is None:
            raise NotFoundError("Chat session not found.")
        return ChatSessionDetailResponse.model_validate(chat_session)

    async def ask_question(
        self,
        *,
        db: AsyncSession,
        user_id: UUID,
        payload: AskQuestionRequest,
        request_id: str | None = None,
    ) -> AskQuestionResponse:
        if payload.session_id is not None:
            chat_session = await self._get_user_session(db, payload.session_id, user_id)
            if chat_session is None:
                raise NotFoundError("Chat session not found.")
        else:
            chat_session = ChatSession(user_id=user_id)
            db.add(chat_session)
            await db.flush()

        ready_doc_ids: list[UUID] | None = None
        has_documents = True
        if payload.document_ids is not None:
            if not payload.document_ids:
                raise ValidationError("document_ids cannot be an empty list when provided.")
            owned_ids = await DocumentService.get_user_existing_document_ids(
                db, user_id, payload.document_ids
            )
            if len(owned_ids) != len(payload.document_ids):
                raise NotFoundError("One or more specified documents were not found.")
            ready_doc_ids = await DocumentService.get_user_ready_document_ids(
                db, user_id, payload.document_ids
            )
            if not ready_doc_ids:
                raise ValidationError(
                    "None of the specified documents have completed ingestion yet.",
                    code="DOCUMENTS_NOT_READY",
                )
        else:
            has_documents = bool(await DocumentService.get_user_ready_document_ids(db, user_id))
            if not has_documents and payload.chat_mode == ChatMode.STRICT_DOCS:
                empty_ctx = PredictionContextSchema(
                    chat_mode=payload.chat_mode,
                    embedding_model=self.rag_pipeline.embedding_provider.model_name,
                    llm_model="abstention-no-documents",
                    top_k=payload.top_k,
                    min_similarity_score=self.settings.min_similarity_score,
                    history_messages_used=0,
                    prompt_tokens=0,
                    completion_tokens=0,
                )
                msg = await self._add_turn(
                    db,
                    chat_session=chat_session,
                    question=payload.question,
                    answer=(
                        "You do not have any processed documents available yet. "
                        "Please upload a PDF, DOCX, or TXT file and wait for indexing."
                    ),
                    is_grounded=False,
                    response_mode=ResponseMode.ABSTAINED.value,
                    model_used="abstention-no-documents",
                    prompt_tokens=0,
                    completion_tokens=0,
                    latency_ms=0,
                    citations=[],
                    prediction_context=empty_ctx.model_dump(mode="json"),
                )
                await db.commit()
                return AskQuestionResponse(
                    session_id=chat_session.id,
                    message_id=msg.id,
                    answer=msg.content,
                    is_grounded=False,
                    response_mode=ResponseMode.ABSTAINED,
                    citations=[],
                    prediction_context=empty_ctx,
                    model_used="abstention-no-documents",
                    prompt_tokens=0,
                    completion_tokens=0,
                    latency_ms=0,
                    request_id=request_id,
                )

        history = await self._get_recent_messages(
            db, chat_session.id, limit=self.settings.max_history_turns * 2
        )
        rag_res = await self.rag_pipeline.answer_question(
            user_id=user_id,
            question=payload.question,
            document_ids=ready_doc_ids,
            top_k=payload.top_k,
            history=history,
            chat_mode=payload.chat_mode,
            has_documents=has_documents,
            enable_web_search=payload.enable_web_search,
        )
        assistant_msg = await self._add_turn(
            db,
            chat_session=chat_session,
            question=payload.question,
            answer=rag_res.answer,
            is_grounded=rag_res.is_grounded,
            response_mode=rag_res.response_mode.value,
            model_used=rag_res.model_used,
            prompt_tokens=rag_res.prompt_tokens,
            completion_tokens=rag_res.completion_tokens,
            latency_ms=rag_res.latency_ms,
            citations=rag_res.citations,
            web_sources=[w.model_dump(mode="json") for w in rag_res.web_sources],
            node_trace=rag_res.node_trace,
            prediction_context=rag_res.prediction_context.model_dump(mode="json"),
            verification_report=(
                rag_res.verification_report.model_dump(mode="json")
                if rag_res.verification_report is not None
                else None
            ),
        )
        await db.commit()

        return AskQuestionResponse(
            session_id=chat_session.id,
            message_id=assistant_msg.id,
            answer=rag_res.answer,
            is_grounded=rag_res.is_grounded,
            response_mode=rag_res.response_mode,
            citations=[
                CitationSchema(
                    document_id=c.document_id,
                    filename=c.document_filename,
                    page_number=c.page_number,
                    section_title=c.section_title,
                    chunk_index=c.chunk_index,
                    score=c.similarity_score,
                    excerpt=c.excerpt,
                )
                for c in rag_res.citations
            ],
            web_sources=rag_res.web_sources,
            node_trace=rag_res.node_trace,
            prediction_context=rag_res.prediction_context,
            verification_report=rag_res.verification_report,
            model_used=rag_res.model_used,
            prompt_tokens=rag_res.prompt_tokens,
            completion_tokens=rag_res.completion_tokens,
            latency_ms=rag_res.latency_ms,
            request_id=request_id,
        )


# ---------------------------------------------------------------------------
# 4. AdminService (Users Directory & All/Individual Log Inspection)
# ---------------------------------------------------------------------------

_LOG_ID_RE = re.compile(r"^([A-Za-z0-9_.\-]+):(\d+)$")


class AdminService:
    """Admin-only user listing and structured redacted log inspection."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def list_users(self, db: AsyncSession) -> AdminUserListResponse:
        doc_sub = (
            select(Document.user_id, func.count(Document.id).label("doc_count"))
            .group_by(Document.user_id)
            .subquery()
        )
        sess_sub = (
            select(ChatSession.user_id, func.count(ChatSession.id).label("sess_count"))
            .group_by(ChatSession.user_id)
            .subquery()
        )
        stmt = (
            select(
                User,
                func.coalesce(doc_sub.c.doc_count, 0),
                func.coalesce(sess_sub.c.sess_count, 0),
            )
            .outerjoin(doc_sub, doc_sub.c.user_id == User.id)
            .outerjoin(sess_sub, sess_sub.c.user_id == User.id)
            .order_by(User.created_at.asc())
        )
        rows = (await db.execute(stmt)).all()
        items = [
            AdminUserSummary(
                user_id=user.id,
                email=user.email,
                full_name=user.full_name,
                role=UserRole(user.role),
                is_active=user.is_active,
                document_count=int(dc),
                session_count=int(sc),
                created_at=user.created_at,
            )
            for user, dc, sc in rows
        ]
        return AdminUserListResponse(items=items, total=len(items))

    def _collect_log_files(self) -> list[Path]:
        primary = Path(self.settings.log_file_path)
        files = [primary] if primary.exists() else []
        for idx in range(1, self.settings.log_backup_count + 1):
            rotated = Path(f"{primary}.{idx}")
            if rotated.exists():
                files.append(rotated)
        return files

    async def _load_all_entries(self, db: AsyncSession) -> list[tuple[LogEntrySummary, str]]:
        user_rows = (await db.execute(select(User.id, User.email))).all()
        email_map = {str(uid): email for uid, email in user_rows}
        entries: list[tuple[LogEntrySummary, str]] = []
        base_keys = {"ts", "level", "logger", "request_id", "user_id", "message"}

        for path in self._collect_log_files():
            for idx, line in enumerate(
                path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1
            ):
                if not line.strip():
                    continue
                safe_raw = redact_secrets(line.rstrip("\r\n"))
                extra: dict[str, Any] = {}
                try:
                    data = json.loads(safe_raw)
                    if not isinstance(data, dict):
                        raise ValueError("not dict")
                    ts = str(data.get("ts") or "")
                    level = str(data.get("level") or "INFO").upper()
                    logger_name = str(data.get("logger") or "-")
                    request_id = str(data.get("request_id") or "-")
                    user_id = str(data.get("user_id") or "-")
                    msg = redact_secrets(str(data.get("message") or ""))
                    for k, v in data.items():
                        if k not in base_keys:
                            extra[k] = redact_secrets(v) if isinstance(v, str) else v
                except Exception:
                    ts, level, logger_name, request_id, user_id, msg = (
                        "",
                        "INFO",
                        "raw",
                        "-",
                        "-",
                        safe_raw,
                    )

                entries.append(
                    (
                        LogEntrySummary(
                            log_id=f"{path.name}:{idx}",
                            source_file=path.name,
                            line_number=idx,
                            ts=ts,
                            level=level,
                            logger=logger_name,
                            request_id=request_id,
                            user_id=user_id,
                            user_email=email_map.get(user_id),
                            message=msg,
                            extra_fields=extra,
                        ),
                        safe_raw,
                    )
                )
        entries.sort(key=lambda item: (item[0].ts, item[0].line_number), reverse=True)
        return entries

    async def list_logs(
        self,
        db: AsyncSession,
        *,
        level: str | None = None,
        user_id: str | None = None,
        request_id: str | None = None,
        search: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> AdminLogListResponse:
        all_entries = await self._load_all_entries(db)
        level_counts: Counter[str] = Counter(e.level for e, _ in all_entries)
        lvl = level.strip().upper() if level and level.strip().upper() != "ALL" else None
        uid = user_id.strip() if user_id and user_id.strip() else None
        rid = request_id.strip() if request_id and request_id.strip() else None
        q = search.strip().lower() if search and search.strip() else None

        filtered = [
            e
            for e, _ in all_entries
            if (not lvl or e.level == lvl)
            and (not uid or e.user_id == uid)
            and (not rid or rid in e.request_id)
            and (
                not q
                or q
                in f"{e.message} {e.logger} {e.request_id} {e.user_email or ''} {e.user_id}".lower()
            )
        ]
        return AdminLogListResponse(
            items=filtered[offset : offset + limit],
            total=len(filtered),
            log_file=self.settings.log_file_path,
            level_counts=dict(level_counts),
        )

    async def get_log_detail(self, db: AsyncSession, *, log_id: str) -> AdminLogDetailResponse:
        match = _LOG_ID_RE.match(log_id.strip())
        if not match:
            raise NotFoundError("Invalid log entry identifier.")
        target_file, target_line = match.group(1), int(match.group(2))
        all_entries = await self._load_all_entries(db)
        found = next(
            (
                (e, raw)
                for e, raw in all_entries
                if e.source_file == target_file and e.line_number == target_line
            ),
            None,
        )
        if found is None:
            raise NotFoundError("Requested log entry was not found.")
        entry, raw_json = found
        correlated = (
            sorted(
                (e for e, _ in all_entries if e.request_id == entry.request_id),
                key=lambda e: (e.ts, e.line_number),
            )
            if entry.request_id not in {"", "-"}
            else []
        )
        return AdminLogDetailResponse(entry=entry, correlated_logs=correlated, raw_json=raw_json)
