"""Chat session, conversation history, and LangGraph RAG orchestration service."""

from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.config import Settings
from app.db.base import utc_now
from app.db.models import ChatCitation, ChatMessage, ChatSession
from app.exceptions import NotFoundError, ValidationError
from app.rag.pipeline import RAGPipeline
from app.schemas.chat import (
    AskQuestionRequest,
    AskQuestionResponse,
    ChatMode,
    ChatSessionDetailResponse,
    ChatSessionResponse,
    CitationCreateInput,
    CitationSchema,
    MessageRole,
    PredictionContextSchema,
    ResponseMode,
)
from app.services.documents import DocumentService


class ChatService:
    """Manages user chat sessions, scope checks, and grounded RAG Q&A."""

    def __init__(self, *, settings: Settings, rag_pipeline: RAGPipeline) -> None:
        self.settings = settings
        self.rag_pipeline = rag_pipeline

    @staticmethod
    async def _get_user_session(
        db: AsyncSession,
        session_id: UUID,
        user_id: UUID,
        *,
        include_messages: bool = False,
    ) -> ChatSession | None:
        stmt = select(ChatSession).where(
            ChatSession.id == session_id,
            ChatSession.user_id == user_id,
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
            session_id=chat_session.id,
            role=MessageRole.USER,
            content=question,
            created_at=now,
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
        self,
        *,
        db: AsyncSession,
        user_id: UUID,
        title: str | None = None,
    ) -> ChatSessionResponse:
        chat_session = ChatSession(user_id=user_id, title=title)
        db.add(chat_session)
        await db.commit()
        await db.refresh(chat_session)
        return ChatSessionResponse.model_validate(chat_session)

    async def get_session_detail(
        self,
        *,
        db: AsyncSession,
        user_id: UUID,
        session_id: UUID,
    ) -> ChatSessionDetailResponse:
        chat_session = await self._get_user_session(
            db, session_id, user_id, include_messages=True
        )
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
            all_ready = await DocumentService.get_user_ready_document_ids(db, user_id)
            has_documents = bool(all_ready)
            if not has_documents and payload.chat_mode == ChatMode.STRICT_DOCS:
                empty_ctx = PredictionContextSchema(
                    chat_mode=payload.chat_mode,
                    embedding_model=self.rag_pipeline.embedding_provider.model_name,
                    llm_model="abstention-no-documents",
                    top_k=payload.top_k,
                    min_similarity_score=self.settings.min_similarity_score,
                    history_messages_used=0,
                    retrieved_chunks=[],
                    web_candidates=[],
                    prompt_tokens=0,
                    completion_tokens=0,
                )
                msg = await self._add_turn(
                    db,
                    chat_session=chat_session,
                    question=payload.question,
                    answer=(
                        "You do not have any processed documents available yet. "
                        "Please upload a PDF, DOCX, or TXT file and wait for indexing to complete."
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

        rag_result = await self.rag_pipeline.answer_question(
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
            answer=rag_result.answer,
            is_grounded=rag_result.is_grounded,
            response_mode=rag_result.response_mode.value,
            model_used=rag_result.model_used,
            prompt_tokens=rag_result.prompt_tokens,
            completion_tokens=rag_result.completion_tokens,
            latency_ms=rag_result.latency_ms,
            citations=rag_result.citations,
            web_sources=[w.model_dump(mode="json") for w in rag_result.web_sources],
            node_trace=rag_result.node_trace,
            prediction_context=rag_result.prediction_context.model_dump(mode="json"),
            verification_report=(
                rag_result.verification_report.model_dump(mode="json")
                if rag_result.verification_report is not None
                else None
            ),
        )
        await db.commit()

        citations_out = [
            CitationSchema(
                document_id=c.document_id,
                filename=c.document_filename,
                page_number=c.page_number,
                section_title=c.section_title,
                chunk_index=c.chunk_index,
                score=c.similarity_score,
                excerpt=c.excerpt,
            )
            for c in rag_result.citations
        ]
        return AskQuestionResponse(
            session_id=chat_session.id,
            message_id=assistant_msg.id,
            answer=rag_result.answer,
            is_grounded=rag_result.is_grounded,
            response_mode=rag_result.response_mode,
            citations=citations_out,
            web_sources=rag_result.web_sources,
            node_trace=rag_result.node_trace,
            prediction_context=rag_result.prediction_context,
            verification_report=rag_result.verification_report,
            model_used=rag_result.model_used,
            prompt_tokens=rag_result.prompt_tokens,
            completion_tokens=rag_result.completion_tokens,
            latency_ms=rag_result.latency_ms,
            request_id=request_id,
        )
