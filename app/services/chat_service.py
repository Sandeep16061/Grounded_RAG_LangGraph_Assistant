"""Chat session and grounded Q&A service."""

from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.exceptions import NotFoundError, ValidationError
from app.rag.pipeline import RAGPipeline
from app.repositories.chat_repo import ChatRepository
from app.repositories.document_repo import DocumentRepository
from app.schemas.chat import (
    AskQuestionRequest,
    AskQuestionResponse,
    ChatMode,
    ChatSessionDetailResponse,
    ChatSessionResponse,
    CitationSchema,
    PredictionContextSchema,
    ResponseMode,
)


class ChatService:
    """Manages user chat sessions, scope checks, and grounded RAG Q&A."""

    def __init__(self, *, settings: Settings, rag_pipeline: RAGPipeline) -> None:
        self.settings = settings
        self.rag_pipeline = rag_pipeline

    async def create_session(
        self,
        *,
        db: AsyncSession,
        user_id: UUID,
        title: str | None = None,
    ) -> ChatSessionResponse:
        repo = ChatRepository(db)
        chat_session = await repo.create_session(user_id=user_id, title=title)
        await db.commit()
        return ChatSessionResponse.model_validate(chat_session)

    async def get_session_detail(
        self,
        *,
        db: AsyncSession,
        user_id: UUID,
        session_id: UUID,
    ) -> ChatSessionDetailResponse:
        repo = ChatRepository(db)
        chat_session = await repo.get_user_session(
            session_id, user_id, include_messages=True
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
        chat_repo = ChatRepository(db)
        doc_repo = DocumentRepository(db)

        if payload.session_id is not None:
            chat_session = await chat_repo.get_user_session(payload.session_id, user_id)
            if chat_session is None:
                raise NotFoundError("Chat session not found.")
        else:
            chat_session = await chat_repo.create_session(user_id=user_id)

        ready_doc_ids: list[UUID] | None = None
        has_documents = True
        if payload.document_ids is not None:
            if not payload.document_ids:
                raise ValidationError("document_ids cannot be an empty list when provided.")
            owned_ids = await doc_repo.get_user_existing_document_ids(
                user_id, payload.document_ids
            )
            if len(owned_ids) != len(payload.document_ids):
                raise NotFoundError("One or more specified documents were not found.")
            ready_doc_ids = await doc_repo.get_user_ready_document_ids(
                user_id, payload.document_ids
            )
            if not ready_doc_ids:
                raise ValidationError(
                    "None of the specified documents have completed ingestion yet.",
                    code="DOCUMENTS_NOT_READY",
                )
        else:
            all_ready = await doc_repo.get_user_ready_document_ids(user_id)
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
                msg = await chat_repo.add_turn(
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

        history = await chat_repo.get_recent_messages(
            chat_session.id, limit=self.settings.max_history_turns * 2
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

        web_sources_dicts = [w.model_dump(mode="json") for w in rag_result.web_sources]
        pred_ctx_dict = rag_result.prediction_context.model_dump(mode="json")
        verify_dict = (
            rag_result.verification_report.model_dump(mode="json")
            if rag_result.verification_report is not None
            else None
        )
        assistant_msg = await chat_repo.add_turn(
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
            web_sources=web_sources_dicts,
            node_trace=rag_result.node_trace,
            prediction_context=pred_ctx_dict,
            verification_report=verify_dict,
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
