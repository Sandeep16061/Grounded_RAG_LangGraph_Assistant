"""Repository for ChatSession, ChatMessage, and ChatCitation persistence."""

from dataclasses import dataclass
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.db.base import utc_now
from app.db.models import ChatCitation, ChatMessage, ChatSession
from app.schemas.chat import MessageRole


@dataclass(frozen=True)
class CitationCreateInput:
    """Typed citation payload prepared by the RAG pipeline."""

    document_id: UUID | None
    document_filename: str
    chunk_index: int
    page_number: int | None
    section_title: str | None
    similarity_score: float
    excerpt: str


class ChatRepository:
    """User-scoped SQL operations for conversation sessions and messages."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create_session(self, user_id: UUID, title: str | None = None) -> ChatSession:
        chat_session = ChatSession(user_id=user_id, title=title)
        self.session.add(chat_session)
        await self.session.flush()
        return chat_session

    async def get_user_session(
        self, session_id: UUID, user_id: UUID, *, include_messages: bool = False
    ) -> ChatSession | None:
        stmt = select(ChatSession).where(
            ChatSession.id == session_id,
            ChatSession.user_id == user_id,
        )
        if include_messages:
            stmt = stmt.options(
                selectinload(ChatSession.messages).selectinload(ChatMessage.citations)
            )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_recent_messages(
        self, session_id: UUID, limit: int = 8
    ) -> list[ChatMessage]:
        """Return up to `limit` most recent messages ordered oldest-to-newest."""
        if limit <= 0:
            return []
        stmt = (
            select(ChatMessage)
            .where(ChatMessage.session_id == session_id)
            .order_by(ChatMessage.created_at.desc())
            .limit(limit)
        )
        rows = list((await self.session.execute(stmt)).scalars().all())
        rows.reverse()
        return rows

    async def add_turn(
        self,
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
        """Persist both the user message and assistant message + citations atomically."""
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
        self.session.add(user_msg)
        self.session.add(assistant_msg)
        await self.session.flush()

        for cite in citations:
            self.session.add(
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
        await self.session.flush()
        return assistant_msg
