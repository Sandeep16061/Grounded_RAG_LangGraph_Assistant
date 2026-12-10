"""Chat session and RAG question-answering endpoints."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import User
from app.deps import get_chat_service, get_db_session, require_standard_user
from app.schemas.chat import (
    AskQuestionRequest,
    AskQuestionResponse,
    ChatSessionDetailResponse,
    ChatSessionResponse,
    CreateSessionRequest,
)
from app.services.chat import ChatService

router = APIRouter(prefix="/chat", tags=["Chat"])


@router.post(
    "/sessions",
    response_model=ChatSessionResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_chat_session(
    payload: CreateSessionRequest,
    current_user: Annotated[User, Depends(require_standard_user)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
    chat_service: Annotated[ChatService, Depends(get_chat_service)],
) -> ChatSessionResponse:
    """Create a new conversation session for the authenticated user."""
    return await chat_service.create_session(
        db=db,
        user_id=current_user.id,
        title=payload.title,
    )


@router.get("/sessions/{session_id}", response_model=ChatSessionDetailResponse)
async def get_chat_session(
    session_id: UUID,
    current_user: Annotated[User, Depends(require_standard_user)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
    chat_service: Annotated[ChatService, Depends(get_chat_service)],
) -> ChatSessionDetailResponse:
    """Retrieve a user-owned chat session with messages and citations."""
    detail = await chat_service.get_session_detail(
        db=db,
        user_id=current_user.id,
        session_id=session_id,
    )
    for msg in detail.messages:
        msg.node_trace = []
        msg.prediction_context = None
    return detail


@router.post("/ask", response_model=AskQuestionResponse)
async def ask_question(
    request: Request,
    payload: AskQuestionRequest,
    current_user: Annotated[User, Depends(require_standard_user)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
    chat_service: Annotated[ChatService, Depends(get_chat_service)],
) -> AskQuestionResponse:
    """Ask a grounded question over the authenticated user's uploaded documents."""
    request_id = getattr(request.state, "request_id", None)
    resp = await chat_service.ask_question(
        db=db,
        user_id=current_user.id,
        payload=payload,
        request_id=request_id,
    )
    # Standard users receive answers & citations without internal execution traces
    resp.node_trace = []
    resp.prediction_context = None
    return resp
