"""Chat session, message history, Q&A request, and citation schemas."""

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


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


class MessageRole(StrEnum):
    """Allowed chat message roles."""

    USER = "user"
    ASSISTANT = "assistant"


class ChatMode(StrEnum):
    """Controls how LangGraph routes across docs, web search, and conversational AI."""

    HYBRID = "hybrid"
    STRICT_DOCS = "strict_docs"
    WEB_ONLY = "web_only"
    GENERAL_CHAT = "general_chat"


class ResponseMode(StrEnum):
    """How an assistant message was produced."""

    GROUNDED = "grounded"
    WEB_GROUNDED = "web_grounded"
    HYBRID_GROUNDED = "hybrid_grounded"
    CHAT = "chat"
    ABSTAINED = "abstained"


class WebSourceSchema(BaseModel):
    """Verified external web search citation."""

    title: str
    url: str
    snippet: str = Field(max_length=600)


class RetrievedChunkPreviewSchema(BaseModel):
    """Retrieved document chunk passed into the LLM prompt (cited or uncited)."""

    chunk_ref: str
    document_id: UUID
    filename: str
    page_number: int | None = None
    section_title: str | None = None
    chunk_index: int = Field(ge=0)
    score: float = Field(ge=0.0, le=1.0)
    used_in_citation: bool
    excerpt: str = Field(max_length=500)


class WebCandidatePreviewSchema(BaseModel):
    """Web search result passed into the LLM prompt (cited or uncited)."""

    web_ref: str
    title: str
    url: str
    used_in_citation: bool
    snippet: str = Field(max_length=600)


class ClaimVerificationSchema(BaseModel):
    """Per-claim epistemic verification score against retrieved evidence."""

    claim: str
    status: Literal["verified", "synthesis", "unverified"]
    best_source_ref: str | None = None
    best_source_label: str | None = None
    alignment_score: float = Field(ge=0.0, le=1.0)


class ConflictAlertSchema(BaseModel):
    """Detected contradiction across multiple documents or docs vs. web."""

    topic_overlap: list[str] = Field(default_factory=list)
    source_a_ref: str
    source_b_ref: str
    detail: str


class VerificationReportSchema(BaseModel):
    """Claim-level faithfulness and cross-source contradiction report."""

    grounding_score: float = Field(ge=0.0, le=1.0)
    verified_count: int = Field(ge=0)
    total_claims: int = Field(ge=0)
    claims: list[ClaimVerificationSchema] = Field(default_factory=list)
    conflicts: list[ConflictAlertSchema] = Field(default_factory=list)


class PredictionContextSchema(BaseModel):
    """Full transparency record of all inputs used by LangGraph & the LLM to predict."""

    chat_mode: ChatMode
    embedding_model: str
    llm_model: str
    top_k: int = Field(ge=1)
    min_similarity_score: float = Field(ge=0.0, le=1.0)
    history_messages_used: int = Field(ge=0)
    retrieved_chunks: list[RetrievedChunkPreviewSchema] = Field(default_factory=list)
    web_candidates: list[WebCandidatePreviewSchema] = Field(default_factory=list)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class CitationSchema(BaseModel):
    """Traceable reference pointing back to a retrieved document chunk."""

    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    document_id: UUID | None = None
    filename: str = Field(validation_alias="document_filename")
    page_number: int | None = Field(default=None, ge=1)
    section_title: str | None = None
    chunk_index: int = Field(ge=0)
    score: float = Field(ge=0.0, le=1.0, validation_alias="similarity_score")
    excerpt: str = Field(max_length=500)


class CreateSessionRequest(BaseModel):
    """Request payload for creating a conversation session."""

    title: str | None = Field(default=None, max_length=120)

    @field_validator("title")
    @classmethod
    def clean_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None


class ChatSessionResponse(BaseModel):
    """Chat session summary."""

    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    session_id: UUID = Field(validation_alias="id")
    title: str | None = None
    created_at: datetime
    updated_at: datetime


class ChatMessageResponse(BaseModel):
    """Single chat message with any grounded citations."""

    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    message_id: UUID = Field(validation_alias="id")
    role: MessageRole
    content: str
    is_grounded: bool | None = None
    response_mode: ResponseMode | None = None
    model_used: str | None = None
    latency_ms: int | None = None
    citations: list[CitationSchema] = Field(default_factory=list)
    web_sources: list[WebSourceSchema] = Field(default_factory=list)
    node_trace: list[str] = Field(default_factory=list)
    prediction_context: PredictionContextSchema | None = None
    verification_report: VerificationReportSchema | None = None
    created_at: datetime


class ChatSessionDetailResponse(ChatSessionResponse):
    """Full conversation history for a session."""

    messages: list[ChatMessageResponse] = Field(default_factory=list)


class AskQuestionRequest(BaseModel):
    """Question-answering request validated before reaching RAG service."""

    session_id: UUID | None = None
    question: str = Field(min_length=1, max_length=2000)
    document_ids: list[UUID] | None = Field(default=None, max_length=20)
    top_k: int = Field(default=6, ge=1, le=15)
    chat_mode: ChatMode = ChatMode.HYBRID
    enable_web_search: bool = True

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must contain non-whitespace characters.")
        return cleaned

    @field_validator("document_ids")
    @classmethod
    def dedupe_document_ids(cls, value: list[UUID] | None) -> list[UUID] | None:
        if value is None:
            return None
        return list(dict.fromkeys(value))


class AskQuestionResponse(BaseModel):
    """Grounded RAG answer with verified citations and telemetry."""

    session_id: UUID
    message_id: UUID
    answer: str
    is_grounded: bool
    response_mode: ResponseMode = ResponseMode.GROUNDED
    citations: list[CitationSchema]
    web_sources: list[WebSourceSchema] = Field(default_factory=list)
    node_trace: list[str] = Field(default_factory=list)
    prediction_context: PredictionContextSchema | None = None
    verification_report: VerificationReportSchema | None = None
    model_used: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: int = Field(ge=0)
    request_id: str | None = None
