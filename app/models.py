"""SQLAlchemy ORM tables, async DB engine, and Pydantic v2 API schemas."""

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    TypeDecorator,
    Uuid,
    event,
)
from sqlalchemy.engine import Dialect
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from app.core import Settings

# ---------------------------------------------------------------------------
# 1. Async SQLAlchemy Engine & Cross-Dialect Helpers
# ---------------------------------------------------------------------------


class UTCDateTime(TypeDecorator[datetime]):
    """Store timezone-aware UTC datetimes consistently across PostgreSQL and SQLite."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(
        self, value: datetime | None, dialect: Dialect
    ) -> datetime | None:
        _ = dialect
        if value is None:
            return None
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)

    def process_result_value(
        self, value: datetime | None, dialect: Dialect
    ) -> datetime | None:
        _ = dialect
        if value is None:
            return None
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


class Base(DeclarativeBase):
    """Shared SQLAlchemy declarative base."""


def utc_now() -> datetime:
    return datetime.now(UTC)


def _ensure_sqlite_dir(database_url: str) -> None:
    prefix = "sqlite+aiosqlite:///"
    if not database_url.startswith(prefix):
        return
    raw_path = database_url[len(prefix) :]
    if raw_path != ":memory:":
        Path(raw_path).parent.mkdir(parents=True, exist_ok=True)


def create_db_engine(settings: Settings) -> AsyncEngine:
    """Create async SQLAlchemy engine for PostgreSQL or SQLite."""
    if settings.is_sqlite:
        _ensure_sqlite_dir(settings.database_url)
        engine = create_async_engine(
            settings.database_url,
            echo=settings.db_echo,
            connect_args={"check_same_thread": False},
        )

        @event.listens_for(engine.sync_engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection: Any, _: Any) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.close()

        return engine

    return create_async_engine(
        settings.database_url,
        echo=settings.db_echo,
        pool_pre_ping=True,
        pool_size=10,
        max_overflow=20,
    )


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )


# ---------------------------------------------------------------------------
# 2. Relational ORM Models (6 Tables)
# ---------------------------------------------------------------------------


class User(Base):
    """Application user with role-based access ('admin' or 'user')."""

    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    full_name: Mapped[str | None] = mapped_column(String(120), nullable=True)
    role: Mapped[str] = mapped_column(String(16), default="user", nullable=False)
    password_hash: Mapped[str | None] = mapped_column(String(256), nullable=True)
    api_key_hash: Mapped[str | None] = mapped_column(String(64), unique=True, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utc_now, nullable=False)

    documents: Mapped[list["Document"]] = relationship(
        back_populates="owner", cascade="all, delete-orphan"
    )
    chat_sessions: Mapped[list["ChatSession"]] = relationship(
        back_populates="owner", cascade="all, delete-orphan"
    )


class Document(Base):
    """Uploaded document metadata and indexing state."""

    __tablename__ = "documents"
    __table_args__ = (
        Index("ix_documents_user_created", "user_id", "created_at"),
        Index("ix_documents_user_sha256", "user_id", "sha256_hash"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    storage_key: Mapped[str] = mapped_column(String(512), nullable=False)
    file_type: Mapped[str] = mapped_column(String(16), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    sha256_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(24), default="PENDING", nullable=False)
    page_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    chunk_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    embedding_model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    embedding_dimension: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), default=utc_now, onupdate=utc_now, nullable=False
    )

    owner: Mapped["User"] = relationship(back_populates="documents")
    jobs: Mapped[list["DocumentProcessingJob"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        order_by="desc(DocumentProcessingJob.created_at)",
    )


class DocumentProcessingJob(Base):
    """Execution audit record for a document ingestion run."""

    __tablename__ = "document_processing_jobs"
    __table_args__ = (Index("ix_jobs_doc_created", "document_id", "created_at"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    document_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    status: Mapped[str] = mapped_column(String(24), default="QUEUED", nullable=False)
    stage: Mapped[str] = mapped_column(String(32), default="QUEUED", nullable=False)
    attempt_count: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_detail: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utc_now, nullable=False)

    document: Mapped["Document"] = relationship(back_populates="jobs")


class ChatSession(Base):
    """Multi-turn conversation session scoped to a user."""

    __tablename__ = "chat_sessions"
    __table_args__ = (Index("ix_sessions_user_updated", "user_id", "updated_at"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    title: Mapped[str | None] = mapped_column(String(120), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), default=utc_now, onupdate=utc_now, nullable=False
    )

    owner: Mapped["User"] = relationship(back_populates="chat_sessions")
    messages: Mapped[list["ChatMessage"]] = relationship(
        back_populates="session",
        cascade="all, delete-orphan",
        order_by="asc(ChatMessage.created_at)",
    )


class ChatMessage(Base):
    """Individual user question or assistant answer in a session."""

    __tablename__ = "chat_messages"
    __table_args__ = (Index("ix_messages_session_created", "session_id", "created_at"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("chat_sessions.id", ondelete="CASCADE"), nullable=False
    )
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    is_grounded: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    response_mode: Mapped[str | None] = mapped_column(String(24), nullable=True)
    web_sources: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    node_trace: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    prediction_context: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    verification_report: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    model_used: Mapped[str | None] = mapped_column(String(128), nullable=True)
    prompt_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    completion_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utc_now, nullable=False)

    session: Mapped["ChatSession"] = relationship(back_populates="messages")
    citations: Mapped[list["ChatCitation"]] = relationship(
        back_populates="message",
        cascade="all, delete-orphan",
        order_by="desc(ChatCitation.similarity_score)",
    )


class ChatCitation(Base):
    """Verified source chunk citation linked to an assistant message."""

    __tablename__ = "chat_citations"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    message_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("chat_messages.id", ondelete="CASCADE"), nullable=False
    )
    document_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("documents.id", ondelete="SET NULL"), nullable=True
    )
    document_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    page_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    section_title: Mapped[str | None] = mapped_column(String(255), nullable=True)
    similarity_score: Mapped[float] = mapped_column(Float, nullable=False)
    excerpt: Mapped[str] = mapped_column(Text, nullable=False)

    message: Mapped["ChatMessage"] = relationship(back_populates="citations")


# ---------------------------------------------------------------------------
# 3. Pydantic v2 API Request / Response Schemas & Enums
# ---------------------------------------------------------------------------


class ErrorDetail(BaseModel):
    code: str
    message: str
    request_id: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str
    environment: str


class DependencyStatus(BaseModel):
    status: Literal["up", "down"]
    detail: str | None = None


class ReadinessResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    database: DependencyStatus
    qdrant: DependencyStatus


class UserRole(StrEnum):
    ADMIN = "admin"
    USER = "user"


def _normalize_email(value: str) -> str:
    cleaned = value.strip().lower()
    if "@" not in cleaned or "." not in cleaned.split("@", 1)[-1]:
        raise ValueError("Enter a valid email address.")
    return cleaned


class RegisterRequest(BaseModel):
    email: str = Field(min_length=5, max_length=255)
    password: str = Field(min_length=8, max_length=128)
    full_name: str | None = Field(default=None, max_length=120)

    @field_validator("email")
    @classmethod
    def clean_email(cls, value: str) -> str:
        return _normalize_email(value)

    @field_validator("full_name")
    @classmethod
    def clean_name(cls, value: str | None) -> str | None:
        return value.strip() or None if value is not None else None


class LoginRequest(BaseModel):
    email: str = Field(min_length=5, max_length=255)
    password: str = Field(min_length=1, max_length=128)

    @field_validator("email")
    @classmethod
    def clean_email(cls, value: str) -> str:
        return _normalize_email(value)


class UserPublicResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    user_id: UUID = Field(validation_alias="id")
    email: str
    full_name: str | None = None
    role: UserRole
    is_active: bool
    created_at: datetime


class AuthTokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int = Field(gt=0)
    user: UserPublicResponse


class AdminUserSummary(BaseModel):
    user_id: UUID
    email: str
    full_name: str | None = None
    role: UserRole
    is_active: bool
    document_count: int = Field(ge=0)
    session_count: int = Field(ge=0)
    created_at: datetime


class AdminUserListResponse(BaseModel):
    items: list[AdminUserSummary]
    total: int = Field(ge=0)


class LogEntrySummary(BaseModel):
    log_id: str
    source_file: str
    line_number: int = Field(ge=1)
    ts: str
    level: str
    logger: str
    request_id: str
    user_id: str
    user_email: str | None = None
    message: str
    extra_fields: dict[str, Any] = Field(default_factory=dict)


class AdminLogListResponse(BaseModel):
    items: list[LogEntrySummary]
    total: int = Field(ge=0)
    log_file: str
    level_counts: dict[str, int] = Field(default_factory=dict)


class AdminLogDetailResponse(BaseModel):
    entry: LogEntrySummary
    correlated_logs: list[LogEntrySummary] = Field(default_factory=list)
    raw_json: str


class DocumentStatus(StrEnum):
    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class JobStatus(StrEnum):
    QUEUED = "QUEUED"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class FileType(StrEnum):
    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"


class DocumentUploadResponse(BaseModel):
    document_id: UUID
    job_id: UUID
    filename: str
    file_type: FileType
    file_size_bytes: int = Field(gt=0)
    status: DocumentStatus
    created_at: datetime


class DocumentJobResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    job_id: UUID = Field(validation_alias="id")
    status: JobStatus
    stage: str
    attempt_count: int = Field(ge=1)
    error_code: str | None = None
    error_detail: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    created_at: datetime


class DocumentMetadataResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    document_id: UUID = Field(validation_alias="id")
    filename: str = Field(validation_alias="original_filename")
    file_type: FileType
    file_size_bytes: int = Field(ge=0)
    status: DocumentStatus
    page_count: int | None = None
    chunk_count: int | None = None
    embedding_model: str | None = None
    embedding_dimension: int | None = None
    error_code: str | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime


class DocumentDetailResponse(DocumentMetadataResponse):
    latest_job: DocumentJobResponse | None = None


class DocumentListResponse(BaseModel):
    items: list[DocumentMetadataResponse]
    total: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)


class DocumentDeleteResponse(BaseModel):
    document_id: UUID
    deleted: bool
    vectors_deleted: bool
    file_deleted: bool


class MessageRole(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"


class ChatMode(StrEnum):
    HYBRID = "hybrid"
    STRICT_DOCS = "strict_docs"
    WEB_ONLY = "web_only"
    GENERAL_CHAT = "general_chat"


class ResponseMode(StrEnum):
    GROUNDED = "grounded"
    WEB_GROUNDED = "web_grounded"
    HYBRID_GROUNDED = "hybrid_grounded"
    CHAT = "chat"
    ABSTAINED = "abstained"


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


class WebSourceSchema(BaseModel):
    title: str
    url: str
    snippet: str = Field(max_length=600)


class RetrievedChunkPreviewSchema(BaseModel):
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
    web_ref: str
    title: str
    url: str
    used_in_citation: bool
    snippet: str = Field(max_length=600)


class ClaimVerificationSchema(BaseModel):
    claim: str
    status: Literal["verified", "synthesis", "unverified"]
    best_source_ref: str | None = None
    best_source_label: str | None = None
    alignment_score: float = Field(ge=0.0, le=1.0)


class ConflictAlertSchema(BaseModel):
    topic_overlap: list[str] = Field(default_factory=list)
    source_a_ref: str
    source_b_ref: str
    detail: str


class VerificationReportSchema(BaseModel):
    grounding_score: float = Field(ge=0.0, le=1.0)
    verified_count: int = Field(ge=0)
    total_claims: int = Field(ge=0)
    claims: list[ClaimVerificationSchema] = Field(default_factory=list)
    conflicts: list[ConflictAlertSchema] = Field(default_factory=list)


class PredictionContextSchema(BaseModel):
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
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    document_id: UUID | None = None
    filename: str = Field(validation_alias="document_filename")
    page_number: int | None = Field(default=None, ge=1)
    section_title: str | None = None
    chunk_index: int = Field(ge=0)
    score: float = Field(ge=0.0, le=1.0, validation_alias="similarity_score")
    excerpt: str = Field(max_length=500)


class CreateSessionRequest(BaseModel):
    title: str | None = Field(default=None, max_length=120)

    @field_validator("title")
    @classmethod
    def clean_title(cls, value: str | None) -> str | None:
        return value.strip() or None if value is not None else None


class ChatSessionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    session_id: UUID = Field(validation_alias="id")
    title: str | None = None
    created_at: datetime
    updated_at: datetime


class ChatMessageResponse(BaseModel):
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
    messages: list[ChatMessageResponse] = Field(default_factory=list)


class AskQuestionRequest(BaseModel):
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
        return list(dict.fromkeys(value)) if value is not None else None


class AskQuestionResponse(BaseModel):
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
