"""FastAPI dependency injection container, DB session lifecycle, and RBAC guards."""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Annotated, cast
from uuid import UUID

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.auth import AuthService, decode_access_token
from app.config import Settings
from app.db.base import create_db_engine, create_session_factory
from app.db.models import User
from app.exceptions import AuthenticationError, ForbiddenError
from app.logging import user_id_ctx
from app.providers.base import (
    EmbeddingProvider,
    LLMProvider,
    build_embedding_provider,
    build_llm_provider,
    build_web_search_provider,
)
from app.providers.web import WebSearchProvider
from app.rag.pipeline import RAGPipeline
from app.schemas.auth import UserRole
from app.services.admin import AdminService
from app.services.chat import ChatService
from app.services.documents import DocumentService
from app.storage import LocalFileStorage, StorageBackend
from app.vectorstore import QdrantVectorStore

_bearer_scheme = HTTPBearer(auto_error=False)


@dataclass
class AppContainer:
    """Holds long-lived application singletons initialized during lifespan."""

    settings: Settings
    engine: AsyncEngine
    session_factory: async_sessionmaker[AsyncSession]
    storage: StorageBackend
    embedding_provider: EmbeddingProvider
    llm_provider: LLMProvider
    vector_store: QdrantVectorStore
    rag_pipeline: RAGPipeline
    document_service: DocumentService
    chat_service: ChatService
    admin_service: AdminService


def build_app_container(
    settings: Settings,
    *,
    embedding_provider: EmbeddingProvider | None = None,
    llm_provider: LLMProvider | None = None,
    web_search_provider: WebSearchProvider | None = None,
    vector_store: QdrantVectorStore | None = None,
    storage: StorageBackend | None = None,
    engine: AsyncEngine | None = None,
) -> AppContainer:
    """Assemble application services and infrastructure adapters."""
    db_engine = engine or create_db_engine(settings)
    session_factory = create_session_factory(db_engine)
    file_storage = storage or LocalFileStorage(settings.upload_path)
    embedder = embedding_provider or build_embedding_provider(settings)
    llm = llm_provider or build_llm_provider(settings)
    web_search = web_search_provider or build_web_search_provider(settings)
    qdrant = vector_store or QdrantVectorStore(settings)

    rag_pipeline = RAGPipeline(
        settings=settings,
        embedding_provider=embedder,
        vector_store=qdrant,
        llm_provider=llm,
        web_search_provider=web_search,
    )
    document_service = DocumentService(
        settings=settings,
        storage=file_storage,
        embedding_provider=embedder,
        vector_store=qdrant,
        session_factory=session_factory,
    )
    chat_service = ChatService(settings=settings, rag_pipeline=rag_pipeline)
    admin_service = AdminService(settings=settings)

    return AppContainer(
        settings=settings,
        engine=db_engine,
        session_factory=session_factory,
        storage=file_storage,
        embedding_provider=embedder,
        llm_provider=llm,
        vector_store=qdrant,
        rag_pipeline=rag_pipeline,
        document_service=document_service,
        chat_service=chat_service,
        admin_service=admin_service,
    )


def get_container(request: Request) -> AppContainer:
    """Retrieve initialized AppContainer from FastAPI app state."""
    return cast(AppContainer, request.app.state.container)


async def get_db_session(
    container: Annotated[AppContainer, Depends(get_container)],
) -> AsyncIterator[AsyncSession]:
    """Provide scoped async SQLAlchemy session per HTTP request."""
    async with container.session_factory() as session:
        yield session


async def get_current_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer_scheme)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
    container: Annotated[AppContainer, Depends(get_container)],
) -> User:
    """Resolve authenticated User via signed session token, API key, or dev fallback."""
    user: User | None = None

    if credentials is not None and credentials.credentials:
        raw_token = credentials.credentials.strip()
        token_payload = decode_access_token(
            raw_token, container.settings.auth_secret_key.get_secret_value()
        )
        if token_payload and "sub" in token_payload:
            try:
                user = await AuthService.get_by_id(db, UUID(str(token_payload["sub"])))
            except ValueError:
                user = None
        if user is None:
            user = await AuthService.get_by_api_key(db, raw_token)
        if user is None:
            raise AuthenticationError("Invalid or expired credentials.")
    elif (
        container.settings.app_env == "development"
        and container.settings.allow_dev_user_fallback
    ):
        user = await AuthService.ensure_api_user(
            db,
            email=container.settings.dev_bootstrap_email,
            raw_api_key=container.settings.dev_bootstrap_api_key.get_secret_value(),
            password=container.settings.dev_bootstrap_password.get_secret_value(),
            full_name="Standard User",
            role=UserRole.USER,
        )
        await db.commit()
    else:
        raise AuthenticationError("Missing Bearer authentication token.")

    user_id_ctx.set(str(user.id))
    return user


async def require_admin(
    current_user: Annotated[User, Depends(get_current_user)],
) -> User:
    """Enforce administrator role privileges."""
    if current_user.role != UserRole.ADMIN:
        raise ForbiddenError("Administrator privileges required.")
    return current_user


async def require_standard_user(
    current_user: Annotated[User, Depends(get_current_user)],
) -> User:
    """Enforce standard user role (restricts admins to logging-only endpoints)."""
    if current_user.role != UserRole.USER:
        raise ForbiddenError("Administrator accounts can only access logging endpoints.")
    return current_user


def get_document_service(
    container: Annotated[AppContainer, Depends(get_container)],
) -> DocumentService:
    return container.document_service


def get_chat_service(
    container: Annotated[AppContainer, Depends(get_container)],
) -> ChatService:
    return container.chat_service


def get_admin_service(
    container: Annotated[AppContainer, Depends(get_container)],
) -> AdminService:
    return container.admin_service
