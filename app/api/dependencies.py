"""FastAPI dependency injection container, DB session lifecycle, and auth resolution."""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Annotated, cast

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.core.exceptions import AuthenticationError
from app.core.logging import user_id_ctx
from app.db.base import create_db_engine, create_session_factory
from app.db.models import User
from app.providers.base import EmbeddingProvider, LLMProvider
from app.providers.factory import (
    build_embedding_provider,
    build_llm_provider,
    build_web_search_provider,
)
from app.providers.web_search import WebSearchProvider
from app.rag.pipeline import RAGPipeline
from app.repositories.user_repo import UserRepository
from app.services.chat_service import ChatService
from app.services.document_service import DocumentService
from app.services.ingestion_service import IngestionService
from app.storage.base import StorageBackend
from app.storage.local import LocalFileStorage
from app.vectorstore.qdrant_store import QdrantVectorStore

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
    ingestion_service: IngestionService
    document_service: DocumentService
    chat_service: ChatService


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
    ingestion_service = IngestionService(
        settings=settings,
        storage=file_storage,
        embedding_provider=embedder,
        vector_store=qdrant,
        session_factory=session_factory,
    )
    document_service = DocumentService(storage=file_storage, vector_store=qdrant)
    chat_service = ChatService(settings=settings, rag_pipeline=rag_pipeline)

    return AppContainer(
        settings=settings,
        engine=db_engine,
        session_factory=session_factory,
        storage=file_storage,
        embedding_provider=embedder,
        llm_provider=llm,
        vector_store=qdrant,
        rag_pipeline=rag_pipeline,
        ingestion_service=ingestion_service,
        document_service=document_service,
        chat_service=chat_service,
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
    """Resolve authenticated User via API key, or explicit dev-mode fallback."""
    repo = UserRepository(db)
    user: User | None = None

    if credentials is not None and credentials.credentials:
        user = await repo.get_by_api_key(credentials.credentials.strip())
        if user is None:
            raise AuthenticationError("Invalid or inactive API key.")
    elif (
        container.settings.app_env == "development"
        and container.settings.allow_dev_user_fallback
    ):
        user = await repo.get_or_create_user(
            email=container.settings.dev_bootstrap_email,
            raw_api_key=container.settings.dev_bootstrap_api_key.get_secret_value(),
        )
        await db.commit()
    else:
        raise AuthenticationError("Missing Bearer authentication token.")

    user_id_ctx.set(str(user.id))
    return user


def get_ingestion_service(
    container: Annotated[AppContainer, Depends(get_container)],
) -> IngestionService:
    return container.ingestion_service


def get_document_service(
    container: Annotated[AppContainer, Depends(get_container)],
) -> DocumentService:
    return container.document_service


def get_chat_service(
    container: Annotated[AppContainer, Depends(get_container)],
) -> ChatService:
    return container.chat_service
