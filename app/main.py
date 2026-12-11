"""FastAPI composition root: DI container, RBAC guards, all REST routes, and app factory."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated, cast
from uuid import UUID

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.core import (
    AppException,
    AuthenticationError,
    ForbiddenError,
    RequestContextMiddleware,
    Settings,
    configure_logging,
    create_access_token,
    decode_access_token,
    get_settings,
    user_id_ctx,
)
from app.models import (
    AdminLogDetailResponse,
    AdminLogListResponse,
    AdminUserListResponse,
    AskQuestionRequest,
    AskQuestionResponse,
    AuthTokenResponse,
    ChatSessionDetailResponse,
    ChatSessionResponse,
    CreateSessionRequest,
    DependencyStatus,
    DocumentDeleteResponse,
    DocumentDetailResponse,
    DocumentListResponse,
    DocumentStatus,
    DocumentUploadResponse,
    ErrorDetail,
    ErrorResponse,
    HealthResponse,
    LoginRequest,
    ReadinessResponse,
    RegisterRequest,
    User,
    UserPublicResponse,
    UserRole,
    create_db_engine,
    create_session_factory,
)
from app.rag import (
    EmbeddingProvider,
    LLMProvider,
    RAGPipeline,
    WebSearchProvider,
    build_embedding_provider,
    build_llm_provider,
    build_web_search_provider,
)
from app.services import AdminService, AuthService, ChatService, DocumentService
from app.storage import LocalFileStorage, QdrantVectorStore, StorageBackend

logger = logging.getLogger(__name__)
_bearer_scheme = HTTPBearer(auto_error=False)


# ---------------------------------------------------------------------------
# 1. Dependency Injection Container & RBAC Guards
# ---------------------------------------------------------------------------


@dataclass
class AppContainer:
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
    return AppContainer(
        settings=settings,
        engine=db_engine,
        session_factory=session_factory,
        storage=file_storage,
        embedding_provider=embedder,
        llm_provider=llm,
        vector_store=qdrant,
        rag_pipeline=rag_pipeline,
        document_service=DocumentService(
            settings=settings,
            storage=file_storage,
            embedding_provider=embedder,
            vector_store=qdrant,
            session_factory=session_factory,
        ),
        chat_service=ChatService(settings=settings, rag_pipeline=rag_pipeline),
        admin_service=AdminService(settings=settings),
    )


def get_container(request: Request) -> AppContainer:
    return cast(AppContainer, request.app.state.container)


async def get_db_session(
    container: Annotated[AppContainer, Depends(get_container)],
) -> AsyncIterator[AsyncSession]:
    async with container.session_factory() as session:
        yield session


async def get_current_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer_scheme)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
    container: Annotated[AppContainer, Depends(get_container)],
) -> User:
    user: User | None = None
    if credentials is not None and credentials.credentials:
        raw_token = credentials.credentials.strip()
        payload = decode_access_token(
            raw_token, container.settings.auth_secret_key.get_secret_value()
        )
        if payload and "sub" in payload:
            try:
                user = await AuthService.get_by_id(db, UUID(str(payload["sub"])))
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


async def require_admin(current_user: Annotated[User, Depends(get_current_user)]) -> User:
    if current_user.role != UserRole.ADMIN:
        raise ForbiddenError("Administrator privileges required.")
    return current_user


async def require_standard_user(
    current_user: Annotated[User, Depends(get_current_user)],
) -> User:
    if current_user.role != UserRole.USER:
        raise ForbiddenError("Administrator accounts can only access logging endpoints.")
    return current_user


# ---------------------------------------------------------------------------
# 2. REST API Routes (/system, /auth, /admin, /documents, /chat)
# ---------------------------------------------------------------------------

system_router = APIRouter(tags=["System"])
auth_router = APIRouter(prefix="/auth", tags=["Authentication"])
admin_router = APIRouter(prefix="/admin", tags=["Admin"])
documents_router = APIRouter(prefix="/documents", tags=["Documents"])
chat_router = APIRouter(prefix="/chat", tags=["Chat"])


@system_router.get("/health", response_model=HealthResponse)
async def health_check(
    container: Annotated[AppContainer, Depends(get_container)],
) -> HealthResponse:
    return HealthResponse(
        status="ok",
        version=container.settings.app_version,
        environment=container.settings.app_env,
    )


@system_router.get("/ready", response_model=ReadinessResponse)
async def readiness_check(
    response: Response,
    db: Annotated[AsyncSession, Depends(get_db_session)],
    container: Annotated[AppContainer, Depends(get_container)],
) -> ReadinessResponse:
    try:
        await db.execute(text("SELECT 1"))
        db_status = DependencyStatus(status="up", detail="ok")
    except Exception as exc:
        db_status = DependencyStatus(status="down", detail=type(exc).__name__)
    q_ok, q_detail = await container.vector_store.check_ready()
    q_status = DependencyStatus(status="up" if q_ok else "down", detail=q_detail)
    is_ready = db_status.status == "up" and q_status.status == "up"
    if not is_ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return ReadinessResponse(
        status="ready" if is_ready else "not_ready", database=db_status, qdrant=q_status
    )


def _issue_token_response(user: User, container: AppContainer) -> AuthTokenResponse:
    token, expires_in = create_access_token(
        user_id=user.id,
        email=user.email,
        role=user.role,
        secret_key=container.settings.auth_secret_key.get_secret_value(),
        ttl_minutes=container.settings.auth_token_ttl_minutes,
    )
    return AuthTokenResponse(
        access_token=token, expires_in=expires_in, user=UserPublicResponse.model_validate(user)
    )


@auth_router.post(
    "/register", response_model=AuthTokenResponse, status_code=status.HTTP_201_CREATED
)
async def register_user(
    payload: RegisterRequest,
    db: Annotated[AsyncSession, Depends(get_db_session)],
    container: Annotated[AppContainer, Depends(get_container)],
) -> AuthTokenResponse:
    user = await AuthService.register_user(
        db, email=payload.email, password=payload.password, full_name=payload.full_name
    )
    return _issue_token_response(user, container)


@auth_router.post("/login", response_model=AuthTokenResponse)
async def login_user(
    payload: LoginRequest,
    db: Annotated[AsyncSession, Depends(get_db_session)],
    container: Annotated[AppContainer, Depends(get_container)],
) -> AuthTokenResponse:
    user = await AuthService.authenticate_user(db, email=payload.email, password=payload.password)
    return _issue_token_response(user, container)


@auth_router.get("/me", response_model=UserPublicResponse)
async def get_me(
    current_user: Annotated[User, Depends(get_current_user)],
) -> UserPublicResponse:
    return UserPublicResponse.model_validate(current_user)


@admin_router.get("/users", response_model=AdminUserListResponse)
async def list_all_users(
    _admin: Annotated[User, Depends(require_admin)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
    container: Annotated[AppContainer, Depends(get_container)],
) -> AdminUserListResponse:
    return await container.admin_service.list_users(db)


@admin_router.get("/logs", response_model=AdminLogListResponse)
async def list_system_logs(
    _admin: Annotated[User, Depends(require_admin)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
    container: Annotated[AppContainer, Depends(get_container)],
    level: Annotated[str | None, Query(max_length=16)] = None,
    user_id: Annotated[str | None, Query(max_length=64)] = None,
    request_id: Annotated[str | None, Query(max_length=64)] = None,
    search: Annotated[str | None, Query(max_length=120)] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> AdminLogListResponse:
    return await container.admin_service.list_logs(
        db,
        level=level,
        user_id=user_id,
        request_id=request_id,
        search=search,
        limit=limit,
        offset=offset,
    )


@admin_router.get("/logs/{log_id}", response_model=AdminLogDetailResponse)
async def get_individual_log(
    log_id: str,
    _admin: Annotated[User, Depends(require_admin)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
    container: Annotated[AppContainer, Depends(get_container)],
) -> AdminLogDetailResponse:
    return await container.admin_service.get_log_detail(db, log_id=log_id)


@documents_router.post(
    "/upload", response_model=DocumentUploadResponse, status_code=status.HTTP_202_ACCEPTED
)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: Annotated[UploadFile, File(...)],
    current_user: Annotated[User, Depends(require_standard_user)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
    container: Annotated[AppContainer, Depends(get_container)],
) -> DocumentUploadResponse:
    staged = await container.document_service.stage_upload(
        db=db, user_id=current_user.id, upload_file=file
    )
    background_tasks.add_task(
        container.document_service.process_document_job, staged.document_id, staged.job_id
    )
    return staged


@documents_router.get("", response_model=DocumentListResponse)
async def list_documents(
    current_user: Annotated[User, Depends(require_standard_user)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
    container: Annotated[AppContainer, Depends(get_container)],
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
    doc_status: Annotated[DocumentStatus | None, Query(alias="status")] = None,
) -> DocumentListResponse:
    return await container.document_service.list_documents(
        db=db, user_id=current_user.id, limit=limit, offset=offset, status=doc_status
    )


@documents_router.get("/{document_id}", response_model=DocumentDetailResponse)
async def get_document(
    document_id: UUID,
    current_user: Annotated[User, Depends(require_standard_user)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
    container: Annotated[AppContainer, Depends(get_container)],
) -> DocumentDetailResponse:
    return await container.document_service.get_document_detail(
        db=db, user_id=current_user.id, document_id=document_id
    )


@documents_router.delete("/{document_id}", response_model=DocumentDeleteResponse)
async def delete_document(
    document_id: UUID,
    current_user: Annotated[User, Depends(require_standard_user)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
    container: Annotated[AppContainer, Depends(get_container)],
) -> DocumentDeleteResponse:
    return await container.document_service.delete_document(
        db=db, user_id=current_user.id, document_id=document_id
    )


@chat_router.post(
    "/sessions", response_model=ChatSessionResponse, status_code=status.HTTP_201_CREATED
)
async def create_chat_session(
    payload: CreateSessionRequest,
    current_user: Annotated[User, Depends(require_standard_user)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
    container: Annotated[AppContainer, Depends(get_container)],
) -> ChatSessionResponse:
    return await container.chat_service.create_session(
        db=db, user_id=current_user.id, title=payload.title
    )


@chat_router.get("/sessions/{session_id}", response_model=ChatSessionDetailResponse)
async def get_chat_session(
    session_id: UUID,
    current_user: Annotated[User, Depends(require_standard_user)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
    container: Annotated[AppContainer, Depends(get_container)],
) -> ChatSessionDetailResponse:
    detail = await container.chat_service.get_session_detail(
        db=db, user_id=current_user.id, session_id=session_id
    )
    for msg in detail.messages:
        msg.node_trace = []
        msg.prediction_context = None
    return detail


@chat_router.post("/ask", response_model=AskQuestionResponse)
async def ask_question(
    request: Request,
    payload: AskQuestionRequest,
    current_user: Annotated[User, Depends(require_standard_user)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
    container: Annotated[AppContainer, Depends(get_container)],
) -> AskQuestionResponse:
    resp = await container.chat_service.ask_question(
        db=db,
        user_id=current_user.id,
        payload=payload,
        request_id=getattr(request.state, "request_id", None),
    )
    resp.node_trace = []
    resp.prediction_context = None
    return resp


# ---------------------------------------------------------------------------
# 3. FastAPI Application Factory
# ---------------------------------------------------------------------------


def create_app(
    settings: Settings | None = None, *, container: AppContainer | None = None
) -> FastAPI:
    cfg = settings or (container.settings if container else get_settings())
    configure_logging(
        log_level=cfg.log_level,
        app_env=cfg.app_env,
        log_to_file=cfg.log_to_file and cfg.app_env != "test",
        log_file_path=cfg.log_file_path,
        log_max_bytes=cfg.log_max_bytes,
        log_backup_count=cfg.log_backup_count,
    )

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        active = container or build_app_container(cfg)
        app_instance.state.container = active
        logger.info(
            "Starting %s v%s env=%s llm=%s/%s embed=%s/%s",
            cfg.app_name,
            cfg.app_version,
            cfg.app_env,
            cfg.llm_provider,
            cfg.llm_model,
            cfg.embedding_provider,
            cfg.embedding_model,
        )
        await active.vector_store.ensure_collection()
        async with active.session_factory() as db:
            recovered = await DocumentService.mark_stale_jobs_failed(db)
            if recovered:
                logger.warning("Recovered %d stale interrupted ingestion jobs", recovered)
            if cfg.app_env == "development":
                await AuthService.bootstrap_dev_accounts(db, cfg)
            await db.commit()
        yield
        logger.info("Shutting down %s", cfg.app_name)
        active.vector_store.close()
        await active.engine.dispose()

    app = FastAPI(
        title="SentinelRAG Document & Audit Platform API",
        version=cfg.app_version,
        description=(
            "Zero-cost AI Document Intelligence with FastAPI, Strict User/Admin RBAC, "
            "Admin Logging Explorer, Qdrant, Groq, BGE-small, LangGraph, and Claim Verifier."
        ),
        lifespan=lifespan,
    )
    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
    )

    @app.exception_handler(AppException)
    async def handle_app_exception(request: Request, exc: AppException) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        payload = ErrorResponse(
            error=ErrorDetail(code=exc.code, message=exc.message, request_id=req_id)
        )
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    @app.exception_handler(RequestValidationError)
    async def handle_validation_exception(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        first_err = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(part) for part in first_err.get("loc", []))
        msg = first_err.get("msg", "Invalid request payload.")
        formatted = f"{loc}: {msg}" if loc else msg
        payload = ErrorResponse(
            error=ErrorDetail(code="REQUEST_VALIDATION_ERROR", message=formatted, request_id=req_id)
        )
        return JSONResponse(status_code=422, content=payload.model_dump())

    @app.exception_handler(Exception)
    async def handle_unexpected_exception(request: Request, exc: Exception) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        logger.exception("Unhandled exception for %s %s", request.method, request.url.path)
        _ = exc
        payload = ErrorResponse(
            error=ErrorDetail(
                code="INTERNAL_SERVER_ERROR",
                message="An unexpected internal error occurred.",
                request_id=req_id,
            )
        )
        return JSONResponse(status_code=500, content=payload.model_dump())

    for r in (system_router, auth_router, admin_router, documents_router, chat_router):
        app.include_router(r, prefix=cfg.api_prefix)
    return app


app = create_app()
