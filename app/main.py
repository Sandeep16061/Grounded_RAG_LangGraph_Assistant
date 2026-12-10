"""FastAPI application entrypoint, lifespan management, and global error handlers."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.auth import AuthService
from app.config import Settings, get_settings
from app.deps import AppContainer, build_app_container
from app.exceptions import AppException
from app.logging import RequestContextMiddleware, configure_logging
from app.routes import admin, auth, chat, documents, system
from app.schemas.common import ErrorDetail, ErrorResponse
from app.services.documents import DocumentService

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    *,
    container: AppContainer | None = None,
) -> FastAPI:
    """Construct and configure the FastAPI application."""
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
        active_container = container or build_app_container(cfg)
        app_instance.state.container = active_container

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

        await active_container.vector_store.ensure_collection()

        async with active_container.session_factory() as db:
            recovered = await DocumentService.mark_stale_jobs_failed(db)
            if recovered:
                logger.warning("Recovered %d stale interrupted ingestion jobs", recovered)
            if cfg.app_env == "development":
                await AuthService.bootstrap_dev_accounts(db, cfg)
            await db.commit()

        yield

        logger.info("Shutting down %s", cfg.app_name)
        active_container.vector_store.close()
        await active_container.engine.dispose()

    app = FastAPI(
        title="Grounded RAG & LangGraph Assistant API",
        version=cfg.app_version,
        description=(
            "Zero-cost AI Document Assistant with FastAPI, Role-Based Auth, Admin Log Explorer, "
            "Qdrant, Groq, Sentence Transformers, LangGraph, and Epistemic Claim Verification."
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
            error=ErrorDetail(
                code="REQUEST_VALIDATION_ERROR",
                message=formatted,
                request_id=req_id,
            )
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

    app.include_router(system.router, prefix=cfg.api_prefix)
    app.include_router(auth.router, prefix=cfg.api_prefix)
    app.include_router(admin.router, prefix=cfg.api_prefix)
    app.include_router(documents.router, prefix=cfg.api_prefix)
    app.include_router(chat.router, prefix=cfg.api_prefix)
    return app


app = create_app()
