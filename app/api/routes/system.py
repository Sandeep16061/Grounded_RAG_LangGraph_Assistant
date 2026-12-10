"""System liveness and readiness health check endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import AppContainer, get_container, get_db_session
from app.schemas.common import DependencyStatus, HealthResponse, ReadinessResponse

router = APIRouter(tags=["System"])


@router.get("/health", response_model=HealthResponse)
async def health_check(
    container: Annotated[AppContainer, Depends(get_container)],
) -> HealthResponse:
    """Basic process liveness probe."""
    return HealthResponse(
        status="ok",
        version=container.settings.app_version,
        environment=container.settings.app_env,
    )


@router.get("/ready", response_model=ReadinessResponse)
async def readiness_check(
    response: Response,
    db: Annotated[AsyncSession, Depends(get_db_session)],
    container: Annotated[AppContainer, Depends(get_container)],
) -> ReadinessResponse:
    """Verify database and vector store connectivity before serving traffic."""
    try:
        await db.execute(text("SELECT 1"))
        db_status = DependencyStatus(status="up", detail="ok")
    except Exception as exc:
        db_status = DependencyStatus(status="down", detail=type(exc).__name__)

    qdrant_ok, qdrant_detail = await container.vector_store.check_ready()
    qdrant_status = DependencyStatus(
        status="up" if qdrant_ok else "down",
        detail=qdrant_detail,
    )

    is_ready = db_status.status == "up" and qdrant_status.status == "up"
    if not is_ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return ReadinessResponse(
        status="ready" if is_ready else "not_ready",
        database=db_status,
        qdrant=qdrant_status,
    )
