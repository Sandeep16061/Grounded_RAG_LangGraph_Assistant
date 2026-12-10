"""Administrator-only endpoints for user inspection and system/individual logs."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import User
from app.deps import get_admin_service, get_db_session, require_admin
from app.schemas.auth import (
    AdminLogDetailResponse,
    AdminLogListResponse,
    AdminUserListResponse,
)
from app.services.admin import AdminService

router = APIRouter(prefix="/admin", tags=["Admin"])


@router.get("/users", response_model=AdminUserListResponse)
async def list_all_users(
    _admin: Annotated[User, Depends(require_admin)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
    admin_service: Annotated[AdminService, Depends(get_admin_service)],
) -> AdminUserListResponse:
    """List all registered accounts and resource counts (admin only)."""
    return await admin_service.list_users(db)


@router.get("/logs", response_model=AdminLogListResponse)
async def list_system_logs(
    _admin: Annotated[User, Depends(require_admin)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
    admin_service: Annotated[AdminService, Depends(get_admin_service)],
    level: Annotated[str | None, Query(max_length=16)] = None,
    user_id: Annotated[str | None, Query(max_length=64)] = None,
    request_id: Annotated[str | None, Query(max_length=64)] = None,
    search: Annotated[str | None, Query(max_length=120)] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> AdminLogListResponse:
    """View redacted JSON logs across all users or filtered to an individual user/request."""
    return await admin_service.list_logs(
        db,
        level=level,
        user_id=user_id,
        request_id=request_id,
        search=search,
        limit=limit,
        offset=offset,
    )


@router.get("/logs/{log_id}", response_model=AdminLogDetailResponse)
async def get_individual_log(
    log_id: str,
    _admin: Annotated[User, Depends(require_admin)],
    db: Annotated[AsyncSession, Depends(get_db_session)],
    admin_service: Annotated[AdminService, Depends(get_admin_service)],
) -> AdminLogDetailResponse:
    """Inspect a single log entry in detail alongside its correlated request logs."""
    return await admin_service.get_log_detail(db, log_id=log_id)
