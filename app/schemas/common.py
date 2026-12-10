"""Shared error and system health Pydantic schemas."""

from typing import Literal

from pydantic import BaseModel


class ErrorDetail(BaseModel):
    """Consistent error envelope returned to API clients."""

    code: str
    message: str
    request_id: str | None = None


class ErrorResponse(BaseModel):
    """Top-level error payload."""

    error: ErrorDetail


class HealthResponse(BaseModel):
    """Liveness response schema."""

    status: Literal["ok"]
    version: str
    environment: str


class DependencyStatus(BaseModel):
    """Health status of a single external dependency."""

    status: Literal["up", "down"]
    detail: str | None = None


class ReadinessResponse(BaseModel):
    """Readiness check payload for database and vector store."""

    status: Literal["ready", "not_ready"]
    database: DependencyStatus
    qdrant: DependencyStatus
