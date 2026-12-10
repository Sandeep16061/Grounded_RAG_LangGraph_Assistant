"""Authentication, user role, and admin log inspection Pydantic schemas."""

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


class UserRole(StrEnum):
    """Supported application roles."""

    ADMIN = "admin"
    USER = "user"


def _normalize_email(value: str) -> str:
    cleaned = value.strip().lower()
    if "@" not in cleaned or "." not in cleaned.split("@", 1)[-1]:
        raise ValueError("Enter a valid email address.")
    return cleaned


class RegisterRequest(BaseModel):
    """User sign-up request payload (always registers standard 'user' role)."""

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
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None


class LoginRequest(BaseModel):
    """Email and password authentication payload."""

    email: str = Field(min_length=5, max_length=255)
    password: str = Field(min_length=1, max_length=128)

    @field_validator("email")
    @classmethod
    def clean_email(cls, value: str) -> str:
        return _normalize_email(value)


class UserPublicResponse(BaseModel):
    """Public profile returned on login/registration and /auth/me."""

    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    user_id: UUID = Field(validation_alias="id")
    email: str
    full_name: str | None = None
    role: UserRole
    is_active: bool
    created_at: datetime


class AuthTokenResponse(BaseModel):
    """Bearer access token response returned after successful login or signup."""

    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int = Field(gt=0)
    user: UserPublicResponse


class AdminUserSummary(BaseModel):
    """Registered user row with resource counts visible to administrators."""

    user_id: UUID
    email: str
    full_name: str | None = None
    role: UserRole
    is_active: bool
    document_count: int = Field(ge=0)
    session_count: int = Field(ge=0)
    created_at: datetime


class AdminUserListResponse(BaseModel):
    """List of all application accounts visible to administrators."""

    items: list[AdminUserSummary]
    total: int = Field(ge=0)


class LogEntrySummary(BaseModel):
    """Structured redacted log entry parsed from application log files."""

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
    """Filtered system/user logs returned to admin UI."""

    items: list[LogEntrySummary]
    total: int = Field(ge=0)
    log_file: str
    level_counts: dict[str, int] = Field(default_factory=dict)


class AdminLogDetailResponse(BaseModel):
    """Full inspection view for a single log record plus same-request correlation."""

    entry: LogEntrySummary
    correlated_logs: list[LogEntrySummary] = Field(default_factory=list)
    raw_json: str
