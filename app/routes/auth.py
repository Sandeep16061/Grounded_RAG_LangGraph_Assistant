"""Authentication endpoints for signup, password login, and active user profile."""

from typing import Annotated

from fastapi import APIRouter, Depends, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth import AuthService, create_access_token
from app.db.models import User
from app.deps import AppContainer, get_container, get_current_user, get_db_session
from app.schemas.auth import (
    AuthTokenResponse,
    LoginRequest,
    RegisterRequest,
    UserPublicResponse,
)

router = APIRouter(prefix="/auth", tags=["Authentication"])


def _issue_token_response(user: User, container: AppContainer) -> AuthTokenResponse:
    token, expires_in = create_access_token(
        user=user,
        secret_key=container.settings.auth_secret_key.get_secret_value(),
        ttl_minutes=container.settings.auth_token_ttl_minutes,
    )
    return AuthTokenResponse(
        access_token=token,
        expires_in=expires_in,
        user=UserPublicResponse.model_validate(user),
    )


@router.post(
    "/register",
    response_model=AuthTokenResponse,
    status_code=status.HTTP_201_CREATED,
)
async def register_user(
    payload: RegisterRequest,
    db: Annotated[AsyncSession, Depends(get_db_session)],
    container: Annotated[AppContainer, Depends(get_container)],
) -> AuthTokenResponse:
    """Create a standard user account and issue a signed bearer session token."""
    user = await AuthService.register_user(
        db,
        email=payload.email,
        password=payload.password,
        full_name=payload.full_name,
    )
    return _issue_token_response(user, container)


@router.post("/login", response_model=AuthTokenResponse)
async def login_user(
    payload: LoginRequest,
    db: Annotated[AsyncSession, Depends(get_db_session)],
    container: Annotated[AppContainer, Depends(get_container)],
) -> AuthTokenResponse:
    """Authenticate by email and password and issue a signed bearer token."""
    user = await AuthService.authenticate_user(
        db,
        email=payload.email,
        password=payload.password,
    )
    return _issue_token_response(user, container)


@router.get("/me", response_model=UserPublicResponse)
async def get_me(
    current_user: Annotated[User, Depends(get_current_user)],
) -> UserPublicResponse:
    """Return profile and role metadata for the authenticated user."""
    return UserPublicResponse.model_validate(current_user)
