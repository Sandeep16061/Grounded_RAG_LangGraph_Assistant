"""Password hashing, signed HMAC bearer tokens, and user identity repository/service."""

import base64
import hashlib
import hmac
import json
import logging
import os
import time
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.db.models import User
from app.exceptions import AuthenticationError, ConflictError
from app.logging import user_id_ctx
from app.schemas.auth import UserRole

logger = logging.getLogger(__name__)

_PBKDF2_ITERATIONS = 200_000


def hash_api_key(raw_api_key: str) -> str:
    """Compute SHA-256 hex digest of an API key."""
    return hashlib.sha256(raw_api_key.encode("utf-8")).hexdigest()


def hash_password(password: str) -> str:
    """Hash a plaintext password using salted PBKDF2-HMAC-SHA256."""
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str | None) -> bool:
    """Constant-time verification of a password against a stored PBKDF2 hash."""
    if not stored_hash:
        return False
    parts = stored_hash.split("$")
    if len(parts) != 4 or parts[0] != "pbkdf2_sha256":
        return False
    try:
        iterations = int(parts[1])
        salt = bytes.fromhex(parts[2])
        expected = bytes.fromhex(parts[3])
    except ValueError:
        return False
    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return hmac.compare_digest(actual, expected)


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(encoded: str) -> bytes:
    padding = "=" * (-len(encoded) % 4)
    return base64.urlsafe_b64decode(encoded + padding)


def create_access_token(
    *,
    user: User,
    secret_key: str,
    ttl_minutes: int,
) -> tuple[str, int]:
    """Create a compact HMAC-SHA256 signed bearer token (`v1.<payload>.<sig>`)."""
    expires_in = ttl_minutes * 60
    payload = {
        "sub": str(user.id),
        "email": user.email,
        "role": user.role,
        "exp": int(time.time()) + expires_in,
    }
    encoded_payload = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"v1.{encoded_payload}".encode("ascii")
    sig = hmac.new(secret_key.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"v1.{encoded_payload}.{_b64url_encode(sig)}", expires_in


def decode_access_token(token: str, secret_key: str) -> dict | None:
    """Verify signature and expiry on a `v1.<payload>.<sig>` token; return None if invalid."""
    parts = token.split(".")
    if len(parts) != 3 or parts[0] != "v1":
        return None
    signing_input = f"v1.{parts[1]}".encode("ascii")
    expected_sig = hmac.new(secret_key.encode("utf-8"), signing_input, hashlib.sha256).digest()
    try:
        provided_sig = _b64url_decode(parts[2])
        if not hmac.compare_digest(expected_sig, provided_sig):
            return None
        payload = json.loads(_b64url_decode(parts[1]).decode("utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict) or int(payload.get("exp", 0)) <= int(time.time()):
        return None
    return payload


class AuthService:
    """Handles user registration, password login, API-key resolution, and account seeding."""

    @staticmethod
    async def get_by_id(db: AsyncSession, user_id: UUID) -> User | None:
        stmt = select(User).where(User.id == user_id, User.is_active.is_(True))
        return (await db.execute(stmt)).scalar_one_or_none()

    @staticmethod
    async def get_by_email(db: AsyncSession, email: str) -> User | None:
        stmt = select(User).where(User.email == email.strip().lower())
        return (await db.execute(stmt)).scalar_one_or_none()

    @staticmethod
    async def get_by_api_key(db: AsyncSession, raw_api_key: str) -> User | None:
        key_hash = hash_api_key(raw_api_key)
        stmt = select(User).where(User.api_key_hash == key_hash, User.is_active.is_(True))
        return (await db.execute(stmt)).scalar_one_or_none()

    @staticmethod
    async def ensure_api_user(
        db: AsyncSession,
        *,
        email: str,
        raw_api_key: str | None = None,
        password: str | None = None,
        full_name: str | None = None,
        role: str = UserRole.USER,
    ) -> User:
        """Idempotently ensure an account exists (used for test fixtures & dev bootstrap)."""
        normalized = email.strip().lower()
        existing = await AuthService.get_by_email(db, normalized)
        key_hash = hash_api_key(raw_api_key) if raw_api_key else None
        if existing is not None:
            changed = False
            if key_hash and existing.api_key_hash != key_hash:
                existing.api_key_hash = key_hash
                changed = True
            if password and not existing.password_hash:
                existing.password_hash = hash_password(password)
                changed = True
            if role == UserRole.ADMIN and existing.role != UserRole.ADMIN:
                existing.role = UserRole.ADMIN
                changed = True
            if full_name and not existing.full_name:
                existing.full_name = full_name
                changed = True
            if changed:
                await db.flush()
            return existing

        user = User(
            email=normalized,
            full_name=full_name,
            role=role,
            password_hash=hash_password(password) if password else None,
            api_key_hash=key_hash,
            is_active=True,
        )
        db.add(user)
        await db.flush()
        return user

    @staticmethod
    async def bootstrap_dev_accounts(db: AsyncSession, settings: Settings) -> None:
        """Ensure default standard user and admin accounts exist in development mode."""
        await AuthService.ensure_api_user(
            db,
            email=settings.dev_bootstrap_email,
            raw_api_key=settings.dev_bootstrap_api_key.get_secret_value(),
            password=settings.dev_bootstrap_password.get_secret_value(),
            full_name="Standard User",
            role=UserRole.USER,
        )
        await AuthService.ensure_api_user(
            db,
            email=settings.admin_bootstrap_email,
            password=settings.admin_bootstrap_password.get_secret_value(),
            full_name="System Admin",
            role=UserRole.ADMIN,
        )

    @staticmethod
    async def register_user(
        db: AsyncSession,
        *,
        email: str,
        password: str,
        full_name: str | None = None,
    ) -> User:
        """Create a new standard user account (`role='user'`)."""
        normalized = email.strip().lower()
        existing = await AuthService.get_by_email(db, normalized)
        if existing is not None:
            raise ConflictError("An account with this email already exists.")

        user = User(
            email=normalized,
            full_name=full_name,
            role=UserRole.USER,
            password_hash=hash_password(password),
            is_active=True,
        )
        db.add(user)
        await db.flush()
        await db.commit()
        user_id_ctx.set(str(user.id))
        logger.info("Registered new user email=%s role=%s", user.email, user.role)
        return user

    @staticmethod
    async def authenticate_user(db: AsyncSession, *, email: str, password: str) -> User:
        """Verify email + password and return active User or raise AuthenticationError."""
        user = await AuthService.get_by_email(db, email)
        if user is None or not user.is_active or not verify_password(password, user.password_hash):
            logger.warning("Failed login attempt for email=%s", email.strip().lower())
            raise AuthenticationError("Invalid email or password.")
        user_id_ctx.set(str(user.id))
        logger.info("User logged in email=%s role=%s", user.email, user.role)
        return user
