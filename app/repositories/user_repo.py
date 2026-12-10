"""Repository for User lookup and development bootstrap."""

import hashlib
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import User


def hash_api_key(raw_api_key: str) -> str:
    """Compute SHA-256 hex digest of an API key."""
    return hashlib.sha256(raw_api_key.encode("utf-8")).hexdigest()


class UserRepository:
    """SQL operations for User entities."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get_by_id(self, user_id: UUID) -> User | None:
        stmt = select(User).where(User.id == user_id, User.is_active.is_(True))
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_api_key(self, raw_api_key: str) -> User | None:
        key_hash = hash_api_key(raw_api_key)
        stmt = select(User).where(User.api_key_hash == key_hash, User.is_active.is_(True))
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_or_create_user(self, email: str, raw_api_key: str) -> User:
        """Ensure an active user exists for the provided email/API key."""
        key_hash = hash_api_key(raw_api_key)
        stmt = select(User).where(User.email == email)
        result = await self.session.execute(stmt)
        user = result.scalar_one_or_none()
        if user is not None:
            if user.api_key_hash != key_hash:
                user.api_key_hash = key_hash
                await self.session.flush()
            return user

        user = User(email=email, api_key_hash=key_hash, is_active=True)
        self.session.add(user)
        await self.session.flush()
        return user
