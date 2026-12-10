"""Administrator service for user directory and redacted structured log inspection."""

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.db.models import ChatSession, Document, User
from app.exceptions import NotFoundError
from app.logging import redact_secrets
from app.schemas.auth import (
    AdminLogDetailResponse,
    AdminLogListResponse,
    AdminUserListResponse,
    AdminUserSummary,
    LogEntrySummary,
    UserRole,
)

_LOG_ID_RE = re.compile(r"^([A-Za-z0-9_.\-]+):(\d+)$")


class AdminService:
    """Provides admin-only user directory metrics and log explorer queries."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def list_users(self, db: AsyncSession) -> AdminUserListResponse:
        doc_counts_sub = (
            select(Document.user_id, func.count(Document.id).label("doc_count"))
            .group_by(Document.user_id)
            .subquery()
        )
        sess_counts_sub = (
            select(ChatSession.user_id, func.count(ChatSession.id).label("sess_count"))
            .group_by(ChatSession.user_id)
            .subquery()
        )
        stmt = (
            select(
                User,
                func.coalesce(doc_counts_sub.c.doc_count, 0),
                func.coalesce(sess_counts_sub.c.sess_count, 0),
            )
            .outerjoin(doc_counts_sub, doc_counts_sub.c.user_id == User.id)
            .outerjoin(sess_counts_sub, sess_counts_sub.c.user_id == User.id)
            .order_by(User.created_at.asc())
        )
        rows = (await db.execute(stmt)).all()
        items = [
            AdminUserSummary(
                user_id=user.id,
                email=user.email,
                full_name=user.full_name,
                role=UserRole(user.role),
                is_active=user.is_active,
                document_count=int(doc_cnt),
                session_count=int(sess_cnt),
                created_at=user.created_at,
            )
            for user, doc_cnt, sess_cnt in rows
        ]
        return AdminUserListResponse(items=items, total=len(items))

    def _collect_log_files(self) -> list[Path]:
        primary = Path(self.settings.log_file_path)
        files: list[Path] = []
        if primary.exists():
            files.append(primary)
        for idx in range(1, self.settings.log_backup_count + 1):
            rotated = Path(f"{primary}.{idx}")
            if rotated.exists():
                files.append(rotated)
        return files

    async def _build_user_email_map(self, db: AsyncSession) -> dict[str, str]:
        rows = (await db.execute(select(User.id, User.email))).all()
        return {str(uid): email for uid, email in rows}

    def _parse_line(
        self,
        raw_line: str,
        source_file: str,
        line_number: int,
        email_map: dict[str, str],
    ) -> tuple[LogEntrySummary, str]:
        safe_raw = redact_secrets(raw_line.rstrip("\r\n"))
        log_id = f"{source_file}:{line_number}"
        extra_fields: dict[str, Any] = {}
        try:
            data = json.loads(safe_raw)
            if not isinstance(data, dict):
                raise ValueError("Log line JSON is not an object.")
            ts = str(data.get("ts") or "")
            level = str(data.get("level") or "INFO").upper()
            logger_name = str(data.get("logger") or "-")
            request_id = str(data.get("request_id") or "-")
            user_id = str(data.get("user_id") or "-")
            message = redact_secrets(str(data.get("message") or ""))
            base_keys = {"ts", "level", "logger", "request_id", "user_id", "message"}
            for key, value in data.items():
                if key not in base_keys:
                    extra_fields[key] = (
                        redact_secrets(value) if isinstance(value, str) else value
                    )
        except Exception:
            ts = ""
            level = "INFO"
            logger_name = "raw"
            request_id = "-"
            user_id = "-"
            message = safe_raw

        user_email = email_map.get(user_id)
        if user_email is None and user_id not in {"-", ""}:
            try:
                UUID(user_id)
            except ValueError:
                user_email = None

        entry = LogEntrySummary(
            log_id=log_id,
            source_file=source_file,
            line_number=line_number,
            ts=ts,
            level=level,
            logger=logger_name,
            request_id=request_id,
            user_id=user_id,
            user_email=user_email,
            message=message,
            extra_fields=extra_fields,
        )
        return entry, safe_raw

    async def _load_all_entries(
        self, db: AsyncSession
    ) -> list[tuple[LogEntrySummary, str]]:
        email_map = await self._build_user_email_map(db)
        entries: list[tuple[LogEntrySummary, str]] = []
        for path in self._collect_log_files():
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            for idx, line in enumerate(lines, start=1):
                if not line.strip():
                    continue
                entries.append(self._parse_line(line, path.name, idx, email_map))
        entries.sort(key=lambda item: (item[0].ts, item[0].line_number), reverse=True)
        return entries

    async def list_logs(
        self,
        db: AsyncSession,
        *,
        level: str | None = None,
        user_id: str | None = None,
        request_id: str | None = None,
        search: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> AdminLogListResponse:
        all_entries = await self._load_all_entries(db)
        level_counts: Counter[str] = Counter(entry.level for entry, _ in all_entries)

        level_norm = level.strip().upper() if level and level.strip().upper() != "ALL" else None
        user_norm = user_id.strip() if user_id and user_id.strip() else None
        req_norm = request_id.strip() if request_id and request_id.strip() else None
        search_norm = search.strip().lower() if search and search.strip() else None

        filtered: list[LogEntrySummary] = []
        for entry, _ in all_entries:
            if level_norm and entry.level != level_norm:
                continue
            if user_norm and entry.user_id != user_norm:
                continue
            if req_norm and req_norm not in entry.request_id:
                continue
            if search_norm:
                haystack = (
                    f"{entry.message} {entry.logger} {entry.request_id} "
                    f"{entry.user_email or ''} {entry.user_id}"
                ).lower()
                if search_norm not in haystack:
                    continue
            filtered.append(entry)

        page = filtered[offset : offset + limit]
        return AdminLogListResponse(
            items=page,
            total=len(filtered),
            log_file=self.settings.log_file_path,
            level_counts=dict(level_counts),
        )

    async def get_log_detail(
        self,
        db: AsyncSession,
        *,
        log_id: str,
    ) -> AdminLogDetailResponse:
        match = _LOG_ID_RE.match(log_id.strip())
        if not match:
            raise NotFoundError("Invalid log entry identifier.")
        target_file, line_str = match.group(1), match.group(2)
        target_line = int(line_str)

        all_entries = await self._load_all_entries(db)
        found: tuple[LogEntrySummary, str] | None = None
        for entry, raw_json in all_entries:
            if entry.source_file == target_file and entry.line_number == target_line:
                found = (entry, raw_json)
                break

        if found is None:
            raise NotFoundError("Requested log entry was not found.")

        target_entry, target_raw = found
        correlated: list[LogEntrySummary] = []
        if target_entry.request_id not in {"", "-"}:
            correlated = [
                entry
                for entry, _ in all_entries
                if entry.request_id == target_entry.request_id
            ]
            correlated.sort(key=lambda item: (item.ts, item.line_number))

        return AdminLogDetailResponse(
            entry=target_entry,
            correlated_logs=correlated,
            raw_json=target_raw,
        )
