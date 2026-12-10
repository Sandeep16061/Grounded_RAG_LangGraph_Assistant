"""Structured logging, automatic secret redaction, and HTTP request correlation."""

import json
import logging
import re
import sys
import time
import uuid
from contextvars import ContextVar
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

request_id_ctx: ContextVar[str | None] = ContextVar("request_id", default=None)
user_id_ctx: ContextVar[str | None] = ContextVar("user_id", default=None)

_SAFE_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9\-_]{8,64}$")

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"gsk_[A-Za-z0-9_\-]{12,}"), "[REDACTED_GROQ_KEY]"),
    (re.compile(r"sk-[A-Za-z0-9_\-]{12,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"AIza[0-9A-Za-z\-_]{16,}"), "[REDACTED_GEMINI_KEY]"),
    (re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE), r"\1[REDACTED_TOKEN]"),
    (re.compile(r"(postgresql(?:\+\w+)?://[^:]+:)[^@]+(@)"), r"\1[REDACTED_PASSWORD]\2"),
)


def redact_secrets(text: str) -> str:
    """Scrub known API key, bearer token, and database credential patterns."""
    sanitized = text
    for pattern, replacement in _SECRET_PATTERNS:
        sanitized = pattern.sub(replacement, sanitized)
    return sanitized


class ContextRedactionFilter(logging.Filter):
    """Inject correlation IDs and redact secrets from log messages."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_ctx.get() or "-"
        record.user_id = user_id_ctx.get() or "-"
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    redact_secrets(arg) if isinstance(arg, str) else arg for arg in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: redact_secrets(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
        return True


class JsonLogFormatter(logging.Formatter):
    """Emit compact structured JSON log records."""

    _RESERVED = {
        "name",
        "msg",
        "args",
        "levelname",
        "levelno",
        "pathname",
        "filename",
        "module",
        "exc_info",
        "exc_text",
        "stack_info",
        "lineno",
        "funcName",
        "created",
        "msecs",
        "relativeCreated",
        "thread",
        "threadName",
        "processName",
        "process",
        "request_id",
        "user_id",
        "taskName",
    }

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", "-"),
            "user_id": getattr(record, "user_id", "-"),
            "message": redact_secrets(record.getMessage()),
        }
        for key, value in record.__dict__.items():
            if key not in self._RESERVED and not key.startswith("_"):
                payload[key] = redact_secrets(value) if isinstance(value, str) else value
        if record.exc_info:
            payload["exception"] = redact_secrets(self.formatException(record.exc_info))
        return json.dumps(payload, default=str)


class DevLogFormatter(logging.Formatter):
    """Human-friendly log format for local development."""

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created, tz=UTC).strftime("%H:%M:%S")
        req_id = getattr(record, "request_id", "-")
        msg = redact_secrets(record.getMessage())
        base = f"{ts} | {record.levelname:<8} | req={req_id} | {record.name} | {msg}"
        if record.exc_info:
            base += "\n" + redact_secrets(self.formatException(record.exc_info))
        return base


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Assign correlation request_id, measure latency, and emit HTTP access logs."""

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        incoming = request.headers.get("X-Request-ID", "").strip()
        request_id = incoming if _SAFE_REQUEST_ID_RE.match(incoming) else uuid.uuid4().hex[:16]

        req_token = request_id_ctx.set(request_id)
        user_token = user_id_ctx.set(None)
        request.state.request_id = request_id
        started = time.perf_counter()

        logger = logging.getLogger("app.http")
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
        finally:
            latency_ms = int((time.perf_counter() - started) * 1000)
            logger.info(
                "%s %s -> %s (%d ms)",
                request.method,
                request.url.path,
                status_code,
                latency_ms,
            )
            request_id_ctx.reset(req_token)
            user_id_ctx.reset(user_token)

        response.headers["X-Request-ID"] = request_id
        return response


def configure_logging(
    log_level: str = "INFO",
    app_env: str = "development",
    *,
    log_to_file: bool = False,
    log_file_path: str | Path = "./logs/app.log",
    log_max_bytes: int = 10 * 1024 * 1024,
    log_backup_count: int = 5,
) -> None:
    """Configure root stdout and optional rotating JSON file loggers consistently."""
    root = logging.getLogger()
    root.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    root.handlers.clear()

    redaction_filter = ContextRedactionFilter()

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.addFilter(redaction_filter)
    if app_env in {"staging", "production"}:
        stream_handler.setFormatter(JsonLogFormatter())
    else:
        stream_handler.setFormatter(DevLogFormatter())
    root.addHandler(stream_handler)

    if log_to_file:
        target = Path(log_file_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            filename=target,
            maxBytes=log_max_bytes,
            backupCount=log_backup_count,
            encoding="utf-8",
        )
        file_handler.addFilter(redaction_filter)
        file_handler.setFormatter(JsonLogFormatter())
        root.addHandler(file_handler)

    for noisy_logger in ("httpx", "httpcore", "sentence_transformers", "uvicorn.access"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)
