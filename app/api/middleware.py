"""HTTP request-ID correlation and structured request logging middleware."""

import logging
import re
import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

from app.core.logging import request_id_ctx, user_id_ctx

logger = logging.getLogger(__name__)

_SAFE_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9\-_]{8,64}$")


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
