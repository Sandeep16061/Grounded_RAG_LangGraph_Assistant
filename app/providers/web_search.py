"""Zero-cost live web search provider powered by DDGS (Dux Distributed Global Search)."""

import asyncio
import logging
import re
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlparse

from ddgs import DDGS
from ddgs.exceptions import DDGSException

logger = logging.getLogger(__name__)

_FILLER_PREFIX_RE = re.compile(
    r"^(?:please\s+)?(?:search\s+(?:the\s+)?web\s+for|search\s+online\s+for|"
    r"look\s+up\s+online|google\s+for|find\s+online)\s+",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class WebSearchResult:
    """Normalized web search result item with reference ID for citation mapping."""

    web_ref: str
    title: str
    url: str
    snippet: str


class WebSearchProvider(Protocol):
    """Abstract web search provider interface."""

    async def search(self, query: str, *, max_results: int = 5) -> list[WebSearchResult]: ...


def _is_safe_http_url(url: str) -> bool:
    parsed = urlparse(url.strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def normalize_search_query(query: str) -> str:
    """Strip conversational search prefixes to improve web search recall."""
    cleaned = _FILLER_PREFIX_RE.sub("", query.strip()).strip()
    return cleaned or query.strip()


class DDGSWebSearchProvider:
    """Free, zero-API-key web search adapter using ddgs."""

    def __init__(self, *, timeout_seconds: float = 8.0) -> None:
        self.timeout_seconds = max(1, int(timeout_seconds))

    def _filter_results(
        self, raw_results: list[dict], max_results: int
    ) -> list[WebSearchResult]:
        cleaned: list[WebSearchResult] = []
        seen_urls: set[str] = set()
        for item in raw_results or []:
            url = str(item.get("href") or item.get("url") or "").strip()
            if not url or not _is_safe_http_url(url) or url in seen_urls:
                continue
            seen_urls.add(url)
            title = str(item.get("title") or url).strip()[:240]
            snippet = str(item.get("body") or item.get("snippet") or "").strip()[:600]
            if not snippet:
                continue
            cleaned.append(
                WebSearchResult(
                    web_ref=f"W{len(cleaned) + 1}",
                    title=title,
                    url=url,
                    snippet=snippet,
                )
            )
            if len(cleaned) >= max_results:
                break
        return cleaned

    def _search_sync(self, query: str, max_results: int) -> list[WebSearchResult]:
        search_query = normalize_search_query(query)
        ddgs = DDGS(timeout=self.timeout_seconds)

        for backend in ("yahoo,duckduckgo,wikipedia", "auto"):
            try:
                raw = ddgs.text(
                    search_query,
                    max_results=max_results * 2,
                    safesearch="moderate",
                    backend=backend,
                )
            except DDGSException as exc:
                logger.info("DDGS backend=%s failed: %s", backend, exc)
                continue
            filtered = self._filter_results(raw, max_results)
            if filtered:
                return filtered
        return []

    async def search(self, query: str, *, max_results: int = 5) -> list[WebSearchResult]:
        try:
            return await asyncio.to_thread(self._search_sync, query, max_results)
        except Exception as exc:
            logger.warning(
                "Web search failed gracefully (%s); continuing without web",
                type(exc).__name__,
            )
            return []
