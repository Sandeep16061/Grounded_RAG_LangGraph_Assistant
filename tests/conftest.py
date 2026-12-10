"""Shared Pytest fixtures, deterministic fake providers, and synthetic document builders."""

import hashlib
import math
import re
from collections.abc import AsyncIterator
from io import BytesIO
from pathlib import Path
from uuid import UUID

import docx
import httpx
import pymupdf
import pytest
from asgi_lifespan import LifespanManager
from qdrant_client import QdrantClient

from app.auth import AuthService
from app.config import Settings
from app.db.base import Base
from app.deps import AppContainer, build_app_container
from app.exceptions import UpstreamProviderError
from app.main import create_app
from app.providers.base import LLMGenerationResult
from app.providers.web import WebSearchResult
from app.schemas.auth import UserRole
from app.vectorstore import QdrantVectorStore


class FakeEmbeddingProvider:
    """Deterministic local bag-of-tokens embedding provider (384 dims, L2 normalized)."""

    model_name = "fake-bge-small"
    dimension = 384

    def _embed_text(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "big") % self.dimension
            vec[idx] += 1.0
        norm = math.sqrt(sum(x * x for x in vec))
        return [x / norm for x in vec]

    async def embed_documents(
        self, texts: list[str], *, title: str | None = None
    ) -> list[list[float]]:
        _ = title
        return [self._embed_text(t) for t in texts]

    async def embed_query(self, query: str) -> list[float]:
        return self._embed_text(query)


class FakeLLMProvider:
    """Scriptable fake LLM provider avoiding live API calls in unit/API tests."""

    model_name = "fake-groq-oss-20b"

    def __init__(self) -> None:
        self.next_result: LLMGenerationResult | None = None
        self.next_error: Exception | None = None
        self.calls: list[tuple[str, str]] = []

    async def generate_grounded_answer(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMGenerationResult:
        self.calls.append((system_prompt, user_prompt))
        if self.next_error is not None:
            err = self.next_error
            self.next_error = None
            raise err
        if self.next_result is not None:
            res = self.next_result
            self.next_result = None
            return res
        return LLMGenerationResult(
            answer="The document states that audit logs are retained for 365 days.",
            is_answerable=True,
            cited_chunk_ids=["C1"],
            cited_web_ids=[],
            model_used=self.model_name,
            response_mode="grounded",
            prompt_tokens=150,
            completion_tokens=20,
        )


class FakeWebSearchProvider:
    """Deterministic fake web search provider avoiding live network calls in tests."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.next_results: list[WebSearchResult] | None = None

    async def search(self, query: str, *, max_results: int = 5) -> list[WebSearchResult]:
        _ = max_results
        self.calls.append(query)
        if self.next_results is not None:
            res = self.next_results
            self.next_results = None
            return res
        return [
            WebSearchResult(
                web_ref="W1",
                title="LangGraph Official Docs",
                url="https://langchain-ai.github.io/langgraph/",
                snippet="LangGraph builds stateful, multi-actor LLM workflows as graphs.",
            )
        ]


def make_pdf_bytes(pages: list[str]) -> bytes:
    """Create a valid text-selectable PDF in memory using PyMuPDF."""
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def make_scanned_pdf_bytes() -> bytes:
    """Create an image-only PDF with zero extractable text."""
    doc = pymupdf.open()
    page = doc.new_page()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 50, 50), 0)
    pix.clear_with(200)
    page.insert_image(pymupdf.Rect(50, 50, 200, 200), pixmap=pix)
    data = doc.tobytes()
    doc.close()
    return data


def make_docx_bytes(
    sections: list[tuple[str, str]],
    table_rows: list[list[str]] | None = None,
) -> bytes:
    """Create a valid DOCX file in memory with headings, paragraphs, and optional table."""
    document = docx.Document()
    for heading, body in sections:
        document.add_heading(heading, level=1)
        document.add_paragraph(body)
    if table_rows:
        table = document.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, val in enumerate(row):
                table.cell(r_idx, c_idx).text = val
    buf = BytesIO()
    document.save(buf)
    return buf.getvalue()


@pytest.fixture
def fake_llm() -> FakeLLMProvider:
    return FakeLLMProvider()


@pytest.fixture
def fake_embedder() -> FakeEmbeddingProvider:
    return FakeEmbeddingProvider()


@pytest.fixture
def fake_web() -> FakeWebSearchProvider:
    return FakeWebSearchProvider()


@pytest.fixture
async def test_context(
    tmp_path: Path,
    fake_embedder: FakeEmbeddingProvider,
    fake_llm: FakeLLMProvider,
    fake_web: FakeWebSearchProvider,
) -> AsyncIterator[dict]:
    """Spin up full FastAPI app backed by temp SQLite + in-memory Qdrant + fakes."""
    db_file = tmp_path / "test.db"
    upload_dir = tmp_path / "uploads"
    log_file = tmp_path / "test_app.log"

    settings = Settings(
        _env_file=None,
        app_env="test",
        allow_dev_user_fallback=False,
        log_file_path=str(log_file),
        database_url=f"sqlite+aiosqlite:///{db_file}",
        qdrant_url=None,
        qdrant_local_path=str(tmp_path / "qdrant_test"),
        qdrant_collection_name="test_chunks",
        upload_dir=str(upload_dir),
        max_upload_bytes=1024 * 1024,
        embedding_provider="sentence_transformers",
        embedding_model="fake-bge-small",
        embedding_dimension=384,
        llm_provider="groq",
        llm_model="fake-groq-oss-20b",
        groq_api_key="gsk_test_placeholder_not_real",
        min_similarity_score=0.2,
    )

    qdrant_client = QdrantClient(":memory:")
    vector_store = QdrantVectorStore(settings, client=qdrant_client)
    container: AppContainer = build_app_container(
        settings,
        embedding_provider=fake_embedder,
        llm_provider=fake_llm,
        web_search_provider=fake_web,
        vector_store=vector_store,
    )

    async with container.engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with container.session_factory() as session:
        user_a = await AuthService.ensure_api_user(
            session,
            email="user_a@test.local",
            raw_api_key="key-user-a",
            password="PasswordA!1",
            full_name="User Alpha",
            role=UserRole.USER,
        )
        user_b = await AuthService.ensure_api_user(
            session,
            email="user_b@test.local",
            raw_api_key="key-user-b",
            password="PasswordB!1",
            full_name="User Beta",
            role=UserRole.USER,
        )
        admin_user = await AuthService.ensure_api_user(
            session,
            email="admin@test.local",
            raw_api_key="key-admin",
            password="AdminPass!1",
            full_name="Test Admin",
            role=UserRole.ADMIN,
        )
        await session.commit()
        user_a_id: UUID = user_a.id
        user_b_id: UUID = user_b.id
        admin_id: UUID = admin_user.id

    app = create_app(settings, container=container)
    async with (
        LifespanManager(app) as manager,
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=manager.app),
            base_url="http://testserver",
        ) as client,
    ):
        yield {
            "client": client,
            "container": container,
            "settings": settings,
            "log_file": log_file,
            "fake_llm": fake_llm,
            "fake_embedder": fake_embedder,
            "fake_web": fake_web,
            "user_a_id": user_a_id,
            "user_b_id": user_b_id,
            "admin_id": admin_id,
            "headers_a": {"Authorization": "Bearer key-user-a"},
            "headers_b": {"Authorization": "Bearer key-user-b"},
            "headers_admin": {"Authorization": "Bearer key-admin"},
            "upstream_error_cls": UpstreamProviderError,
        }
