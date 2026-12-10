"""Qdrant vector store operations supporting both HTTP server and local disk persistence."""

import asyncio
import contextlib
import logging
import uuid
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from qdrant_client import QdrantClient, models

from app.core.config import Settings
from app.core.exceptions import ConfigurationError, UpstreamProviderError
from app.ingestion.chunker import TextChunk

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrievedChunk:
    """Vector search hit enriched with payload metadata."""

    chunk_ref: str
    document_id: UUID
    filename: str
    chunk_index: int
    page_number: int | None
    section_title: str | None
    content: str
    content_hash: str
    score: float


class QdrantVectorStore:
    """Manages Qdrant collection initialization, upserts, filtered search, and deletion."""

    def __init__(self, settings: Settings, client: QdrantClient | None = None) -> None:
        self.collection_name = settings.qdrant_collection_name
        self.dimension = settings.embedding_dimension
        self.is_local = not bool(settings.qdrant_url)
        if client is not None:
            self.client = client
        elif settings.qdrant_url:
            api_key = (
                settings.qdrant_api_key.get_secret_value()
                if settings.qdrant_api_key
                else None
            )
            self.client = QdrantClient(
                url=settings.qdrant_url,
                api_key=api_key,
                timeout=int(settings.qdrant_timeout_seconds),
            )
        else:
            local_path = Path(settings.qdrant_local_path or "./data/qdrant_local")
            local_path.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(local_path))

    def _ensure_collection_sync(self) -> None:
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.dimension,
                    distance=models.Distance.COSINE,
                ),
            )
            logger.info(
                "Created Qdrant collection=%s dimension=%s distance=COSINE",
                self.collection_name,
                self.dimension,
            )
        else:
            info = self.client.get_collection(self.collection_name)
            vectors_cfg = info.config.params.vectors
            if vectors_cfg is None:
                raise ConfigurationError(
                    f"Qdrant collection '{self.collection_name}' has no vector configuration."
                )
            if isinstance(vectors_cfg, dict):
                first_vec = next(iter(vectors_cfg.values()))
                actual_size = first_vec.size
                actual_dist = first_vec.distance
            else:
                actual_size = vectors_cfg.size
                actual_dist = vectors_cfg.distance

            if actual_size != self.dimension or actual_dist != models.Distance.COSINE:
                raise ConfigurationError(
                    f"Qdrant collection '{self.collection_name}' has size={actual_size}, "
                    f"distance={actual_dist}, expected size={self.dimension}, distance=COSINE."
                )

        if not self.is_local:
            for field in ("user_id", "document_id"):
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )

    async def ensure_collection(self) -> None:
        """Create or validate Qdrant collection and payload indexes."""
        await asyncio.to_thread(self._ensure_collection_sync)

    @staticmethod
    def build_point_id(document_id: UUID, chunk_index: int) -> str:
        """Deterministic UUIDv5 point ID for idempotent retries."""
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{document_id}:{chunk_index}"))

    def _upsert_sync(
        self,
        *,
        user_id: UUID,
        document_id: UUID,
        filename: str,
        chunks: list[TextChunk],
        vectors: list[list[float]],
    ) -> None:
        points = [
            models.PointStruct(
                id=self.build_point_id(document_id, chunk.chunk_index),
                vector=vector,
                payload={
                    "user_id": str(user_id),
                    "document_id": str(document_id),
                    "filename": filename,
                    "chunk_index": chunk.chunk_index,
                    "page_number": chunk.page_number,
                    "section_title": chunk.section_title,
                    "content": chunk.content,
                    "content_hash": chunk.content_hash,
                },
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]

        batch_size = 100
        for start in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=self.collection_name,
                points=points[start : start + batch_size],
                wait=True,
            )

    async def upsert_chunks(
        self,
        *,
        user_id: UUID,
        document_id: UUID,
        filename: str,
        chunks: list[TextChunk],
        vectors: list[list[float]],
    ) -> None:
        if not chunks:
            return
        try:
            await asyncio.to_thread(
                self._upsert_sync,
                user_id=user_id,
                document_id=document_id,
                filename=filename,
                chunks=chunks,
                vectors=vectors,
            )
        except Exception as exc:
            logger.exception("Qdrant upsert failed for document_id=%s", document_id)
            raise UpstreamProviderError(
                "Failed to store chunk embeddings in vector database.",
                code="QDRANT_UPSERT_ERROR",
            ) from exc

    def _search_sync(
        self,
        *,
        query_vector: list[float],
        user_id: UUID,
        document_ids: list[UUID] | None,
        top_k: int,
        score_threshold: float,
    ) -> list[RetrievedChunk]:
        conditions: list[models.Condition] = [
            models.FieldCondition(
                key="user_id",
                match=models.MatchValue(value=str(user_id)),
            )
        ]
        if document_ids:
            conditions.append(
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchAny(any=[str(doc_id) for doc_id in document_ids]),
                )
            )

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=models.Filter(must=conditions),
            limit=top_k * 2,
            score_threshold=score_threshold,
            with_payload=True,
        )

        deduped: list[RetrievedChunk] = []
        seen_hashes: set[str] = set()
        for point in response.points:
            payload = point.payload or {}
            content_hash = str(payload.get("content_hash", ""))
            if content_hash and content_hash in seen_hashes:
                continue
            if content_hash:
                seen_hashes.add(content_hash)

            deduped.append(
                RetrievedChunk(
                    chunk_ref=f"C{len(deduped) + 1}",
                    document_id=UUID(str(payload["document_id"])),
                    filename=str(payload["filename"]),
                    chunk_index=int(payload["chunk_index"]),
                    page_number=payload.get("page_number"),
                    section_title=payload.get("section_title"),
                    content=str(payload["content"]),
                    content_hash=content_hash,
                    score=float(min(max(point.score, 0.0), 1.0)),
                )
            )
            if len(deduped) >= top_k:
                break
        return deduped

    async def search(
        self,
        *,
        query_vector: list[float],
        user_id: UUID,
        document_ids: list[UUID] | None = None,
        top_k: int = 6,
        score_threshold: float = 0.38,
    ) -> list[RetrievedChunk]:
        try:
            return await asyncio.to_thread(
                self._search_sync,
                query_vector=query_vector,
                user_id=user_id,
                document_ids=document_ids,
                top_k=top_k,
                score_threshold=score_threshold,
            )
        except Exception as exc:
            logger.exception("Qdrant search failed for user_id=%s", user_id)
            raise UpstreamProviderError(
                "Vector search failed in Qdrant.",
                code="QDRANT_SEARCH_ERROR",
            ) from exc

    def _delete_document_sync(self, *, user_id: UUID, document_id: UUID) -> None:
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="user_id",
                            match=models.MatchValue(value=str(user_id)),
                        ),
                        models.FieldCondition(
                            key="document_id",
                            match=models.MatchValue(value=str(document_id)),
                        ),
                    ]
                )
            ),
            wait=True,
        )

    async def delete_document_chunks(self, *, user_id: UUID, document_id: UUID) -> None:
        try:
            await asyncio.to_thread(
                self._delete_document_sync, user_id=user_id, document_id=document_id
            )
        except Exception as exc:
            logger.exception("Qdrant delete failed for document_id=%s", document_id)
            raise UpstreamProviderError(
                "Failed to delete document vectors from Qdrant.",
                code="QDRANT_DELETE_ERROR",
            ) from exc

    async def check_ready(self) -> tuple[bool, str]:
        """Verify Qdrant instance and target collection are accessible."""
        try:
            exists = await asyncio.to_thread(
                self.client.collection_exists, self.collection_name
            )
            return (True, "ok") if exists else (False, "collection missing")
        except Exception as exc:
            return False, type(exc).__name__

    def close(self) -> None:
        """Close underlying Qdrant client resources cleanly."""
        with contextlib.suppress(Exception):
            self.client.close()
