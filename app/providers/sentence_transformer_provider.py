"""Zero-cost local embedding provider powered by Sentence Transformers."""

import asyncio
import logging

from app.core.exceptions import ConfigurationError, UpstreamProviderError

logger = logging.getLogger(__name__)

_BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class SentenceTransformerEmbeddingProvider:
    """Local CPU/GPU embedding generator (default: BAAI/bge-small-en-v1.5, 384 dims)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        *,
        expected_dimension: int = 384,
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.dimension = expected_dimension
        self.batch_size = batch_size
        self._model = None
        self._lock = asyncio.Lock()

    def _load_sync(self):
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(self.model_name, device="cpu")
        actual_dim = model.get_embedding_dimension()
        if actual_dim != self.dimension:
            raise ConfigurationError(
                f"Embedding model {self.model_name} outputs {actual_dim} dims, "
                f"but EMBEDDING_DIMENSION is set to {self.dimension}."
            )
        logger.info(
            "Loaded local SentenceTransformer model=%s dimension=%s",
            self.model_name,
            actual_dim,
        )
        return model

    async def _get_model(self):
        if self._model is not None:
            return self._model
        async with self._lock:
            if self._model is None:
                self._model = await asyncio.to_thread(self._load_sync)
        return self._model

    async def warmup(self) -> None:
        """Eagerly load embedding model during application startup."""
        await self._get_model()

    def _encode_sync(self, model, texts: list[str]) -> list[list[float]]:
        vectors = model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vec.tolist() for vec in vectors]

    async def embed_documents(
        self, texts: list[str], *, title: str | None = None
    ) -> list[list[float]]:
        _ = title
        if not texts:
            return []
        try:
            model = await self._get_model()
            return await asyncio.to_thread(self._encode_sync, model, texts)
        except ConfigurationError:
            raise
        except Exception as exc:
            logger.exception("Local document embedding failed")
            raise UpstreamProviderError(
                "Failed to generate document embeddings locally.",
                code="EMBEDDING_ERROR",
            ) from exc

    async def embed_query(self, query: str) -> list[float]:
        formatted = (
            f"{_BGE_QUERY_INSTRUCTION}{query}"
            if "bge" in self.model_name.lower()
            else query
        )
        try:
            model = await self._get_model()
            vectors = await asyncio.to_thread(self._encode_sync, model, [formatted])
            return vectors[0]
        except ConfigurationError:
            raise
        except Exception as exc:
            logger.exception("Local query embedding failed")
            raise UpstreamProviderError(
                "Failed to generate query embedding locally.",
                code="EMBEDDING_ERROR",
            ) from exc
