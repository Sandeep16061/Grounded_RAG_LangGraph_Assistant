"""Optional modular Google Gemini provider (install extra: `uv sync --extra providers`)."""

import math

from app.core.exceptions import ConfigurationError, UpstreamProviderError
from app.providers.base import GroundedLLMOutput, LLMGenerationResult


def _l2_normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return vector
    return [v / norm for v in vector]


class GeminiEmbeddingProvider:
    """Google GenAI embedding adapter supporting MRL dimensionality & task types."""

    def __init__(
        self,
        *,
        api_key: str | None,
        model_name: str = "gemini-embedding-001",
        dimension: int = 768,
    ) -> None:
        if not api_key:
            raise ConfigurationError("GEMINI_API_KEY must be set when EMBEDDING_PROVIDER='gemini'.")
        try:
            from google import genai
        except ImportError as exc:
            raise ConfigurationError(
                "google-genai is not installed. Run `uv sync --extra providers`."
            ) from exc
        self.model_name = model_name
        self.dimension = dimension
        self.client = genai.Client(api_key=api_key)

    async def embed_documents(
        self, texts: list[str], *, title: str | None = None
    ) -> list[list[float]]:
        from google.genai import types

        if not texts:
            return []
        try:
            response = await self.client.aio.models.embed_content(
                model=self.model_name,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_DOCUMENT",
                    title=title,
                    output_dimensionality=self.dimension,
                ),
            )
            return [_l2_normalize(list(emb.values)) for emb in response.embeddings]
        except Exception as exc:
            raise UpstreamProviderError(
                "Gemini document embedding failed.",
                code="EMBEDDING_ERROR",
            ) from exc

    async def embed_query(self, query: str) -> list[float]:
        from google.genai import types

        try:
            response = await self.client.aio.models.embed_content(
                model=self.model_name,
                contents=query,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_QUERY",
                    output_dimensionality=self.dimension,
                ),
            )
            return _l2_normalize(list(response.embeddings[0].values))
        except Exception as exc:
            raise UpstreamProviderError(
                "Gemini query embedding failed.",
                code="EMBEDDING_ERROR",
            ) from exc


class GeminiLLMProvider:
    """Google GenAI LLM adapter using native Pydantic structured output."""

    def __init__(
        self,
        *,
        api_key: str | None,
        model_name: str = "gemini-3.5-flash-lite",
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> None:
        if not api_key:
            raise ConfigurationError("GEMINI_API_KEY must be set when LLM_PROVIDER='gemini'.")
        try:
            from google import genai
        except ImportError as exc:
            raise ConfigurationError(
                "google-genai is not installed. Run `uv sync --extra providers`."
            ) from exc
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.client = genai.Client(api_key=api_key)

    async def generate_grounded_answer(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMGenerationResult:
        from google.genai import types

        try:
            response = await self.client.aio.models.generate_content(
                model=self.model_name,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=self.temperature,
                    max_output_tokens=self.max_tokens,
                    response_mime_type="application/json",
                    response_schema=GroundedLLMOutput,
                ),
            )
            parsed = GroundedLLMOutput.model_validate_json(response.text)
        except Exception as exc:
            raise UpstreamProviderError(
                "Upstream Gemini LLM request failed.",
                code="LLM_PROVIDER_ERROR",
            ) from exc

        usage = getattr(response, "usage_metadata", None)
        return LLMGenerationResult(
            answer=parsed.answer.strip(),
            is_answerable=parsed.is_answerable,
            cited_chunk_ids=parsed.cited_chunk_ids,
            cited_web_ids=parsed.cited_web_ids,
            model_used=self.model_name,
            response_mode=parsed.response_mode,
            prompt_tokens=getattr(usage, "prompt_token_count", None),
            completion_tokens=getattr(usage, "candidates_token_count", None),
        )
