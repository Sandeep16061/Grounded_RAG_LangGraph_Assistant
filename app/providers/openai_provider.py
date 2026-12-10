"""Optional modular OpenAI provider (install extra: `uv sync --extra providers`)."""

from app.core.exceptions import ConfigurationError, UpstreamProviderError
from app.providers.base import GroundedLLMOutput, LLMGenerationResult


class OpenAIEmbeddingProvider:
    """OpenAI embedding adapter using AsyncOpenAI."""

    def __init__(
        self,
        *,
        api_key: str | None,
        model_name: str = "text-embedding-3-small",
        dimension: int = 768,
    ) -> None:
        if not api_key:
            raise ConfigurationError("OPENAI_API_KEY must be set when EMBEDDING_PROVIDER='openai'.")
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:
            raise ConfigurationError(
                "openai is not installed. Run `uv sync --extra providers`."
            ) from exc
        self.model_name = model_name
        self.dimension = dimension
        self.client = AsyncOpenAI(api_key=api_key)

    async def embed_documents(
        self, texts: list[str], *, title: str | None = None
    ) -> list[list[float]]:
        _ = title
        if not texts:
            return []
        try:
            response = await self.client.embeddings.create(
                model=self.model_name,
                input=texts,
                dimensions=self.dimension,
            )
            return [item.embedding for item in response.data]
        except Exception as exc:
            raise UpstreamProviderError(
                "OpenAI document embedding failed.",
                code="EMBEDDING_ERROR",
            ) from exc

    async def embed_query(self, query: str) -> list[float]:
        vectors = await self.embed_documents([query])
        return vectors[0]


class OpenAILLMProvider:
    """OpenAI Responses API adapter using Pydantic text_format."""

    def __init__(
        self,
        *,
        api_key: str | None,
        model_name: str = "gpt-5.4-nano",
        temperature: float = 0.1,
        max_tokens: int = 1024,
        timeout_seconds: float = 30.0,
    ) -> None:
        if not api_key:
            raise ConfigurationError("OPENAI_API_KEY must be set when LLM_PROVIDER='openai'.")
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:
            raise ConfigurationError(
                "openai is not installed. Run `uv sync --extra providers`."
            ) from exc
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.client = AsyncOpenAI(api_key=api_key, timeout=timeout_seconds)

    async def generate_grounded_answer(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMGenerationResult:
        try:
            response = await self.client.responses.parse(
                model=self.model_name,
                input=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=self.temperature,
                max_output_tokens=self.max_tokens,
                text_format=GroundedLLMOutput,
            )
            parsed: GroundedLLMOutput = response.output_parsed
        except Exception as exc:
            raise UpstreamProviderError(
                "Upstream OpenAI LLM request failed.",
                code="LLM_PROVIDER_ERROR",
            ) from exc

        usage = getattr(response, "usage", None)
        return LLMGenerationResult(
            answer=parsed.answer.strip(),
            is_answerable=parsed.is_answerable,
            cited_chunk_ids=parsed.cited_chunk_ids,
            cited_web_ids=parsed.cited_web_ids,
            model_used=self.model_name,
            response_mode=parsed.response_mode,
            prompt_tokens=getattr(usage, "input_tokens", None),
            completion_tokens=getattr(usage, "output_tokens", None),
        )
