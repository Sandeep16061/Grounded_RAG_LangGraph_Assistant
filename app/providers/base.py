"""Provider protocols, structured output contracts, and zero-cost factories."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from app.config import Settings

if TYPE_CHECKING:
    from app.providers.web import WebSearchProvider


class GroundedLLMOutput(BaseModel):
    """Strict JSON schema returned by the LLM for LangGraph RAG, web, and chat responses."""

    model_config = ConfigDict(extra="forbid")

    response_mode: Literal[
        "grounded", "web_grounded", "hybrid_grounded", "chat", "abstained"
    ] = Field(
        description=(
            "'grounded' when answered from documents, "
            "'web_grounded' when answered from web search results, "
            "'hybrid_grounded' when combining documents and web results, "
            "'chat' for conversational greetings, memory, or general AI help, "
            "'abstained' when asked for missing private document facts."
        )
    )
    is_answerable: bool = Field(
        description=(
            "True when answered via documents, web, or conversation/general chat; "
            "False when abstaining."
        )
    )
    answer: str = Field(
        description=(
            "Clear, well-explained answer or conversational reply, or explicit insufficiency note."
        )
    )
    cited_chunk_ids: list[str] = Field(
        description="Exact chunk_id strings (e.g. 'C1', 'C2') supporting the answer."
    )
    cited_web_ids: list[str] = Field(
        description="Exact web_id strings (e.g. 'W1', 'W2') supporting the answer."
    )


@dataclass(frozen=True)
class LLMGenerationResult:
    """Normalized LLM generation output with token usage telemetry."""

    answer: str
    is_answerable: bool
    cited_chunk_ids: list[str]
    model_used: str
    cited_web_ids: list[str] = field(default_factory=list)
    response_mode: Literal[
        "grounded", "web_grounded", "hybrid_grounded", "chat", "abstained"
    ] = "grounded"
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class EmbeddingProvider(Protocol):
    """Abstract dense text embedding provider."""

    model_name: str
    dimension: int

    async def embed_documents(
        self, texts: list[str], *, title: str | None = None
    ) -> list[list[float]]: ...

    async def embed_query(self, query: str) -> list[float]: ...


class LLMProvider(Protocol):
    """Abstract LLM inference provider."""

    model_name: str

    async def generate_grounded_answer(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMGenerationResult: ...


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Instantiate configured zero-cost embedding provider."""
    from app.providers.embedder import SentenceTransformerEmbeddingProvider

    return SentenceTransformerEmbeddingProvider(
        model_name=settings.embedding_model,
        expected_dimension=settings.embedding_dimension,
        batch_size=settings.embedding_batch_size,
    )


def build_llm_provider(settings: Settings) -> LLMProvider:
    """Instantiate configured Groq LLM provider."""
    from app.providers.groq import GroqLLMProvider

    return GroqLLMProvider(
        api_key=settings.groq_api_key.get_secret_value() if settings.groq_api_key else None,
        model_name=settings.llm_model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        timeout_seconds=settings.llm_timeout_seconds,
    )


def build_web_search_provider(settings: Settings) -> "WebSearchProvider":
    """Instantiate configured zero-cost web search provider."""
    from app.providers.web import DDGSWebSearchProvider

    return DDGSWebSearchProvider(timeout_seconds=settings.web_search_timeout_seconds)
