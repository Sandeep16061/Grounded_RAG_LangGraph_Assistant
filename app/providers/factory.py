"""Factory builders for configured LLM and Embedding providers."""

from app.core.config import Settings
from app.core.exceptions import ConfigurationError
from app.providers.base import EmbeddingProvider, LLMProvider
from app.providers.gemini_provider import GeminiEmbeddingProvider, GeminiLLMProvider
from app.providers.groq_provider import GroqLLMProvider
from app.providers.openai_provider import OpenAIEmbeddingProvider, OpenAILLMProvider
from app.providers.sentence_transformer_provider import SentenceTransformerEmbeddingProvider
from app.providers.web_search import DDGSWebSearchProvider, WebSearchProvider


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Instantiate configured embedding provider."""
    if settings.embedding_provider == "sentence_transformers":
        return SentenceTransformerEmbeddingProvider(
            model_name=settings.embedding_model,
            expected_dimension=settings.embedding_dimension,
            batch_size=settings.embedding_batch_size,
        )
    if settings.embedding_provider == "gemini":
        return GeminiEmbeddingProvider(
            api_key=settings.gemini_api_key.get_secret_value()
            if settings.gemini_api_key
            else None,
            model_name=settings.embedding_model,
            dimension=settings.embedding_dimension,
        )
    if settings.embedding_provider == "openai":
        return OpenAIEmbeddingProvider(
            api_key=settings.openai_api_key.get_secret_value()
            if settings.openai_api_key
            else None,
            model_name=settings.embedding_model,
            dimension=settings.embedding_dimension,
        )
    raise ConfigurationError(f"Unsupported embedding provider: {settings.embedding_provider}")


def build_llm_provider(settings: Settings) -> LLMProvider:
    """Instantiate configured LLM provider."""
    if settings.llm_provider == "groq":
        return GroqLLMProvider(
            api_key=settings.groq_api_key.get_secret_value() if settings.groq_api_key else None,
            model_name=settings.llm_model,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    if settings.llm_provider == "gemini":
        return GeminiLLMProvider(
            api_key=settings.gemini_api_key.get_secret_value()
            if settings.gemini_api_key
            else None,
            model_name=settings.llm_model,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )
    if settings.llm_provider == "openai":
        return OpenAILLMProvider(
            api_key=settings.openai_api_key.get_secret_value()
            if settings.openai_api_key
            else None,
            model_name=settings.llm_model,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    raise ConfigurationError(f"Unsupported LLM provider: {settings.llm_provider}")


def build_web_search_provider(settings: Settings) -> WebSearchProvider:
    """Instantiate configured zero-cost web search provider."""
    return DDGSWebSearchProvider(timeout_seconds=settings.web_search_timeout_seconds)
