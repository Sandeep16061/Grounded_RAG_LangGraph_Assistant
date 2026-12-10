"""Groq API LLM provider using official async Groq SDK and structured outputs."""

import logging

from groq import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AsyncGroq,
    BadRequestError,
    RateLimitError,
)
from groq.types.chat.completion_create_params import (
    ResponseFormatResponseFormatJsonObject,
    ResponseFormatResponseFormatJsonSchema,
)
from pydantic import ValidationError as PydanticValidationError
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.core.exceptions import (
    ConfigurationError,
    UpstreamProviderError,
    UpstreamTimeoutError,
)
from app.providers.base import GroundedLLMOutput, LLMGenerationResult

logger = logging.getLogger(__name__)

_STRICT_SCHEMA_PAYLOAD: ResponseFormatResponseFormatJsonSchema = {
    "type": "json_schema",
    "json_schema": {
        "name": "grounded_rag_answer",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "response_mode": {
                    "type": "string",
                    "enum": [
                        "grounded",
                        "web_grounded",
                        "hybrid_grounded",
                        "chat",
                        "abstained",
                    ],
                },
                "is_answerable": {"type": "boolean"},
                "answer": {"type": "string"},
                "cited_chunk_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "cited_web_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
            "required": [
                "response_mode",
                "is_answerable",
                "answer",
                "cited_chunk_ids",
                "cited_web_ids",
            ],
            "additionalProperties": False,
        },
    },
}

_JSON_OBJECT_PAYLOAD: ResponseFormatResponseFormatJsonObject = {"type": "json_object"}


class GroqLLMProvider:
    """Async Groq inference provider supporting free-tier open-weight models."""

    def __init__(
        self,
        *,
        api_key: str | None,
        model_name: str = "openai/gpt-oss-20b",
        temperature: float = 0.1,
        max_tokens: int = 1024,
        timeout_seconds: float = 30.0,
    ) -> None:
        if not api_key:
            raise ConfigurationError("GROQ_API_KEY must be set when LLM_PROVIDER='groq'.")
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.client = AsyncGroq(
            api_key=api_key,
            timeout=timeout_seconds,
            max_retries=0,
        )

    @retry(
        retry=retry_if_exception_type((RateLimitError, APIConnectionError, APITimeoutError)),
        wait=wait_exponential(multiplier=1, min=1, max=6),
        stop=stop_after_attempt(3),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    async def _call_chat_completion(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_format: (
            ResponseFormatResponseFormatJsonSchema | ResponseFormatResponseFormatJsonObject
        ),
    ):
        return await self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            response_format=response_format,
        )

    async def generate_grounded_answer(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMGenerationResult:
        try:
            try:
                completion = await self._call_chat_completion(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    response_format=_STRICT_SCHEMA_PAYLOAD,
                )
            except BadRequestError as exc:
                # Fallback for models supporting json_object rather than strict json_schema
                logger.warning(
                    "Groq model=%s rejected json_schema (%s); falling back to json_object",
                    self.model_name,
                    getattr(exc, "status_code", 400),
                )
                completion = await self._call_chat_completion(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    response_format=_JSON_OBJECT_PAYLOAD,
                )
        except APITimeoutError as exc:
            logger.error("Groq request timed out for model=%s", self.model_name)
            raise UpstreamTimeoutError("LLM request timed out.") from exc
        except RateLimitError as exc:
            logger.warning("Groq rate limit exceeded for model=%s", self.model_name)
            raise UpstreamProviderError(
                "LLM rate limit reached on free tier; please retry shortly.",
                code="LLM_RATE_LIMITED",
            ) from exc
        except APIError as exc:
            logger.error("Groq API error for model=%s: %s", self.model_name, type(exc).__name__)
            raise UpstreamProviderError(
                "Upstream Groq LLM request failed.",
                code="LLM_PROVIDER_ERROR",
            ) from exc

        raw_content = (completion.choices[0].message.content or "").strip()
        try:
            parsed = GroundedLLMOutput.model_validate_json(raw_content)
        except PydanticValidationError as exc:
            logger.error("Groq returned invalid JSON payload for model=%s", self.model_name)
            raise UpstreamProviderError(
                "LLM returned malformed structured response.",
                code="LLM_INVALID_OUTPUT",
            ) from exc

        usage = getattr(completion, "usage", None)
        return LLMGenerationResult(
            answer=parsed.answer.strip(),
            is_answerable=parsed.is_answerable,
            cited_chunk_ids=parsed.cited_chunk_ids,
            cited_web_ids=parsed.cited_web_ids,
            model_used=self.model_name,
            response_mode=parsed.response_mode,
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
        )
