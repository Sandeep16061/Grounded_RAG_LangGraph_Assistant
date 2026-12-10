"""Unit tests for Groq provider fallback/error handling, logging, and factories."""

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import numpy as np
import pytest
from groq import APITimeoutError, BadRequestError

from app.core.config import Settings
from app.core.exceptions import ConfigurationError, UpstreamProviderError, UpstreamTimeoutError
from app.core.logging import JsonLogFormatter, configure_logging, request_id_ctx
from app.providers.factory import build_embedding_provider, build_llm_provider
from app.providers.groq_provider import GroqLLMProvider
from app.providers.sentence_transformer_provider import SentenceTransformerEmbeddingProvider


def test_json_formatter_emits_structured_fields_and_redacts() -> None:
    formatter = JsonLogFormatter()
    token = request_id_ctx.set("req-12345678")
    try:
        record = logging.LogRecord(
            name="app.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=10,
            msg="Calling API with gsk_supersecretkey123456",
            args=(),
            exc_info=None,
        )
        record.request_id = "req-12345678"
        record.user_id = "user-1"
        parsed = json.loads(formatter.format(record))
        assert parsed["request_id"] == "req-12345678"
        assert "gsk_supersecretkey123456" not in parsed["message"]
        assert "[REDACTED_GROQ_KEY]" in parsed["message"]
    finally:
        request_id_ctx.reset(token)


def test_groq_provider_requires_api_key() -> None:
    with pytest.raises(ConfigurationError):
        GroqLLMProvider(api_key=None)


async def test_groq_provider_falls_back_to_json_object_and_parses() -> None:
    provider = GroqLLMProvider(api_key="gsk_dummy_key_for_unit_test", model_name="llama-test")

    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp_400 = httpx.Response(400, request=req, json={"error": {"message": "unsupported"}})
    bad_req = BadRequestError("unsupported json_schema", response=resp_400, body=None)

    ok_completion = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=json.dumps(
                        {
                            "response_mode": "grounded",
                            "is_answerable": True,
                            "answer": "Retention is 365 days.",
                            "cited_chunk_ids": ["C1"],
                            "cited_web_ids": [],
                        }
                    )
                )
            )
        ],
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=15),
    )
    provider._call_chat_completion = AsyncMock(side_effect=[bad_req, ok_completion])  # type: ignore[method-assign]

    res = await provider.generate_grounded_answer(
        system_prompt="sys", user_prompt="usr"
    )
    assert res.is_answerable is True
    assert res.answer == "Retention is 365 days."
    assert res.cited_chunk_ids == ["C1"]
    assert res.prompt_tokens == 100


async def test_groq_provider_maps_timeout_and_invalid_json() -> None:
    provider = GroqLLMProvider(api_key="gsk_dummy_key_for_unit_test")
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    provider._call_chat_completion = AsyncMock(side_effect=APITimeoutError(request=req))  # type: ignore[method-assign]

    with pytest.raises(UpstreamTimeoutError):
        await provider.generate_grounded_answer(system_prompt="sys", user_prompt="usr")

    bad_json_completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="{not-valid-json"))],
        usage=None,
    )
    provider._call_chat_completion = AsyncMock(return_value=bad_json_completion)  # type: ignore[method-assign]
    with pytest.raises(UpstreamProviderError):
        await provider.generate_grounded_answer(system_prompt="sys", user_prompt="usr")


def test_provider_factories_construct_default_providers() -> None:
    settings = Settings(
        _env_file=None,
        groq_api_key="gsk_dummy_key_for_unit_test",
        llm_provider="groq",
        embedding_provider="sentence_transformers",
        embedding_model="BAAI/bge-small-en-v1.5",
        embedding_dimension=384,
    )
    emb = build_embedding_provider(settings)
    llm = build_llm_provider(settings)
    assert emb.dimension == 384
    assert llm.model_name == settings.llm_model


async def test_sentence_transformer_provider_prepends_bge_prefix() -> None:
    provider = SentenceTransformerEmbeddingProvider(
        model_name="BAAI/bge-small-en-v1.5",
        expected_dimension=384,
    )
    fake_model = MagicMock()
    fake_model.get_sentence_embedding_dimension.return_value = 384
    fake_model.encode.return_value = np.ones((1, 384), dtype=np.float32)
    provider._model = fake_model

    doc_vecs = await provider.embed_documents(["Passage text"])
    assert len(doc_vecs) == 1
    assert len(doc_vecs[0]) == 384
    assert fake_model.encode.call_args_list[0].args[0] == ["Passage text"]

    query_vec = await provider.embed_query("Search query")
    assert len(query_vec) == 384
    encoded_query = fake_model.encode.call_args_list[1].args[0][0]
    assert encoded_query.startswith("Represent this sentence for searching relevant passages: ")


def test_configure_logging_writes_redacted_json_file(tmp_path: Path) -> None:
    log_path = tmp_path / "logs" / "app.log"
    configure_logging(
        log_level="INFO",
        app_env="development",
        log_to_file=True,
        log_file_path=log_path,
        log_max_bytes=1024 * 1024,
        log_backup_count=2,
    )
    logger = logging.getLogger("app.test_file_logger")
    token = request_id_ctx.set("req-file-001")
    try:
        logger.info("Booted with key gsk_secretshouldneverappear")
        for h in logging.getLogger().handlers:
            h.flush()
    finally:
        request_id_ctx.reset(token)
        for h in list(logging.getLogger().handlers):
            h.close()
        logging.getLogger().handlers.clear()

    assert log_path.exists()
    content = log_path.read_text(encoding="utf-8").strip().splitlines()
    entry = json.loads(content[-1])
    assert entry["request_id"] == "req-file-001"
    assert "[REDACTED_GROQ_KEY]" in entry["message"]
    assert "gsk_secretshouldneverappear" not in entry["message"]
