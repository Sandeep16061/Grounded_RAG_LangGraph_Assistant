"""API contract tests using ASGI AsyncClient and mocked AI providers."""

from uuid import uuid4

from app.core.exceptions import UpstreamTimeoutError
from app.providers.base import LLMGenerationResult
from tests.conftest import make_docx_bytes, make_pdf_bytes, make_scanned_pdf_bytes


async def test_health_and_ready_endpoints(test_context: dict) -> None:
    client = test_context["client"]

    health = await client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert "X-Request-ID" in health.headers

    ready = await client.get("/api/v1/ready")
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"
    assert ready.json()["database"]["status"] == "up"
    assert ready.json()["qdrant"]["status"] == "up"


async def test_unauthenticated_and_invalid_token_rejected(test_context: dict) -> None:
    client = test_context["client"]

    missing = await client.get("/api/v1/documents")
    assert missing.status_code == 401
    assert missing.json()["error"]["code"] == "UNAUTHORIZED"

    wrong = await client.get("/api/v1/documents", headers={"Authorization": "Bearer wrong-key"})
    assert wrong.status_code == 401


async def test_upload_validation_rejects_bad_type_magic_and_oversized(test_context: dict) -> None:
    client = test_context["client"]
    headers = test_context["headers_a"]

    bad_ext = await client.post(
        "/api/v1/documents/upload",
        headers=headers,
        files={"file": ("malware.exe", b"MZ\x90\x00", "application/octet-stream")},
    )
    assert bad_ext.status_code == 415
    assert bad_ext.json()["error"]["code"] == "UNSUPPORTED_FILE_TYPE"

    spoofed_pdf = await client.post(
        "/api/v1/documents/upload",
        headers=headers,
        files={"file": ("fake.pdf", b"NOT_A_PDF_HEADER", "application/pdf")},
    )
    assert spoofed_pdf.status_code == 415

    oversized = await client.post(
        "/api/v1/documents/upload",
        headers=headers,
        files={"file": ("big.txt", b"a" * (1024 * 1024 + 50), "text/plain")},
    )
    assert oversized.status_code == 413
    assert oversized.json()["error"]["code"] == "FILE_TOO_LARGE"


async def test_scanned_pdf_marks_job_failed(test_context: dict) -> None:
    client = test_context["client"]
    headers = test_context["headers_a"]

    upload = await client.post(
        "/api/v1/documents/upload",
        headers=headers,
        files={"file": ("scan.pdf", make_scanned_pdf_bytes(), "application/pdf")},
    )
    assert upload.status_code == 202
    doc_id = upload.json()["document_id"]

    detail = await client.get(f"/api/v1/documents/{doc_id}", headers=headers)
    assert detail.status_code == 200
    body = detail.json()
    assert body["status"] == "FAILED"
    assert body["error_code"] == "SCANNED_PDF_UNSUPPORTED"


async def test_end_to_end_upload_ask_isolation_and_delete(test_context: dict) -> None:
    client = test_context["client"]
    headers_a = test_context["headers_a"]
    headers_b = test_context["headers_b"]
    fake_llm = test_context["fake_llm"]

    pdf_bytes = make_pdf_bytes(
        [
            "Security overview: Customer audit logs are encrypted at rest.",
            "Retention policy: Customer audit logs are retained for 365 days in hot storage.",
        ]
    )
    upload = await client.post(
        "/api/v1/documents/upload",
        headers=headers_a,
        files={"file": ("security_policy.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload.status_code == 202
    doc_id = upload.json()["document_id"]

    detail_a = await client.get(f"/api/v1/documents/{doc_id}", headers=headers_a)
    assert detail_a.status_code == 200
    assert detail_a.json()["status"] == "COMPLETED"
    assert detail_a.json()["page_count"] == 2
    assert detail_a.json()["chunk_count"] >= 2

    # User B cannot access or delete User A's document
    detail_b = await client.get(f"/api/v1/documents/{doc_id}", headers=headers_b)
    assert detail_b.status_code == 404
    del_b = await client.delete(f"/api/v1/documents/{doc_id}", headers=headers_b)
    assert del_b.status_code == 404

    # Create session and ask grounded question
    sess_resp = await client.post(
        "/api/v1/chat/sessions",
        headers=headers_a,
        json={"title": "Security Audit"},
    )
    assert sess_resp.status_code == 201
    session_id = sess_resp.json()["session_id"]

    fake_llm.next_result = LLMGenerationResult(
        answer="Customer audit logs are retained for 365 days in hot storage.",
        is_answerable=True,
        cited_chunk_ids=["C1"],
        model_used="fake-groq-oss-20b",
        prompt_tokens=210,
        completion_tokens=16,
    )
    ask_resp = await client.post(
        "/api/v1/chat/ask",
        headers=headers_a,
        json={
            "session_id": session_id,
            "question": "How long are customer audit logs retained in hot storage?",
            "document_ids": [doc_id],
            "top_k": 4,
        },
    )
    assert ask_resp.status_code == 200
    ask_data = ask_resp.json()
    assert ask_data["is_grounded"] is True
    assert len(ask_data["citations"]) == 1
    assert ask_data["citations"][0]["filename"] == "security_policy.pdf"
    assert ask_data["prediction_context"] is not None
    assert ask_data["prediction_context"]["llm_model"] == "fake-groq-oss-20b"
    assert len(ask_data["prediction_context"]["retrieved_chunks"]) >= 1

    # User B asking in strict_docs receives abstention (cannot retrieve User A's vectors)
    ask_b = await client.post(
        "/api/v1/chat/ask",
        headers=headers_b,
        json={
            "question": "How long are customer audit logs retained?",
            "chat_mode": "strict_docs",
        },
    )
    assert ask_b.status_code == 200
    assert ask_b.json()["is_grounded"] is False
    assert ask_b.json()["response_mode"] == "abstained"

    # User B greeting in hybrid chat mode uses conversational AI reply cleanly
    fake_llm.next_result = LLMGenerationResult(
        answer="Hello! How can I help you today?",
        is_answerable=True,
        cited_chunk_ids=[],
        cited_web_ids=[],
        model_used="fake-groq-oss-20b",
        response_mode="chat",
    )
    chat_b = await client.post(
        "/api/v1/chat/ask",
        headers=headers_b,
        json={"question": "hello", "chat_mode": "hybrid"},
    )
    assert chat_b.status_code == 200
    assert chat_b.json()["response_mode"] == "chat"
    assert chat_b.json()["is_grounded"] is False

    # Web-only mode runs LangGraph web_search -> synthesize_answer and persists web_sources + trace
    fake_llm.next_result = LLMGenerationResult(
        answer="LangGraph builds stateful multi-actor LLM graphs.",
        is_answerable=True,
        cited_chunk_ids=[],
        cited_web_ids=["W1"],
        model_used="fake-groq-oss-20b",
        response_mode="web_grounded",
    )
    web_b = await client.post(
        "/api/v1/chat/ask",
        headers=headers_b,
        json={"question": "What is LangGraph?", "chat_mode": "web_only"},
    )
    assert web_b.status_code == 200
    web_body = web_b.json()
    assert web_body["response_mode"] == "web_grounded"
    assert web_body["is_grounded"] is True
    assert web_body["node_trace"] == [
        "route_query",
        "web_search",
        "synthesize_answer",
        "verify_claims",
    ]
    assert web_body["verification_report"] is not None
    assert web_body["verification_report"]["total_claims"] == 1
    assert len(web_body["web_sources"]) == 1
    assert web_body["web_sources"][0]["url"] == "https://langchain-ai.github.io/langgraph/"

    web_sess = await client.get(
        f"/api/v1/chat/sessions/{web_body['session_id']}",
        headers=headers_b,
    )
    assert web_sess.status_code == 200
    assert len(web_sess.json()["messages"][1]["web_sources"]) == 1
    assert web_sess.json()["messages"][1]["node_trace"] == [
        "route_query",
        "web_search",
        "synthesize_answer",
        "verify_claims",
    ]
    assert web_sess.json()["messages"][1]["verification_report"] is not None
    assert web_sess.json()["messages"][1]["prediction_context"] is not None
    assert len(web_sess.json()["messages"][1]["prediction_context"]["web_candidates"]) == 1

    # Delete User A's document and verify session history still preserves citations cleanly
    del_a = await client.delete(f"/api/v1/documents/{doc_id}", headers=headers_a)
    assert del_a.status_code == 200
    assert del_a.json()["deleted"] is True
    assert del_a.json()["vectors_deleted"] is True
    assert del_a.json()["file_deleted"] is True

    after_del = await client.get(f"/api/v1/documents/{doc_id}", headers=headers_a)
    assert after_del.status_code == 404

    history = await client.get(f"/api/v1/chat/sessions/{session_id}", headers=headers_a)
    assert history.status_code == 200
    assert len(history.json()["messages"]) == 2
    assert history.json()["messages"][1]["citations"][0]["filename"] == "security_policy.pdf"
    assert history.json()["messages"][1]["citations"][0]["document_id"] is None


async def test_docx_upload_validation_errors_and_llm_timeout(test_context: dict) -> None:
    client = test_context["client"]
    headers = test_context["headers_a"]
    fake_llm = test_context["fake_llm"]

    docx_bytes = make_docx_bytes(
        sections=[("API Rate Limits", "Free tier permits 30 requests per minute.")],
    )
    up = await client.post(
        "/api/v1/documents/upload",
        headers=headers,
        files={
            "file": (
                "limits.docx",
                docx_bytes,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert up.status_code == 202

    # Invalid ask payload -> 422 unified ErrorResponse
    invalid = await client.post(
        "/api/v1/chat/ask",
        headers=headers,
        json={"question": "   "},
    )
    assert invalid.status_code == 422
    assert invalid.json()["error"]["code"] == "REQUEST_VALIDATION_ERROR"

    # Missing document returns 404
    missing_doc = await client.get(f"/api/v1/documents/{uuid4()}", headers=headers)
    assert missing_doc.status_code == 404

    # List documents with status filter
    listed = await client.get("/api/v1/documents?status=COMPLETED", headers=headers)
    assert listed.status_code == 200
    assert listed.json()["total"] == 1
    assert listed.json()["items"][0]["filename"] == "limits.docx"

    # Asking against missing session_id or unknown document_ids returns 404
    bad_sess = await client.post(
        "/api/v1/chat/ask",
        headers=headers,
        json={"session_id": str(uuid4()), "question": "What are the limits?"},
    )
    assert bad_sess.status_code == 404

    bad_doc_scope = await client.post(
        "/api/v1/chat/ask",
        headers=headers,
        json={"question": "What are the limits?", "document_ids": [str(uuid4())]},
    )
    assert bad_doc_scope.status_code == 404

    # Simulated upstream LLM timeout returns 504 without leaking internals
    fake_llm.next_error = UpstreamTimeoutError("LLM request timed out.")
    timeout_resp = await client.post(
        "/api/v1/chat/ask",
        headers=headers,
        json={"question": "What are the API rate limits for free tier?"},
    )
    assert timeout_resp.status_code == 504
    assert timeout_resp.json()["error"]["code"] == "UPSTREAM_TIMEOUT"


async def test_ask_with_failed_doc_scope_returns_not_ready(test_context: dict) -> None:
    client = test_context["client"]
    headers = test_context["headers_a"]

    upload = await client.post(
        "/api/v1/documents/upload",
        headers=headers,
        files={"file": ("scan.pdf", make_scanned_pdf_bytes(), "application/pdf")},
    )
    assert upload.status_code == 202
    failed_doc_id = upload.json()["document_id"]

    ask_failed = await client.post(
        "/api/v1/chat/ask",
        headers=headers,
        json={"question": "What is in scan.pdf?", "document_ids": [failed_doc_id]},
    )
    assert ask_failed.status_code == 400
    assert ask_failed.json()["error"]["code"] == "DOCUMENTS_NOT_READY"
