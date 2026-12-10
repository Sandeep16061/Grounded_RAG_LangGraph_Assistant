"""API contract tests using ASGI AsyncClient and mocked AI providers."""

import json
from uuid import uuid4

from app.exceptions import UpstreamTimeoutError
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
    # Execution traces & internal context are hidden from standard users
    assert ask_data["node_trace"] == []
    assert ask_data["prediction_context"] is None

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
    assert web_body["node_trace"] == []
    assert web_body["prediction_context"] is None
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
    assert web_sess.json()["messages"][1]["node_trace"] == []
    assert web_sess.json()["messages"][1]["prediction_context"] is None
    assert web_sess.json()["messages"][1]["verification_report"] is not None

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


async def test_auth_roles_and_admin_all_and_individual_logs(test_context: dict) -> None:
    client = test_context["client"]
    user_a_id = str(test_context["user_a_id"])
    admin_id = str(test_context["admin_id"])
    log_file = test_context["log_file"]

    # 1. Standard user signup enforces 'user' role and rejects duplicate emails
    reg = await client.post(
        "/api/v1/auth/register",
        json={
            "email": "NewMember@Example.com",
            "password": "StrongPassword!1",
            "full_name": "New Member",
        },
    )
    assert reg.status_code == 201
    reg_body = reg.json()
    assert reg_body["token_type"] == "bearer"
    assert reg_body["user"]["email"] == "newmember@example.com"
    assert reg_body["user"]["role"] == "user"
    user_headers = {"Authorization": f"Bearer {reg_body['access_token']}"}

    dup = await client.post(
        "/api/v1/auth/register",
        json={"email": "newmember@example.com", "password": "StrongPassword!1"},
    )
    assert dup.status_code == 409

    # 2. Bad login rejected; valid password login works for user & seeded admin
    bad_login = await client.post(
        "/api/v1/auth/login",
        json={"email": "newmember@example.com", "password": "WrongPassword"},
    )
    assert bad_login.status_code == 401

    me = await client.get("/api/v1/auth/me", headers=user_headers)
    assert me.status_code == 200
    assert me.json()["email"] == "newmember@example.com"
    assert me.json()["role"] == "user"

    admin_login = await client.post(
        "/api/v1/auth/login",
        json={"email": "admin@test.local", "password": "AdminPass!1"},
    )
    assert admin_login.status_code == 200
    assert admin_login.json()["user"]["role"] == "admin"
    admin_headers = {"Authorization": f"Bearer {admin_login.json()['access_token']}"}

    # 3. Standard users get 403 Forbidden on admin endpoints
    for path in ("/api/v1/admin/users", "/api/v1/admin/logs", "/api/v1/admin/logs/test_app.log:1"):
        denied = await client.get(path, headers=user_headers)
        assert denied.status_code == 403
        assert denied.json()["error"]["code"] == "FORBIDDEN"

    # 3b. Admin role gets 403 Forbidden on document and chat endpoints (logging only)
    for method, path, payload in (
        ("GET", "/api/v1/documents", None),
        ("POST", "/api/v1/chat/sessions", {"title": "Denied"}),
        ("POST", "/api/v1/chat/ask", {"question": "hi"}),
    ):
        admin_denied = await client.request(method, path, headers=admin_headers, json=payload)
        assert admin_denied.status_code == 403
        assert admin_denied.json()["error"]["code"] == "FORBIDDEN"

    # 4. Seed sample redacted JSON log lines to verify All Logs + Individual User + Individual Log
    sample_lines = [
        json.dumps(
            {
                "ts": "2026-12-10T10:00:00+00:00",
                "level": "INFO",
                "logger": "app.http",
                "request_id": "req-alpha-001",
                "user_id": user_a_id,
                "message": "POST /api/v1/chat/ask -> 200 (812 ms)",
            }
        ),
        json.dumps(
            {
                "ts": "2026-12-10T10:00:01+00:00",
                "level": "WARNING",
                "logger": "app.rag",
                "request_id": "req-alpha-001",
                "user_id": user_a_id,
                "message": "Fallback check with gsk_secret_should_be_redacted",
            }
        ),
        json.dumps(
            {
                "ts": "2026-12-10T10:05:00+00:00",
                "level": "ERROR",
                "logger": "app.services",
                "request_id": "req-admin-999",
                "user_id": admin_id,
                "message": "Upstream timeout occurred during test",
            }
        ),
    ]
    log_file.write_text("\n".join(sample_lines) + "\n", encoding="utf-8")

    # 5. Admin inspects user directory
    users_resp = await client.get("/api/v1/admin/users", headers=admin_headers)
    assert users_resp.status_code == 200
    assert users_resp.json()["total"] == 4
    emails = {item["email"]: item["role"] for item in users_resp.json()["items"]}
    assert emails["admin@test.local"] == "admin"
    assert emails["newmember@example.com"] == "user"

    # 6. Admin inspects ALL logs & sees redaction + level counts
    all_logs = await client.get("/api/v1/admin/logs", headers=admin_headers)
    assert all_logs.status_code == 200
    all_body = all_logs.json()
    assert all_body["total"] == 3
    assert all_body["level_counts"]["WARNING"] == 1
    assert all_body["level_counts"]["ERROR"] == 1
    assert "gsk_secret_should_be_redacted" not in json.dumps(all_body)

    # 7. Admin filters logs to an individual user
    user_logs = await client.get(
        "/api/v1/admin/logs",
        headers=admin_headers,
        params={"user_id": user_a_id},
    )
    assert user_logs.status_code == 200
    assert user_logs.json()["total"] == 2
    assert all(item["user_email"] == "user_a@test.local" for item in user_logs.json()["items"])

    # 8. Admin inspects a SINGLE individual log record & receives correlated request trace
    target_log_id = user_logs.json()["items"][0]["log_id"]
    single = await client.get(f"/api/v1/admin/logs/{target_log_id}", headers=admin_headers)
    assert single.status_code == 200
    single_body = single.json()
    assert single_body["entry"]["log_id"] == target_log_id
    assert single_body["entry"]["user_email"] == "user_a@test.local"
    assert len(single_body["correlated_logs"]) == 2
    assert "gsk_secret_should_be_redacted" not in single_body["raw_json"]

    # Invalid/missing log IDs return 404 safely
    missing_log = await client.get("/api/v1/admin/logs/test_app.log:999", headers=admin_headers)
    assert missing_log.status_code == 404
    bad_id = await client.get("/api/v1/admin/logs/..%2F..%2Fetc%2Fpasswd", headers=admin_headers)
    assert bad_id.status_code == 404
