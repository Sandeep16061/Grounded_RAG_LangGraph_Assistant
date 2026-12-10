# REST API Reference (`/api/v1`)

Interactive OpenAPI/Swagger documentation is available at **`http://127.0.0.1:8000/docs`** when running the backend.

## Authentication & Headers

- **Header**: `Authorization: Bearer <API_KEY>`
- In `development` mode with `ALLOW_DEV_USER_FALLBACK=true`, requests without an `Authorization` header fall back to the seeded dev user (`dev@local.dev`). Outside `development`, missing or invalid Bearer tokens return **`401 Unauthorized`**.
- Optional header: `X-Request-ID` (8–64 alphanumeric/`-`/`_` chars) is echoed on responses and attached to every log entry.

## Standard Error Format

All application and validation errors return a consistent `ErrorResponse` payload without exposing internal stack traces:

```json
{
  "error": {
    "code": "UNSUPPORTED_FILE_TYPE",
    "message": "Only valid .pdf, .docx, and .txt files are supported.",
    "request_id": "90a94b56acec4fa7"
  }
}
```

---

## Document Management Endpoints

### 1. Upload Document — `POST /api/v1/documents/upload`
- **Content-Type**: `multipart/form-data` (field `file`)
- **Validation**: Extension in `{.pdf, .docx, .txt}`, matching magic bytes, streaming size `1 B .. MAX_UPLOAD_BYTES` (default `20 MB`).
- **Status Codes**: `202 Accepted`, `400`, `401`, `413`, `415`, `422`.

```bash
curl -X POST http://127.0.0.1:8000/api/v1/documents/upload \
  -H "Authorization: Bearer dev-local-rag-key" \
  -F "file=@sample_policy.pdf"
```

```json
{
  "document_id": "a55a0a8a-4efc-4aad-88e4-50d4562e2847",
  "job_id": "6343d3bf-12d2-4435-a699-e13de15aecf2",
  "filename": "sample_policy.pdf",
  "file_type": "pdf",
  "file_size_bytes": 48291,
  "status": "PENDING",
  "created_at": "2026-12-10T09:00:00Z"
}
```

### 2. List Documents — `GET /api/v1/documents`
- **Query Params**: `limit` (`1..100`, default `20`), `offset` (`>=0`), `status` (`PENDING` | `PROCESSING` | `COMPLETED` | `FAILED`).
- **Status Codes**: `200 OK`, `401`, `422`.

### 3. Get Document Detail & Job Status — `GET /api/v1/documents/{document_id}`
- **Status Codes**: `200 OK`, `401`, `404 Not Found` (returned both for unknown IDs and documents owned by another user).

### 4. Delete Document — `DELETE /api/v1/documents/{document_id}`
- Deletes Qdrant vectors (`FilterSelector` with `wait=True`), stored raw file, and SQL `Document` row (preserving historical citation filename/excerpt via `ON DELETE SET NULL`).
- **Status Codes**: `200 OK`, `401`, `404`, `409 Conflict` (if ingestion is actively `PENDING`/`PROCESSING`), `502`.

```json
{
  "document_id": "a55a0a8a-4efc-4aad-88e4-50d4562e2847",
  "deleted": true,
  "vectors_deleted": true,
  "file_deleted": true
}
```

---

## Question Answering & Chat Endpoints

### 5. Create Chat Session — `POST /api/v1/chat/sessions`
- **Body**: `{"title": "Security Audit"}` (`title` optional, max 120 chars).
- **Status Codes**: `201 Created`, `401`, `422`.

### 6. Get Chat Session History — `GET /api/v1/chat/sessions/{session_id}`
- Returns full message thread including `citations`, `web_sources`, `node_trace`, `prediction_context`, and `verification_report`.
- **Status Codes**: `200 OK`, `401`, `404`.

### 7. Ask Question (LangGraph RAG + Web + Audit) — `POST /api/v1/chat/ask`
- **Request Body**:
  - `question` (`1..2000` chars, non-whitespace)
  - `session_id` (optional UUID; auto-creates session if omitted)
  - `document_ids` (optional list of up to 20 UUIDs)
  - `top_k` (`1..15`, default `6`)
  - `chat_mode` (`"hybrid"` default | `"strict_docs"` | `"web_only"` | `"general_chat"`)
  - `enable_web_search` (`bool`, default `true`)
- **Status Codes**: `200 OK`, `400` (`DOCUMENTS_NOT_READY`), `401`, `404`, `422`, `502`, `504`.

```bash
curl -X POST http://127.0.0.1:8000/api/v1/chat/ask \
  -H "Authorization: Bearer dev-local-rag-key" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What are the audit log retention and backup rules?",
    "chat_mode": "hybrid",
    "enable_web_search": true,
    "top_k": 6
  }'
```

```json
{
  "session_id": "5fc8c347-8894-4947-98ee-f6810598ea70",
  "message_id": "11111111-2222-3333-4444-555555555555",
  "answer": "Audit logs are encrypted with AES-256-GCM and retained for 365 days [C1].",
  "is_grounded": true,
  "response_mode": "grounded",
  "citations": [
    {
      "document_id": "a55a0a8a-4efc-4aad-88e4-50d4562e2847",
      "filename": "sample_policy.txt",
      "page_number": null,
      "section_title": null,
      "chunk_index": 0,
      "score": 0.762,
      "excerpt": "Acme Cloud Platform Security Policy..."
    }
  ],
  "web_sources": [],
  "node_trace": [
    "route_query",
    "retrieve_docs",
    "synthesize_answer",
    "verify_claims"
  ],
  "prediction_context": {
    "chat_mode": "hybrid",
    "embedding_model": "BAAI/bge-small-en-v1.5",
    "llm_model": "openai/gpt-oss-20b",
    "top_k": 6,
    "min_similarity_score": 0.38,
    "history_messages_used": 0,
    "retrieved_chunks": [],
    "web_candidates": [],
    "prompt_tokens": 1005,
    "completion_tokens": 248
  },
  "verification_report": {
    "grounding_score": 0.825,
    "verified_count": 2,
    "total_claims": 2,
    "claims": [],
    "conflicts": []
  },
  "model_used": "openai/gpt-oss-20b",
  "prompt_tokens": 1005,
  "completion_tokens": 248,
  "latency_ms": 1078,
  "request_id": "3407c5fd4d564d8c"
}
```

---

## System Health Endpoints

### 8. Liveness — `GET /api/v1/health`
Returns `200 OK`: `{"status": "ok", "version": "1.0.0", "environment": "development"}`.

### 9. Readiness — `GET /api/v1/ready`
Verifies relational DB (`SELECT 1`) and Qdrant collection existence. Returns `200 OK` (`ready`) or `503 Service Unavailable` (`not_ready`).
