# REST API Reference (`/api/v1`)

Interactive OpenAPI/Swagger documentation is available at **`http://127.0.0.1:8000/docs`**.

## Authentication & Authorization

- **Signup & Login**: `POST /api/v1/auth/register` and `POST /api/v1/auth/login` return a signed HMAC-SHA256 Bearer token (`v1.<payload>.<signature>`) and user role (`user` or `admin`).
- **Headers**: `Authorization: Bearer <TOKEN_OR_API_KEY>` (and optional `X-Request-ID`).
- **RBAC**:
  - Every `/api/v1/admin/*` route requires `role == "admin"` (`403 Forbidden` for standard users).
  - Document and chat routes (`/api/v1/documents/*`, `/api/v1/chat/*`) require `role == "user"` (`403 Forbidden` for `admin`, restricting admins strictly to logging) and strip internal `node_trace` / `prediction_context` traces from user responses.

## Standard Error Format

```json
{
  "error": {
    "code": "FORBIDDEN",
    "message": "Administrator privileges required.",
    "request_id": "90a94b56acec4fa7"
  }
}
```

---

## Authentication Endpoints (`/api/v1/auth`)

- **`POST /api/v1/auth/register`** (`201 Created`, `409 Conflict`, `422`)
  - Body: `{"email": "alex@example.com", "password": "StrongPassword!1", "full_name": "Alex Rivera"}`
  - Always registers `role: "user"` (ignores any client attempt to elevate privileges).
- **`POST /api/v1/auth/login`** (`200 OK`, `401 Unauthorized`)
  - Body: `{"email": "admin@local.dev", "password": "Admin@12345"}`
  - Returns `{"access_token": "v1....", "token_type": "bearer", "expires_in": 86400, "user": {...}}`.
- **`GET /api/v1/auth/me`** (`200 OK`, `401`)
  - Returns `user_id`, `email`, `full_name`, `role`, `is_active`, `created_at`.

---

## Admin Endpoints (`/api/v1/admin` — Admin Role Only)

- **`GET /api/v1/admin/users`** (`200 OK`, `401`, `403`)
  - Returns all registered users with `role`, `is_active`, `document_count`, and `session_count`.
- **`GET /api/v1/admin/logs`** (`200 OK`, `401`, `403`)
  - Query params: `level` (`INFO`, `WARNING`, `ERROR`, ...), `user_id` (filter an individual user's logs or `"-"`), `request_id`, `search`, `limit` (`1..500`), `offset` (`>=0`).
  - Returns redacted JSON log summaries (`log_id`, `ts`, `level`, `user_id`, `user_email`, `request_id`, `logger`, `message`) plus `level_counts`.
- **`GET /api/v1/admin/logs/{log_id}`** (`200 OK`, `401`, `403`, `404`)
  - Inspects one individual log record (e.g., `app.log:42`) with `raw_json`, `extra_fields`, resolved `user_email`, and `correlated_logs` sharing the same `request_id`.

---

## Document Management Endpoints (`/api/v1/documents`)

- **`POST /api/v1/documents/upload`** (`202 Accepted`, `400`, `401`, `413`, `415`, `422`) — Upload `.pdf`, `.docx`, or `.txt` (magic-byte verified, `<= 20 MB`).
- **`GET /api/v1/documents`** (`200 OK`, `401`) — Query params `limit`, `offset`, `status`.
- **`GET /api/v1/documents/{document_id}`** (`200 OK`, `401`, `404`) — Metadata & ingestion job status.
- **`DELETE /api/v1/documents/{document_id}`** (`200 OK`, `401`, `404`, `409`) — Removes Qdrant vectors, stored file, and SQL document row while preserving historical citation excerpts.

---

## Question Answering Endpoints (`/api/v1/chat` — Standard User Role Only)

- **`POST /api/v1/chat/sessions`** (`201 Created`, `401`, `403`, `422`) — Create conversation session.
- **`GET /api/v1/chat/sessions/{session_id}`** (`200 OK`, `401`, `403`, `404`) — Full session thread with citations and web sources (`node_trace` & internal pipeline traces stripped for standard users).
- **`POST /api/v1/chat/ask`** (`200 OK`, `400`, `401`, `403`, `404`, `422`, `502`, `504`)
  - Body: `question`, optional `session_id`, optional `document_ids`, `top_k` (`1..15`), `chat_mode` (`hybrid` | `strict_docs` | `web_only` | `general_chat`), `enable_web_search`.
  - Returns grounded answer, document citations (`[C1]`), web sources (`[W1]`), and verification conflict status (execution traces hidden from non-admin users).

---

## System Health Endpoints

- **`GET /api/v1/health`** (`200 OK`): Process liveness (`status`, `version`, `environment`).
- **`GET /api/v1/ready`** (`200 OK` / `503`): Relational DB (`SELECT 1`) + Qdrant collection readiness.
