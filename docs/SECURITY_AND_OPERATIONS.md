# Security, Logging & Operations Guide

## 1. Security Controls

| Threat Vector | Implemented Defense | File Reference |
| :--- | :--- | :--- |
| **Authentication & RBAC** | PBKDF2-HMAC-SHA256 (`200,000` iterations) password hashes, HMAC-SHA256 signed bearer tokens, signup locked to `role='user'`, `require_admin` (`403` for users on `/admin/*`), and `require_standard_user` (`403` for admins on `/documents/*` & `/chat/*`, hiding execution traces from users) | [auth.py](../app/auth.py), [deps.py](../app/deps.py) |
| **Spoofed / Oversized Uploads** | Extension allowlist `{.pdf, .docx, .txt}`, magic-byte checks (`%PDF-`, `PK\x03\x04`, UTF-8), and 64 KB streaming cap (`MAX_UPLOAD_BYTES`) | [storage.py](../app/storage.py) |
| **Path Traversal** | User filenames never touch filesystem paths; uploads store under `{upload_dir}/{user_id}/{document_id}.{ext}` with `is_relative_to`; admin log IDs match strict `[A-Za-z0-9_.\-]+:\d+` against active log files | [storage.py](../app/storage.py), [admin.py](../app/services/admin.py) |
| **Cross-Tenant Data Leaks** | Mandatory `user_id` filtering on every SQL query and Qdrant `Filter` (`must` condition); cross-user doc access returns `404` | [documents.py](../app/services/documents.py), [vectorstore.py](../app/vectorstore.py) |
| **Prompt Injection (Docs & Web)** | Retrieved document chunks and web snippets wrapped inside `<retrieved_context>` / `<web_search_results>` with XML breakout-tag sanitization | [prompts.py](../app/rag/prompts.py) |
| **Hallucinated Citations / XSS URLs** | Server-side mapping drops unknown `chunk_id`/`web_id` refs; `_is_safe_http_url` permits only `http`/`https` schemes | [graph.py](../app/rag/graph.py), [web.py](../app/providers/web.py) |
| **Unsafe Production Defaults** | `Settings` validator forbids `ALLOW_DEV_USER_FALLBACK=true` and default `dev-only-` `AUTH_SECRET_KEY` in `staging`/`production` | [config.py](../app/config.py) |
| **Secret Leakage** | Secrets loaded via `.env` (`SecretStr`, gitignored); `ContextRedactionFilter` and `AdminService` scrub `gsk_...`, `sk-...`, `AIza...`, `Bearer ...`, and DB passwords | [logging.py](../app/logging.py), [admin.py](../app/services/admin.py) |

---

## 2. Rotating JSON File Logging (`logs/app.log`) & Admin Inspection

- **Console (`stdout`)**: Human-readable `DevLogFormatter` in `development`, structured `JsonLogFormatter` in `staging`/`production`.
- **Rotating File Handler (`logs/app.log`)**: Automatically enabled outside `test` (`LOG_TO_FILE=true`), rotating at `10 MB` with `5` backups (`app.log.1`–`app.log.5`), emitting JSON lines (`ts`, `level`, `logger`, `request_id`, `user_id`, `message`).
- **Admin Log Viewer**: Logged-in `admin` users can browse all logs, filter by individual user (`user_id`), level, `request_id`, or text search, and inspect any individual log record alongside its correlated request trace in the Streamlit Admin Console or `/api/v1/admin/logs`.

---

## 3. Containerized Deployment (`Docker Compose`)

[docker-compose.yml](../docker-compose.yml) runs 4 services as non-root `appuser`:
1. **`postgres`** (`postgres:17-alpine`) with `pg_isready` healthcheck
2. **`qdrant`** (`qdrant/qdrant:latest`) with `/readyz` healthcheck
3. **`api`** ([Dockerfile.api](../docker/Dockerfile.api)) running `alembic upgrade head && uvicorn app.main:app`
4. **`frontend`** ([Dockerfile.frontend](../docker/Dockerfile.frontend)) running Streamlit on port `8501`

### Pre-Public-Production Checklist
- Set `APP_ENV=production`, `ALLOW_DEV_USER_FALLBACK=false`, and a strong random `AUTH_SECRET_KEY`.
- Configure production admin credentials via secure secrets injection and add Redis-backed per-user rate limiting.
- Swap `LocalFileStorage` + `BackgroundTasks` for S3/GCS + Redis/ARQ workers for horizontal multi-replica scaling.
