# Security, Logging & Operations Guide

## 1. Security Controls

| Threat Vector | Implemented Defense | File Reference |
| :--- | :--- | :--- |
| **Spoofed / Oversized Uploads** | Allowlist `{.pdf, .docx, .txt}`, magic-byte checks (`%PDF-`, `PK\x03\x04`, non-binary UTF-8), and 64 KB streaming byte cap (`MAX_UPLOAD_BYTES`) | [local.py](../app/storage/local.py) |
| **Path Traversal** | User filenames never touch filesystem paths; raw files save strictly under `{upload_dir}/{user_id}/{document_id}.{ext}` with `is_relative_to` verification | [local.py](../app/storage/local.py) |
| **Cross-Tenant Data Leaks** | Mandatory `user_id` filtering on every SQLAlchemy repository query and every Qdrant `Filter` (`must` condition); unauthorized doc access returns `404` | [document_repo.py](../app/repositories/document_repo.py), [qdrant_store.py](../app/vectorstore/qdrant_store.py) |
| **Prompt Injection (Docs & Web)** | Retrieved document chunks and web snippets wrapped inside `<retrieved_context>` / `<web_search_results>` with XML breakout-tag sanitization | [prompts.py](../app/rag/prompts.py) |
| **Hallucinated Citations / XSS URLs** | Server-side mapping drops unknown `chunk_id`/`web_id` refs; `_is_safe_http_url` permits only `http`/`https` schemes | [graph.py](../app/rag/graph.py), [web_search.py](../app/providers/web_search.py) |
| **Unsafe Production Dev Bypass** | `Settings` validator forbids `ALLOW_DEV_USER_FALLBACK=true` whenever `APP_ENV != "development"` | [config.py](../app/core/config.py) |
| **Secret Leakage** | Secrets loaded via `.env` (`SecretStr`, gitignored); `ContextRedactionFilter` scrubs `gsk_...`, `sk-...`, `AIza...`, `Bearer ...`, and DB passwords from all logs | [logging.py](../app/core/logging.py) |

---

## 2. Rotating JSON File Logging (`logs/app.log`)

- **Console (`stdout`)**: Uses human-readable `DevLogFormatter` in `development` and structured `JsonLogFormatter` in `staging`/`production`.
- **Rotating File Handler (`logs/app.log`)**: Automatically enabled outside `test` (`LOG_TO_FILE=true`), rotating at `10 MB` with `5` backup files (`app.log.1`–`app.log.5`), storing compact JSON lines (`ts`, `level`, `logger`, `request_id`, `user_id`, `message`).
- **Correlation**: `RequestContextMiddleware` propagates `X-Request-ID` across routes, services, and error responses.

```bash
tail -f logs/app.log
```

---

## 3. Containerized Deployment (`Docker Compose`)

[docker-compose.yml](../docker-compose.yml) runs 4 services as a non-root `appuser`:
1. **`postgres`** (`postgres:17-alpine`) with `pg_isready` healthcheck and `pg_data` volume
2. **`qdrant`** (`qdrant/qdrant:latest`) with `/readyz` healthcheck and `qdrant_data` volume
3. **`api`** ([Dockerfile.api](../docker/Dockerfile.api)) running `alembic upgrade head && uvicorn app.main:app` with `upload_data`, `log_data`, and `hf_cache` volumes
4. **`frontend`** ([Dockerfile.frontend](../docker/Dockerfile.frontend)) running Streamlit on port `8501`

### Pre-Public-Production Checklist
Before exposing the service to the public internet:
- Set `APP_ENV=production` and `ALLOW_DEV_USER_FALLBACK=false`.
- Replace MVP API-key bootstrap with OAuth2/JWT + password hashing (`argon2`/`bcrypt`) and Redis-backed per-user rate limiting.
- Swap `LocalFileStorage` for an S3/GCS `StorageBackend` and `BackgroundTasks` for Redis + ARQ durable workers when scaling horizontally.
- Enable Qdrant API-key + TLS and terminate HTTPS behind a reverse proxy (Nginx/Traefik).
