# Grounded RAG & LangGraph Web Assistant

A production-oriented, **zero-cost AI** Document Intelligence, Live Web Search, and Role-Based Multi-User platform built with **LangGraph**, **FastAPI**, **Pydantic v2**, **SQLAlchemy 2.x + Alembic**, **Qdrant**, **Groq API (free tier)**, **local Sentence Transformers (`BAAI/bge-small-en-v1.5`)**, **free DDGS web search**, **PyMuPDF**, **python-docx**, and **Streamlit**.

---

## Key Highlights

- **Strict Role-Based Access & Admin Log Explorer**:
  - **Login & Sign-Up UI** backed by PBKDF2-HMAC-SHA256 passwords and signed HMAC-SHA256 bearer tokens (`user` and `admin` roles).
  - **Admin Logging Only (`/admin/logs`, `/admin/logs/{log_id}`)**: Admins see only the **Logging Dashboard** (all redacted logs, individual user filter, `request_id` search, single-log JSON inspection + correlated request trace) and are blocked (`403`) from user chat/document routes.
  - **User Chat & Docs Only**: Standard users access Document Upload & Q&A while `/admin/*` returns `403` and internal execution traces/logs (`node_trace`, `prediction_context`) are stripped from chat.
- **Clean, Minimized Chat UI ([streamlit_app.py](frontend/streamlit_app.py))**:
  - Keeps chat responses focused and clutter-free with expandable `Sources & Citations` **minimized by default (`expanded=False`)** and zero execution traces shown to users.
- **6-Node LangGraph `StateGraph` ([graph.py](app/rag/graph.py)) & Epistemic Claim Auditor ([verifier.py](app/rag/verifier.py))**:
  - Routes dynamically across `hybrid`, `strict_docs`, `web_only`, and `general_chat`, runs corrective DDGS web fallback, scores every sentence against retrieved evidence (`VERIFIED`, `SYNTHESIS`, `UNVERIFIED RISK`), and flags cross-source numeric/polarity contradictions.
- **Zero-Cost Stack (\$0 API Cost) & Concise Project Layout**:
  - Clean, shallow package layout under `app/` (`config.py`, `auth.py`, `logging.py`, `storage.py`, `vectorstore.py`, `ingestion.py`, `deps.py`, plus `db/`, `providers/`, `rag/`, `schemas/`, `services/`, `routes/`).

---

## Clean Repository Structure

```text
app/
├── main.py, config.py, auth.py, logging.py, exceptions.py, deps.py
├── ingestion.py, storage.py, vectorstore.py
├── db/         # Async SQLAlchemy engine + User, Document, Job, Session, Message, Citation models
├── providers/  # Groq LLM, BAAI/bge-small-en-v1.5 embeddings, DDGS web search
├── rag/        # Prompts, Epistemic Verifier, 6-node LangGraph workflow, Pipeline
├── schemas/    # Pydantic v2 contracts (auth, admin, documents, chat, system)
├── services/   # Document ingestion/CRUD, Chat RAG service, Admin users & logs inspector
└── routes/     # /auth, /admin, /documents, /chat, /health, /ready
```

---

## Documentation & Presentation

- **PowerPoint Presentations**:
  - [SentinelRAG_Platform_Deck.pptx](docs/SentinelRAG_Platform_Deck.pptx) (*SentinelRAG — Evidence-Grounded AI & Audit Platform*, 12 slides)
  - [Grounded_RAG_LangGraph_Assistant.pptx](docs/Grounded_RAG_LangGraph_Assistant.pptx) (original portfolio deck, 12 slides)
  - Regenerate via [generate_ppt.py](scripts/generate_ppt.py)
- **Architecture & ER Design**: [ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **REST API Reference**: [API_REFERENCE.md](docs/API_REFERENCE.md)
- **Testing, Claim Auditing & Eval**: [EVALUATION_AND_TESTING.md](docs/EVALUATION_AND_TESTING.md)
- **Security, Logging & Operations**: [SECURITY_AND_OPERATIONS.md](docs/SECURITY_AND_OPERATIONS.md)

---

## Quickstart (Local Zero-Cost Mode)

1. **Create Python 3.12 environment & install dependencies (`uv`)**:
   ```bash
   uv venv --python 3.12
   uv sync --extra dev
   ```

2. **Configure environment variables**:
   ```bash
   cp .env.example .env
   # Add your free GROQ_API_KEY from https://console.groq.com
   ```

3. **Run database migrations (`alembic`)**:
   ```bash
   .venv/bin/alembic upgrade head
   ```

4. **Start FastAPI backend & Streamlit frontend**:
   ```bash
   .venv/bin/uvicorn app.main:app --reload --port 8000
   .venv/bin/streamlit run frontend/streamlit_app.py --server.port 8501
   ```
   - Web UI: `http://127.0.0.1:8501` (Demo Dev Accounts — Admin: `admin@local.dev` / `Admin@12345`, User: `dev@local.dev` / `User@12345`)
   - Swagger Docs: `http://127.0.0.1:8000/docs`

---

## Testing, Linting & Evaluation

- **Offline Unit & API Suite** (`37 passed`, `90%` coverage across `app/`):
  ```bash
  .venv/bin/pytest tests/unit tests/api --cov=app --cov-report=term-missing
  ```
- **Linter & Type Check** (`0` issues across 38 source files):
  ```bash
  .venv/bin/ruff check app tests eval frontend scripts
  .venv/bin/mypy app
  ```
- **Live Integration Test** (`1 passed in 5.81s`):
  ```bash
  RUN_INTEGRATION_TESTS=1 .venv/bin/pytest tests/integration -v
  ```
- **Golden RAG Evaluation** (`5/5 passed`, `MRR@K: 0.875`, `Abstention Acc: 1/1`, `Avg Latency: 949 ms`):
  ```bash
  .venv/bin/python -m eval.run_eval
  ```
