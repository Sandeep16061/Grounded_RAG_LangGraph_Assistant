# Grounded RAG & LangGraph Web Assistant

A production-oriented, **zero-cost AI** Document Intelligence, Live Web Search, and Conversational AI platform built with **LangGraph**, **FastAPI**, **Pydantic v2**, **SQLAlchemy 2.x + Alembic**, **Qdrant**, **Groq API (free tier)**, **local Sentence Transformers (`BAAI/bge-small-en-v1.5`)**, **free DDGS web search**, **PyMuPDF**, **python-docx**, and **Streamlit**.

---

## Key Highlights

- **Zero-Cost Default Stack (\$0 API Cost)**:
  - **Embeddings**: Local `BAAI/bge-small-en-v1.5` (384 dimensions) on CPU with asymmetric retrieval prefixes.
  - **LLM Inference**: Groq free tier (`openai/gpt-oss-20b`) with strict `json_schema` constrained decoding and automatic `json_object` fallback.
  - **Live Web Search**: Free `DDGS` (`ddgs`) search with conversational query normalization and `http`/`https` URL safety filtering.
  - **Modular Providers**: `LLMProvider` and `EmbeddingProvider` protocols also ship with optional **Google Gemini** and **OpenAI** adapters.
- **6-Node LangGraph `StateGraph` ([graph.py](app/rag/graph.py))**:
  - Dynamically routes across 4 modes (`hybrid`, `strict_docs`, `web_only`, `general_chat`), runs corrective web fallback when document retrieval misses, and logs an inspectable `node_trace` per turn.
- **Novel Epistemic Claim Auditor & Conflict Detector ([verifier.py](app/rag/verifier.py))**:
  - Splits synthesized answers into atomic claims, scores per-claim alignment against retrieved chunks/web snippets using local `BAAI/bge-small-en-v1.5` embeddings (`VERIFIED`, `SYNTHESIS`, `UNVERIFIED RISK`), and raises **Cross-Source Conflict Alerts** when documents and live web sources disagree on numbers or polarity.
- **Glass-Box UI & Jury Stress-Test Lab ([streamlit_app.py](frontend/streamlit_app.py))**:
  - Immediately displays **Retrieved From** provenance strips, expanded source passage cards, a live **LangGraph Execution Map**, **What Was Used to Predict** (all retrieved chunks, web candidates, history turns, models, and token usage), and 1-click **Jury Stress-Test Lab** demos.
- **Honest Document Parsing & Security**:
  - Supports `.pdf` (`PyMuPDF` pages + tables + header/footer removal), `.docx` (`python-docx` order + headings), and `.txt`. Explicitly detects and rejects scanned image-only PDFs (`SCANNED_PDF_UNSUPPORTED`).
  - Strict `user_id` isolation in SQL and Qdrant, magic-byte + 20 MB streaming validation, UUID-keyed paths, XML prompt-injection boundaries, and rotating JSON logs (`logs/app.log`) with automatic secret redaction.

---

## Architecture

```mermaid
flowchart LR
    User["User"] --> UI["Streamlit Frontend (8501)"]
    User --> API["FastAPI REST API (8000)"]
    UI --> API
    API --> Ingestion["Ingestion Service (PyMuPDF / DOCX / TXT + Chunker)"]
    API --> Graph["LangGraph (route -> docs / web -> synthesize -> verify_claims)"]
    Ingestion --> Embed["BAAI/bge-small-en-v1.5 (384d)"]
    Ingestion --> Qdrant["Qdrant Vector DB"]
    Ingestion --> DB["PostgreSQL 17 / SQLite"]
    Graph --> Embed
    Graph --> Qdrant
    Graph --> Web["DDGS Web Search (Free)"]
    Graph --> Groq["Groq API (openai/gpt-oss-20b)"]
    Graph --> DB
```

---

## Project Documentation & Presentation

- **PowerPoint Deck**: [Grounded_RAG_LangGraph_Assistant.pptx](docs/Grounded_RAG_LangGraph_Assistant.pptx) (12 slides, generated via [generate_ppt.py](scripts/generate_ppt.py))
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

4. **Start FastAPI backend** (Terminal 1):
   ```bash
   .venv/bin/uvicorn app.main:app --reload --port 8000
   ```
   Swagger UI: `http://127.0.0.1:8000/docs`

5. **Start Streamlit frontend** (Terminal 2):
   ```bash
   .venv/bin/streamlit run frontend/streamlit_app.py --server.port 8501
   ```
   Web UI: `http://127.0.0.1:8501`

---

## Quickstart (Docker Compose: PostgreSQL 17 + Qdrant)

```bash
cp .env.example .env
# Add your GROQ_API_KEY to .env
docker compose up --build
```

---

## Regenerating the PowerPoint Deck

```bash
uv sync --extra dev --extra docs
.venv/bin/python scripts/generate_ppt.py
```

---

## Testing, Linting, & Golden Evaluation

- **Offline Unit & API Suite** (`34 passed`, `87%` coverage; external AI/web calls mocked):
  ```bash
  .venv/bin/pytest tests/unit tests/api --cov=app --cov-report=term-missing
  ```
- **Linter & Type Check** (`0` issues across 50 files):
  ```bash
  .venv/bin/ruff check app tests eval frontend scripts
  .venv/bin/mypy app
  ```
- **Live Integration Test** (`1 passed in 5.11s`):
  ```bash
  RUN_INTEGRATION_TESTS=1 .venv/bin/pytest tests/integration -v
  ```
- **Golden RAG Evaluation** (`5/5 passed`, `MRR@K: 0.875`, `Abstention Acc: 1/1`, `Avg Latency: 784 ms`):
  ```bash
  .venv/bin/python -m eval.run_eval
  ```

---

## Known Limitations

- Scanned image-only PDFs are intentionally rejected (`SCANNED_PDF_UNSUPPORTED`) because OCR is not bundled in v1.0.
- Background ingestion uses FastAPI `BackgroundTasks`; swap to Redis + ARQ workers for multi-replica horizontal scaling.
- Authentication uses API-key lookup + explicit `development`-only fallback; upgrade to OAuth2/JWT + per-user rate limiting before public internet hosting.
