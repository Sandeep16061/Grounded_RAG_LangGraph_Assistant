# System Architecture & Engineering Design

This document describes the redesigned modular structure, role-based access control, 6-node LangGraph workflow, ingestion pipeline, and database schema of the **Grounded RAG & LangGraph Assistant**.

---

## 1. Clean Module Structure (`app/`)

```text
app/
├── main.py            # FastAPI entrypoint, lifespan, CORS, global error handlers
├── config.py          # Pydantic Settings & cross-field security rules
├── logging.py         # Rotating JSON logger, ContextRedactionFilter, RequestContextMiddleware
├── exceptions.py      # Typed domain errors mapped to HTTP status codes
├── auth.py            # PBKDF2-HMAC-SHA256 passwords, signed HMAC tokens & AuthService
├── storage.py         # Extension/magic-byte validation & UUID local storage
├── vectorstore.py     # Qdrant indexing & user_id-isolated similarity search
├── ingestion.py       # Text cleaner, PDF/DOCX/TXT extraction & recursive chunker
├── deps.py            # AppContainer DI, get_current_user & require_admin RBAC guards
├── db/
│   ├── base.py        # Async SQLAlchemy engine, sessionmaker & UTCDateTime
│   └── models.py      # User (role, password_hash), Document, Job, Session, Message, Citation
├── providers/
│   ├── base.py        # Provider Protocols & zero-cost factory helpers
│   ├── groq.py        # Groq LLM adapter (strict json_schema + json_object fallback)
│   ├── embedder.py    # Local BAAI/bge-small-en-v1.5 embeddings (384d CPU)
│   └── web.py         # Free DDGS web search adapter & URL safety filter
├── rag/
│   ├── prompts.py     # Grounded prompts & XML anti-injection delimiters
│   ├── verifier.py    # Epistemic Claim Auditor & Cross-Source Conflict Detector
│   ├── graph.py       # 6-node LangGraph StateGraph (route -> docs/web -> synthesize -> verify)
│   └── pipeline.py    # Typed RAGPipeline entrypoint
├── schemas/
│   ├── common.py      # Health, Readiness & ErrorResponse
│   ├── auth.py        # Register, Login, Token, UserProfile & Admin Users/Logs schemas
│   ├── documents.py   # Document upload, listing, status & delete schemas
│   └── chat.py        # Session, Ask, Citations, VerificationReport & PredictionContext
├── services/
│   ├── documents.py   # Upload staging, background indexing & document CRUD
│   ├── chat.py        # Session lifecycle, history & grounded Q&A orchestration
│   └── admin.py       # Admin user directory, log filtering & single-log correlation
└── routes/
    ├── system.py      # GET /health, /ready
    ├── auth.py        # POST /auth/register, /auth/login, GET /auth/me
    ├── admin.py       # GET /admin/users, /admin/logs, /admin/logs/{log_id}
    ├── documents.py   # /documents/*
    └── chat.py        # /chat/*
```

---

## 2. High-Level Architecture

```mermaid
flowchart LR
    User["User / Admin (Browser)"] --> UI["Streamlit Frontend (:8501)\nLogin Gate · Minimized Chat · Admin Logs"]
    User -->|"REST / Swagger"| API["FastAPI REST API (:8000)"]
    UI -->|"HTTPX + Bearer Token"| API

    subgraph Core["Application Core"]
        API --> Auth["RBAC & Request-ID Middleware\n(User & Admin Guards)"]
        Auth --> DocsSvc["Document & Ingestion Service\n(PyMuPDF / DOCX / TXT)"]
        Auth --> ChatSvc["LangGraph StateGraph (6 Nodes)\n& Epistemic Verifier"]
        Auth --> AdminSvc["Admin Service\n(Users & Redacted JSON Logs)"]
    end

    DocsSvc -->|"UUID-keyed Files"| Store["Local Storage (./data/uploads)"]
    DocsSvc -->|"384d Embeddings"| Embed["BAAI/bge-small-en-v1.5"]
    DocsSvc -->|"UUIDv5 Upsert"| Qdrant["Qdrant Vector DB"]
    DocsSvc -->|"Documents & Jobs"| DB["SQLite (Dev) / PostgreSQL 17 (Prod)"]

    ChatSvc -->|"Query + Claim Audit Embeddings"| Embed
    ChatSvc -->|"user_id Filtered Search"| Qdrant
    ChatSvc -->|"Free Live Search"| DDGS["DDGS Web Provider"]
    ChatSvc -->|"Structured JSON"| Groq["Groq API (openai/gpt-oss-20b)"]
    ChatSvc -->|"Sessions, Citations, Audits"| DB
    AdminSvc -->|"Read Redacted Logs"| Logs["Rotating JSON Logs (logs/app.log)"]
    AdminSvc -->|"User & Counts"| DB
```

---

## 3. LangGraph Agentic Workflow (`app/rag/graph.py`)

```mermaid
flowchart TD
    Start(["START"]) --> Route["route_query"]
    Route -->|"GENERAL_CHAT or HYBRID (no docs + greeting)"| Synth["synthesize_answer"]
    Route -->|"WEB_ONLY"| Web["web_search"]
    Route -->|"STRICT_DOCS or HYBRID (has docs)"| Docs["retrieve_docs"]

    Docs -->|"STRICT_DOCS & 0 hits"| Abstain["abstain_no_docs"]
    Docs -->|"HYBRID & web enabled & (web cue or 0 hits)"| Web
    Docs -->|"Docs found & no web needed"| Synth

    Web --> Synth
    Synth --> Verify["verify_claims (Epistemic Audit & Conflict Guard)"]
    Verify --> EndNode(["END"])
    Abstain --> EndNode
```

---

## 4. Relational Database Schema & Migrations

- **SQL (`PostgreSQL 17` / `SQLite + aiosqlite`)** holds users (with roles and PBKDF2 hashes), documents, jobs, sessions, messages, citations, prediction contexts, and verification reports.
- **Qdrant (`document_chunks`)** stores `384`-dimensional `COSINE` vectors and minimal chunk payloads filtered by `user_id` and `document_id`.

```mermaid
erDiagram
    USERS ||--o{ DOCUMENTS : owns
    USERS ||--o{ CHAT_SESSIONS : owns
    DOCUMENTS ||--o{ DOCUMENT_PROCESSING_JOBS : tracks
    CHAT_SESSIONS ||--o{ CHAT_MESSAGES : contains
    CHAT_MESSAGES ||--o{ CHAT_CITATIONS : cites
    DOCUMENTS ||--o{ CHAT_CITATIONS : referenced_by

    USERS {
        uuid id PK
        string email UK
        string full_name
        string role
        string password_hash
        string api_key_hash UK
        boolean is_active
        datetime created_at
    }
    DOCUMENTS {
        uuid id PK
        uuid user_id FK
        string original_filename
        string storage_key
        string file_type
        bigint file_size_bytes
        string sha256_hash
        string status
        int page_count
        int chunk_count
    }
    CHAT_MESSAGES {
        uuid id PK
        uuid session_id FK
        string role
        text content
        boolean is_grounded
        string response_mode
        json web_sources
        json node_trace
        json prediction_context
        json verification_report
    }
```

### Alembic Migrations (`alembic/versions/`)
1. `0001_initial_schema.py`: Core 6 tables, indexes, and `ON DELETE SET NULL` on citations.
2. `0002_add_message_response_mode.py`: Adds `response_mode` on `chat_messages`.
3. `0003_add_web_sources_and_trace.py`: Adds `web_sources` and `node_trace` JSON columns.
4. `0004_add_prediction_context.py`: Adds `prediction_context` JSON column.
5. `0005_add_verification_report.py`: Adds `verification_report` JSON column.
6. `0006_add_user_roles_and_auth.py`: Adds `full_name`, `role` (`user`/`admin`), `password_hash`, and nullable `api_key_hash` on `users`.
