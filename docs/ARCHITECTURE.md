# System Architecture & Engineering Design

This document details the architecture, LangGraph state workflow, ingestion pipeline, dual-store database design, and core engineering trade-offs of the **Grounded RAG & LangGraph Web Assistant**.

---

## 1. High-Level Architecture

```mermaid
flowchart LR
    User["User (Browser / API Client)"] --> UI["Streamlit Frontend (:8501)"]
    User -->|"REST Calls"| API["FastAPI REST API (:8000)"]
    UI -->|"HTTPX (trust_env=False) + Bearer Key"| API

    subgraph Core["Application Core"]
        API --> Auth["Auth & Request-ID Middleware"]
        Auth --> Ingest["Document Ingestion Service"]
        Auth --> Graph["LangGraph StateGraph (6 Nodes)"]
        Ingest --> Extract["Extractors (PyMuPDF / python-docx / TXT)"]
        Ingest --> Chunk["Structure-Aware Recursive Chunker"]
    end

    Ingest -->|"UUID-keyed Raw Files"| Store["Local File Storage (./data/uploads)"]
    Ingest -->|"384d Passage Embeddings"| Embed["Sentence Transformers (BAAI/bge-small-en-v1.5)"]
    Ingest -->|"Deterministic UUIDv5 Upsert"| Qdrant["Qdrant Vector DB"]
    Ingest -->|"Document & Job Metadata"| DB["SQLite (Dev) / PostgreSQL 17 (Prod)"]

    Graph -->|"Query + Claim Audit Embeddings"| Embed
    Graph -->|"user_id Filtered Search"| Qdrant
    Graph -->|"Free Live Web Search"| DDGS["DDGS Web Provider"]
    Graph -->|"Structured JSON Generation"| Groq["Groq API (openai/gpt-oss-20b)"]
    Graph -->|"Sessions, Citations, Context, Audits"| DB
```

---

## 2. LangGraph Agentic Workflow (`app/rag/graph.py`)

A compiled `langgraph.graph.StateGraph` (`RAGGraphState`) orchestrates multi-branch routing, retrieval, web fallback, synthesis, and post-generation claim verification:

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

### Assistant Modes (`ChatMode`)
- **`hybrid` (Default)**: Checks user documents first; invokes live DDGS web search when explicit web cues are present or when zero document chunks match (except pure greetings); answers conversational turns using `<conversation_history>`; abstains on unanswerable private facts.
- **`strict_docs`**: Closed-book RAG over user documents only; skips LLM entirely (`abstain_no_docs`) if zero chunks pass `MIN_SIMILARITY_SCORE`.
- **`web_only`**: Live DDGS web search + grounded URL citations.
- **`general_chat`**: Conversational AI with session history only (skips Qdrant and web).

---

## 3. Document Ingestion & Question-Answering Sequence

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant API as FastAPI Route
    participant DB as SQLite / Postgres
    participant Store as File Storage
    participant Bg as Background Task
    participant Qdrant as Qdrant DB
    participant Graph as LangGraph + Groq

    User->>API: POST /api/v1/documents/upload (file)
    API->>Store: Stream & validate magic bytes (<= 20 MB)
    API->>DB: Insert Document (PENDING) + Job (QUEUED)
    API-->>User: 202 Accepted (document_id, job_id)

    Bg->>DB: Mark PROCESSING
    Bg->>Store: Read raw bytes -> PyMuPDF / DOCX / TXT extract
    alt Scanned / Empty / Corrupt
        Bg->>DB: Mark FAILED (e.g. SCANNED_PDF_UNSUPPORTED)
    else Valid Chunks
        Bg->>Qdrant: Batch embed (BGE-small 384d) + Upsert UUIDv5 points
        Bg->>DB: Mark COMPLETED (page_count, chunk_count)
    end

    User->>API: POST /api/v1/chat/ask
    API->>Graph: Execute StateGraph (route -> docs / web -> synthesize -> verify)
    Graph-->>API: Answer, citations, web_sources, verification_report, prediction_context
    API->>DB: Persist ChatMessage + ChatCitations + Audit JSON
    API-->>User: 200 OK
```

---

## 4. Relational Database Schema & Dual-Store Split

- **SQL (`PostgreSQL 17` / `SQLite + aiosqlite`)** holds transactional state, ownership, jobs, sessions, messages, citations, and audit JSONs.
- **Qdrant (`document_chunks`)** stores `384`-dimensional `COSINE` vectors (`BAAI/bge-small-en-v1.5`) and minimal filtering/citation payloads (`user_id`, `document_id`, `filename`, `chunk_index`, `page_number`, `section_title`, `content`, `content_hash`).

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
        string embedding_model
        int embedding_dimension
    }
    DOCUMENT_PROCESSING_JOBS {
        uuid id PK
        uuid document_id FK
        string status
        string stage
        int attempt_count
        string error_code
    }
    CHAT_SESSIONS {
        uuid id PK
        uuid user_id FK
        string title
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
        string model_used
        int prompt_tokens
        int completion_tokens
        int latency_ms
    }
    CHAT_CITATIONS {
        uuid id PK
        uuid message_id FK
        uuid document_id FK
        string document_filename
        int chunk_index
        int page_number
        string section_title
        float similarity_score
        text excerpt
    }
```

### Key Migrations (`alembic/versions/`)
1. `0001_initial_schema.py`: Core 6 tables, composite indexes, and `ON DELETE SET NULL` on `chat_citations.document_id`.
2. `0002_add_message_response_mode.py`: Adds `response_mode` to `chat_messages`.
3. `0003_add_web_sources_and_trace.py`: Adds `web_sources` and `node_trace` JSON columns.
4. `0004_add_prediction_context.py`: Adds `prediction_context` JSON column.
5. `0005_add_verification_report.py`: Adds `verification_report` JSON column.

---

## 5. Key Engineering Design Decisions

| Area | Decision | Rationale |
| :--- | :--- | :--- |
| **Zero-Cost AI** | `Groq (openai/gpt-oss-20b)` + local `BAAI/bge-small-en-v1.5` + `DDGS` | Runs end-to-end at \$0 API cost; modular `Protocol` adapters (`app/providers/base.py`) allow switching to Gemini or OpenAI via `.env`. |
| **Scanned PDFs** | Explicit detection (`SCANNED_PDF_UNSUPPORTED`) | No OCR engine is bundled in v1.0; silently indexing blank pages is prevented. |
| **Chunking** | Structure-aware recursive splitter (`1200` chars / `200` overlap) | Splits inside each `(page_number, section_title)` segment so citations always resolve to real pages and headings. |
| **Epistemic Audit** | Local cosine claim verification (`app/rag/verifier.py`) | Evaluates every generated sentence against retrieved chunks/web snippets at \$0 extra cost and flags numeric/polarity contradictions. |
