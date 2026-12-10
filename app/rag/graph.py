"""LangGraph StateGraph orchestrating document retrieval, web search, and AI synthesis."""

import logging
import operator
import re
import time
from typing import Annotated, Literal, TypedDict
from uuid import UUID

from langgraph.graph import END, START, StateGraph

from app.core.config import Settings
from app.db.models import ChatMessage
from app.providers.base import EmbeddingProvider, LLMProvider
from app.providers.web_search import WebSearchProvider, WebSearchResult
from app.rag.prompts import build_rag_user_prompt, get_system_prompt
from app.rag.verifier import verify_answer_claims
from app.repositories.chat_repo import CitationCreateInput
from app.schemas.chat import (
    ChatMode,
    ClaimVerificationSchema,
    ConflictAlertSchema,
    ResponseMode,
    VerificationReportSchema,
    WebSourceSchema,
)
from app.vectorstore.qdrant_store import QdrantVectorStore, RetrievedChunk

logger = logging.getLogger(__name__)

_ABSTENTION_NO_CONTEXT = (
    "I could not find relevant information in your uploaded documents to answer this question."
)
_ABSTENTION_INSUFFICIENT = (
    "Neither the uploaded documents nor available sources contain enough information "
    "to answer this question."
)

_GREETING_OR_CHAT_RE = re.compile(
    r"^(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|thanks|thank\s+you|"
    r"how\s+are\s+you|who\s+are\s+you|what\s+is\s+my\s+name|what'?s\s+my\s+name|"
    r"my\s+name\s+is\b.*|bye|goodbye)[!.?,\s]*$",
    re.IGNORECASE,
)

_EXPLICIT_WEB_RE = re.compile(
    r"\b(?:search\s+(?:the\s+)?web|search\s+online|look\s+up\s+online|on\s+the\s+internet|"
    r"latest|current\s+version|today'?s|recent\s+news|live\s+price|weather)\b",
    re.IGNORECASE,
)


class RAGGraphState(TypedDict, total=False):
    """Shared LangGraph execution state across routing, retrieval, web, and synthesis nodes."""

    # Inputs
    user_id: UUID
    question: str
    document_ids: list[UUID] | None
    top_k: int
    history: list[ChatMessage]
    chat_mode: ChatMode
    has_documents: bool
    enable_web_search: bool

    # Routing & Intermediate State
    started_at: float
    is_conversational: bool
    explicit_web_requested: bool
    doc_chunks: list[RetrievedChunk]
    web_results: list[WebSearchResult]
    node_trace: Annotated[list[str], operator.add]

    # Outputs
    answer: str
    is_grounded: bool
    response_mode: ResponseMode
    citations: list[CitationCreateInput]
    web_sources: list[WebSourceSchema]
    verification_report: VerificationReportSchema | None
    model_used: str
    prompt_tokens: int | None
    completion_tokens: int | None
    latency_ms: int


def is_conversational_message(question: str) -> bool:
    """Detect simple greetings or conversational memory turns that do not need web search."""
    return bool(_GREETING_OR_CHAT_RE.match(question.strip()))


def has_explicit_web_intent(question: str) -> bool:
    """Detect explicit cues asking for live or web-sourced information."""
    return bool(_EXPLICIT_WEB_RE.search(question))


def verify_doc_citations(
    cited_chunk_ids: list[str],
    chunks: list[RetrievedChunk],
) -> list[CitationCreateInput]:
    """Filter LLM-returned chunk IDs against actual retrieved chunks and deduplicate."""
    by_ref = {chunk.chunk_ref: chunk for chunk in chunks}
    verified: list[CitationCreateInput] = []
    seen_keys: set[tuple[UUID, int]] = set()

    for raw_ref in cited_chunk_ids:
        ref = raw_ref.strip()
        chunk = by_ref.get(ref)
        if chunk is None:
            logger.warning("Dropped unrecognized chunk_id='%s' returned by LLM", ref)
            continue
        dedup_key = (chunk.document_id, chunk.chunk_index)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        excerpt = (
            chunk.content[:497].rstrip() + "..."
            if len(chunk.content) > 500
            else chunk.content
        )
        verified.append(
            CitationCreateInput(
                document_id=chunk.document_id,
                document_filename=chunk.filename,
                chunk_index=chunk.chunk_index,
                page_number=chunk.page_number,
                section_title=chunk.section_title,
                similarity_score=round(chunk.score, 4),
                excerpt=excerpt,
            )
        )
    return verified


def verify_web_citations(
    cited_web_ids: list[str],
    web_results: list[WebSearchResult],
) -> list[WebSourceSchema]:
    """Filter LLM-returned web IDs against fetched web results to block fake URLs."""
    by_ref = {item.web_ref: item for item in web_results}
    verified: list[WebSourceSchema] = []
    seen_urls: set[str] = set()

    for raw_ref in cited_web_ids:
        ref = raw_ref.strip()
        item = by_ref.get(ref)
        if item is None:
            logger.warning("Dropped unrecognized web_id='%s' returned by LLM", ref)
            continue
        if item.url in seen_urls:
            continue
        seen_urls.add(item.url)
        verified.append(
            WebSourceSchema(
                title=item.title,
                url=item.url,
                snippet=item.snippet,
            )
        )
    return verified


def build_rag_graph(
    *,
    settings: Settings,
    embedding_provider: EmbeddingProvider,
    vector_store: QdrantVectorStore,
    llm_provider: LLMProvider,
    web_search_provider: WebSearchProvider,
):
    """Build and compile the LangGraph StateGraph for RAG + Web + Conversational AI."""

    async def route_query(state: RAGGraphState) -> dict:
        question = state["question"]
        return {
            "started_at": time.perf_counter(),
            "is_conversational": is_conversational_message(question),
            "explicit_web_requested": has_explicit_web_intent(question),
            "doc_chunks": [],
            "web_results": [],
            "node_trace": ["route_query"],
        }

    def route_after_start(
        state: RAGGraphState,
    ) -> Literal["retrieve_docs", "web_search", "synthesize_answer"]:
        mode = state["chat_mode"]
        if mode == ChatMode.GENERAL_CHAT:
            return "synthesize_answer"
        if mode == ChatMode.WEB_ONLY:
            if state.get("is_conversational", False) or not state.get("enable_web_search", True):
                return "synthesize_answer"
            return "web_search"
        if mode == ChatMode.STRICT_DOCS:
            return "retrieve_docs"
        # HYBRID mode
        if state.get("has_documents", True):
            return "retrieve_docs"
        if (
            state.get("enable_web_search", True)
            and settings.web_search_enabled
            and not state.get("is_conversational", False)
        ):
            return "web_search"
        return "synthesize_answer"

    async def retrieve_docs(state: RAGGraphState) -> dict:
        if not state.get("has_documents", True):
            return {"doc_chunks": [], "node_trace": ["retrieve_docs"]}

        query_vector = await embedding_provider.embed_query(state["question"])
        chunks = await vector_store.search(
            query_vector=query_vector,
            user_id=state["user_id"],
            document_ids=state.get("document_ids"),
            top_k=state.get("top_k") or settings.retrieval_top_k,
            score_threshold=settings.min_similarity_score,
        )
        return {"doc_chunks": chunks, "node_trace": ["retrieve_docs"]}

    def route_after_docs(
        state: RAGGraphState,
    ) -> Literal["abstain_no_docs", "web_search", "synthesize_answer"]:
        mode = state["chat_mode"]
        chunks = state.get("doc_chunks", [])

        if mode == ChatMode.STRICT_DOCS:
            return "synthesize_answer" if chunks else "abstain_no_docs"

        # HYBRID mode: fallback or augment with web search when enabled and appropriate
        web_allowed = state.get("enable_web_search", True) and settings.web_search_enabled
        if (
            web_allowed
            and not state.get("is_conversational", False)
            and (state.get("explicit_web_requested", False) or not chunks)
        ):
            return "web_search"
        return "synthesize_answer"

    async def web_search(state: RAGGraphState) -> dict:
        results = await web_search_provider.search(
            state["question"],
            max_results=settings.web_search_max_results,
        )
        return {"web_results": results, "node_trace": ["web_search"]}

    async def abstain_no_docs(state: RAGGraphState) -> dict:
        elapsed_ms = int((time.perf_counter() - state["started_at"]) * 1000)
        return {
            "answer": _ABSTENTION_NO_CONTEXT,
            "is_grounded": False,
            "response_mode": ResponseMode.ABSTAINED,
            "citations": [],
            "web_sources": [],
            "verification_report": None,
            "model_used": "abstention-no-context",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "latency_ms": elapsed_ms,
            "node_trace": ["abstain_no_docs"],
        }

    async def synthesize_answer(state: RAGGraphState) -> dict:
        mode = state["chat_mode"]
        chunks = state.get("doc_chunks", [])
        web_results = state.get("web_results", [])
        history = state.get("history", [])

        system_prompt = get_system_prompt(mode)
        user_prompt = build_rag_user_prompt(
            question=state["question"],
            chunks=chunks,
            web_results=web_results,
            history=history,
            has_documents=state.get("has_documents", True),
        )
        llm_result = await llm_provider.generate_grounded_answer(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        elapsed_ms = int((time.perf_counter() - state["started_at"]) * 1000)

        verified_doc_cites: list[CitationCreateInput] = []
        verified_web_cites: list[WebSourceSchema] = []

        if mode == ChatMode.GENERAL_CHAT or llm_result.response_mode == "chat":
            if mode == ChatMode.STRICT_DOCS:
                response_mode = ResponseMode.ABSTAINED
                is_grounded = False
            else:
                response_mode = ResponseMode.CHAT
                is_grounded = False
        elif llm_result.response_mode == "abstained" or not llm_result.is_answerable:
            response_mode = ResponseMode.ABSTAINED
            is_grounded = False
        else:
            verified_doc_cites = verify_doc_citations(llm_result.cited_chunk_ids, chunks)
            verified_web_cites = verify_web_citations(llm_result.cited_web_ids, web_results)

            if verified_doc_cites and verified_web_cites:
                response_mode = ResponseMode.HYBRID_GROUNDED
                is_grounded = True
            elif verified_doc_cites:
                response_mode = ResponseMode.GROUNDED
                is_grounded = True
            elif verified_web_cites:
                response_mode = ResponseMode.WEB_GROUNDED
                is_grounded = True
            elif mode == ChatMode.HYBRID and not chunks and not web_results:
                response_mode = ResponseMode.CHAT
                is_grounded = False
            else:
                response_mode = ResponseMode.ABSTAINED
                is_grounded = False

        return {
            "answer": llm_result.answer or _ABSTENTION_INSUFFICIENT,
            "is_grounded": is_grounded,
            "response_mode": response_mode,
            "citations": verified_doc_cites,
            "web_sources": verified_web_cites,
            "model_used": llm_result.model_used,
            "prompt_tokens": llm_result.prompt_tokens,
            "completion_tokens": llm_result.completion_tokens,
            "latency_ms": elapsed_ms,
            "node_trace": ["synthesize_answer"],
        }

    async def verify_claims(state: RAGGraphState) -> dict:
        """Audit synthesized grounded answers sentence-by-sentence and flag conflicts."""
        response_mode = state["response_mode"]
        chunks = state.get("doc_chunks", [])
        web_results = state.get("web_results", [])

        if response_mode not in {
            ResponseMode.GROUNDED,
            ResponseMode.WEB_GROUNDED,
            ResponseMode.HYBRID_GROUNDED,
        }:
            return {"verification_report": None, "node_trace": ["verify_claims"]}

        report = await verify_answer_claims(
            answer=state["answer"],
            doc_chunks=chunks,
            web_results=web_results,
            embedding_provider=embedding_provider,
        )
        schema = VerificationReportSchema(
            grounding_score=report.grounding_score,
            verified_count=report.verified_count,
            total_claims=report.total_claims,
            claims=[
                ClaimVerificationSchema(
                    claim=item.claim,
                    status=item.status,
                    best_source_ref=item.best_source_ref,
                    best_source_label=item.best_source_label,
                    alignment_score=item.alignment_score,
                )
                for item in report.claims
            ],
            conflicts=[
                ConflictAlertSchema(
                    topic_overlap=c.topic_overlap,
                    source_a_ref=c.source_a_ref,
                    source_b_ref=c.source_b_ref,
                    detail=c.detail,
                )
                for c in report.conflicts
            ],
        )
        elapsed_ms = int((time.perf_counter() - state["started_at"]) * 1000)
        return {
            "verification_report": schema,
            "latency_ms": elapsed_ms,
            "node_trace": ["verify_claims"],
        }

    workflow = StateGraph(RAGGraphState)
    workflow.add_node("route_query", route_query)
    workflow.add_node("retrieve_docs", retrieve_docs)
    workflow.add_node("web_search", web_search)
    workflow.add_node("abstain_no_docs", abstain_no_docs)
    workflow.add_node("synthesize_answer", synthesize_answer)
    workflow.add_node("verify_claims", verify_claims)

    workflow.add_edge(START, "route_query")
    workflow.add_conditional_edges(
        "route_query",
        route_after_start,
        {
            "retrieve_docs": "retrieve_docs",
            "web_search": "web_search",
            "synthesize_answer": "synthesize_answer",
        },
    )
    workflow.add_conditional_edges(
        "retrieve_docs",
        route_after_docs,
        {
            "abstain_no_docs": "abstain_no_docs",
            "web_search": "web_search",
            "synthesize_answer": "synthesize_answer",
        },
    )
    workflow.add_edge("web_search", "synthesize_answer")
    workflow.add_edge("abstain_no_docs", END)
    workflow.add_edge("synthesize_answer", "verify_claims")
    workflow.add_edge("verify_claims", END)

    return workflow.compile()
