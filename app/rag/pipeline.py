"""LangGraph-powered RAG + Web + Conversational AI pipeline wrapper."""

import logging
from dataclasses import dataclass
from uuid import UUID

from app.core.config import Settings
from app.db.models import ChatMessage
from app.providers.base import EmbeddingProvider, LLMProvider
from app.providers.web_search import DDGSWebSearchProvider, WebSearchProvider
from app.rag.graph import (
    RAGGraphState,
    build_rag_graph,
    verify_doc_citations,
    verify_web_citations,
)
from app.repositories.chat_repo import CitationCreateInput
from app.schemas.chat import (
    ChatMode,
    PredictionContextSchema,
    ResponseMode,
    RetrievedChunkPreviewSchema,
    VerificationReportSchema,
    WebCandidatePreviewSchema,
    WebSourceSchema,
)
from app.vectorstore.qdrant_store import QdrantVectorStore

logger = logging.getLogger(__name__)

# Backward-compatible re-export for unit tests
_build_verified_citations = verify_doc_citations
_build_verified_web_citations = verify_web_citations


@dataclass(frozen=True)
class RAGAnswerResult:
    """Output produced by executing one LangGraph RAG/Web/Chat invocation."""

    answer: str
    is_grounded: bool
    response_mode: ResponseMode
    citations: list[CitationCreateInput]
    web_sources: list[WebSourceSchema]
    node_trace: list[str]
    prediction_context: PredictionContextSchema
    verification_report: VerificationReportSchema | None
    model_used: str
    prompt_tokens: int | None
    completion_tokens: int | None
    latency_ms: int
    retrieved_count: int
    web_count: int


class RAGPipeline:
    """Executes compiled LangGraph StateGraph across documents, web, and chat."""

    def __init__(
        self,
        *,
        settings: Settings,
        embedding_provider: EmbeddingProvider,
        vector_store: QdrantVectorStore,
        llm_provider: LLMProvider,
        web_search_provider: WebSearchProvider | None = None,
    ) -> None:
        self.settings = settings
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store
        self.llm_provider = llm_provider
        self.web_search_provider = web_search_provider or DDGSWebSearchProvider(
            timeout_seconds=settings.web_search_timeout_seconds
        )
        self.graph = build_rag_graph(
            settings=settings,
            embedding_provider=embedding_provider,
            vector_store=vector_store,
            llm_provider=llm_provider,
            web_search_provider=self.web_search_provider,
        )

    async def answer_question(
        self,
        *,
        user_id: UUID,
        question: str,
        document_ids: list[UUID] | None = None,
        top_k: int | None = None,
        history: list[ChatMessage] | None = None,
        chat_mode: ChatMode = ChatMode.HYBRID,
        has_documents: bool = True,
        enable_web_search: bool = True,
    ) -> RAGAnswerResult:
        initial_state: RAGGraphState = {
            "user_id": user_id,
            "question": question,
            "document_ids": document_ids,
            "top_k": top_k or self.settings.retrieval_top_k,
            "history": history or [],
            "chat_mode": chat_mode,
            "has_documents": has_documents,
            "enable_web_search": enable_web_search,
        }

        final_state = await self.graph.ainvoke(initial_state)

        doc_chunks = final_state.get("doc_chunks", [])
        web_results = final_state.get("web_results", [])
        citations = final_state.get("citations", [])
        web_sources = final_state.get("web_sources", [])
        node_trace = final_state.get("node_trace", [])
        verification_report = final_state.get("verification_report")
        response_mode = final_state["response_mode"]
        is_grounded = final_state["is_grounded"]

        cited_doc_keys = {(c.document_id, c.chunk_index) for c in citations}
        cited_urls = {w.url for w in web_sources}

        retrieved_previews = [
            RetrievedChunkPreviewSchema(
                chunk_ref=chunk.chunk_ref,
                document_id=chunk.document_id,
                filename=chunk.filename,
                page_number=chunk.page_number,
                section_title=chunk.section_title,
                chunk_index=chunk.chunk_index,
                score=round(chunk.score, 4),
                used_in_citation=(chunk.document_id, chunk.chunk_index) in cited_doc_keys,
                excerpt=(
                    chunk.content[:497].rstrip() + "..."
                    if len(chunk.content) > 500
                    else chunk.content
                ),
            )
            for chunk in doc_chunks
        ]
        web_previews = [
            WebCandidatePreviewSchema(
                web_ref=item.web_ref,
                title=item.title,
                url=item.url,
                used_in_citation=item.url in cited_urls,
                snippet=item.snippet,
            )
            for item in web_results
        ]
        prediction_context = PredictionContextSchema(
            chat_mode=chat_mode,
            embedding_model=self.embedding_provider.model_name,
            llm_model=final_state["model_used"],
            top_k=top_k or self.settings.retrieval_top_k,
            min_similarity_score=self.settings.min_similarity_score,
            history_messages_used=len(history or []),
            retrieved_chunks=retrieved_previews,
            web_candidates=web_previews,
            prompt_tokens=final_state.get("prompt_tokens"),
            completion_tokens=final_state.get("completion_tokens"),
        )

        logger.info(
            "LangGraph completed trace=%s chat_mode=%s response_mode=%s model=%s "
            "grounded=%s docs=%d web=%d doc_cites=%d web_cites=%d latency_ms=%d",
            "->".join(node_trace),
            chat_mode.value,
            response_mode.value,
            final_state["model_used"],
            is_grounded,
            len(doc_chunks),
            len(web_results),
            len(citations),
            len(web_sources),
            final_state["latency_ms"],
        )

        return RAGAnswerResult(
            answer=final_state["answer"],
            is_grounded=is_grounded,
            response_mode=response_mode,
            citations=citations,
            web_sources=web_sources,
            node_trace=node_trace,
            prediction_context=prediction_context,
            verification_report=verification_report,
            model_used=final_state["model_used"],
            prompt_tokens=final_state.get("prompt_tokens"),
            completion_tokens=final_state.get("completion_tokens"),
            latency_ms=final_state["latency_ms"],
            retrieved_count=len(doc_chunks),
            web_count=len(web_results),
        )
