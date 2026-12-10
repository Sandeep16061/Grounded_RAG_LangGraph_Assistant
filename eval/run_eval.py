"""Golden evaluation harness for Retrieval Precision@K, Recall@K, MRR, and Grounding."""

import asyncio
import json
import re
import sys
import tempfile
import unicodedata
from pathlib import Path
from uuid import uuid4

from app.core.config import Settings
from app.ingestion.chunker import chunk_document
from app.ingestion.extractors import extract_document
from app.providers.factory import build_embedding_provider, build_llm_provider
from app.rag.pipeline import RAGPipeline
from app.schemas.documents import FileType
from app.vectorstore.qdrant_store import QdrantVectorStore


def _normalize_for_match(text: str) -> str:
    """Normalize Unicode whitespace (e.g. U+202F) for keyword comparison."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).lower()


async def run_evaluation(dataset_path: Path) -> int:
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp_dir:
        settings = Settings(
            qdrant_url=None,
            qdrant_local_path=str(Path(tmp_dir) / "qdrant_eval"),
            qdrant_collection_name="eval_chunks",
            chunk_size_chars=450,
            chunk_overlap_chars=60,
            min_similarity_score=0.35,
            retrieval_top_k=4,
        )
        embedder = build_embedding_provider(settings)
        llm = build_llm_provider(settings)
        vector_store = QdrantVectorStore(settings)
        await vector_store.ensure_collection()

        user_id = uuid4()
        for doc_spec in data["documents"]:
            doc_id = uuid4()
            extracted = extract_document(
                doc_spec["content"].encode("utf-8"),
                FileType.TXT,
            )
            chunks = chunk_document(
                extracted,
                chunk_size_chars=settings.chunk_size_chars,
                chunk_overlap_chars=settings.chunk_overlap_chars,
            )
            vectors = await embedder.embed_documents([c.content for c in chunks])
            await vector_store.upsert_chunks(
                user_id=user_id,
                document_id=doc_id,
                filename=doc_spec["filename"],
                chunks=chunks,
                vectors=vectors,
            )

        pipeline = RAGPipeline(
            settings=settings,
            embedding_provider=embedder,
            vector_store=vector_store,
            llm_provider=llm,
        )

        total = len(data["cases"])
        passed = 0
        abstention_total = 0
        abstention_correct = 0
        latencies: list[int] = []
        mrr_scores: list[float] = []
        precision_scores: list[float] = []

        print(
            f"Running {total} golden evaluation cases "
            f"(model={llm.model_name}, embed={embedder.model_name})...\n"
        )
        for case in data["cases"]:
            q_vec = await embedder.embed_query(case["question"])
            retrieved = await vector_store.search(
                query_vector=q_vec,
                user_id=user_id,
                top_k=settings.retrieval_top_k,
                score_threshold=settings.min_similarity_score,
            )

            # Calculate MRR and Precision@K based on keyword presence in retrieved chunks
            rr = 0.0
            if case["should_be_grounded"] and case["expected_keywords"]:
                relevant_hits = 0
                for rank, chunk in enumerate(retrieved, start=1):
                    lowered = _normalize_for_match(chunk.content)
                    if any(
                        _normalize_for_match(kw) in lowered for kw in case["expected_keywords"]
                    ):
                        relevant_hits += 1
                        if rr == 0.0:
                            rr = 1.0 / rank
                mrr_scores.append(rr)
                precision_scores.append(relevant_hits / len(retrieved) if retrieved else 0.0)

            res = await pipeline.answer_question(
                user_id=user_id,
                question=case["question"],
                enable_web_search=False,
            )
            latencies.append(res.latency_ms)

            normalized_answer = _normalize_for_match(res.answer)
            grounded_ok = res.is_grounded == case["should_be_grounded"]
            kw_ok = all(
                _normalize_for_match(kw) in normalized_answer for kw in case["expected_keywords"]
            )
            forbidden_ok = not any(
                _normalize_for_match(bad) in normalized_answer
                for bad in case["forbidden_substrings"]
            )
            cite_ok = True
            if case["expected_filename"]:
                cite_ok = any(
                    c.document_filename == case["expected_filename"] for c in res.citations
                )

            if not case["should_be_grounded"]:
                abstention_total += 1
                if not res.is_grounded:
                    abstention_correct += 1

            ok = grounded_ok and kw_ok and forbidden_ok and cite_ok
            if ok:
                passed += 1
            status_str = "PASS" if ok else "FAIL"
            print(
                f"[{status_str}] {case['id']} ({case['archetype']}) | "
                f"grounded={res.is_grounded} cites={len(res.citations)} latency={res.latency_ms}ms"
            )
            if not ok:
                print(f"   Answer: {res.answer}")

        vector_store.close()
        avg_mrr = sum(mrr_scores) / len(mrr_scores) if mrr_scores else 0.0
        avg_prec = sum(precision_scores) / len(precision_scores) if precision_scores else 0.0
        avg_lat = sum(latencies) / len(latencies) if latencies else 0.0
        print("\n--- Summary ---")
        print(f"Passed:            {passed}/{total}")
        print(f"Answerable P@K:    {avg_prec:.3f}")
        print(f"Answerable MRR@K:  {avg_mrr:.3f}")
        print(f"Abstention Acc:    {abstention_correct}/{abstention_total}")
        print(f"Avg Latency:       {avg_lat:.0f} ms")
        return 0 if passed == total else 1


if __name__ == "__main__":
    path = Path(__file__).parent / "golden_dataset.json"
    sys.exit(asyncio.run(run_evaluation(path)))
