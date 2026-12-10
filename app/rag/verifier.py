"""Epistemic claim-level verification and cross-source contradiction detection."""

import math
import re
from dataclasses import dataclass, field
from typing import Literal

from app.providers.base import EmbeddingProvider
from app.providers.web_search import WebSearchResult
from app.vectorstore.qdrant_store import RetrievedChunk

_CITATION_TAG_RE = re.compile(r"\[(?:C|W)\d+\]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD_RE = re.compile(r"[a-zA-Z]{4,}")
_NUMBER_TOKEN_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
_NEGATION_RE = re.compile(r"\b(?:not|never|no|cannot|can't|prohibited|disabled|rejected)\b", re.I)

_STOPWORDS = frozenset(
    {
        "about",
        "after",
        "also",
        "been",
        "before",
        "between",
        "could",
        "does",
        "from",
        "have",
        "into",
        "more",
        "must",
        "only",
        "other",
        "over",
        "should",
        "some",
        "such",
        "than",
        "that",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "under",
        "using",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "will",
        "with",
        "your",
    }
)


@dataclass(frozen=True)
class ClaimVerificationItem:
    """Verification audit result for a single sentence/claim in the LLM response."""

    claim: str
    status: Literal["verified", "synthesis", "unverified"]
    best_source_ref: str | None
    best_source_label: str | None
    alignment_score: float


@dataclass(frozen=True)
class ConflictAlertItem:
    """Detected numeric or polarity conflict across retrieved sources."""

    topic_overlap: list[str]
    source_a_ref: str
    source_b_ref: str
    detail: str


@dataclass(frozen=True)
class VerificationReport:
    """Aggregate epistemic audit attached to grounded LangGraph responses."""

    grounding_score: float
    verified_count: int
    total_claims: int
    claims: list[ClaimVerificationItem] = field(default_factory=list)
    conflicts: list[ConflictAlertItem] = field(default_factory=list)


def split_atomic_claims(answer: str) -> list[str]:
    """Split an answer into clean, non-trivial factual sentences/clauses."""
    cleaned_lines: list[str] = []
    for raw_part in _SENTENCE_SPLIT_RE.split(answer.strip()):
        part = _CITATION_TAG_RE.sub("", raw_part).strip()
        part = re.sub(r"^[•\-\*\d.)\s]+", "", part).strip()
        if len(part) >= 18 and not part.lower().startswith("sources:"):
            cleaned_lines.append(part[:320])
    return cleaned_lines[:10]


def _cosine(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=False))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


def _keywords(text: str) -> set[str]:
    return {w.lower() for w in _WORD_RE.findall(text) if w.lower() not in _STOPWORDS}


def detect_cross_source_conflicts(
    doc_chunks: list[RetrievedChunk],
    web_results: list[WebSearchResult],
) -> list[ConflictAlertItem]:
    """Detect potential numeric or polarity contradictions across sources."""
    sources: list[tuple[str, str, str]] = [
        (chunk.chunk_ref, f"Doc:{chunk.filename}", chunk.content)
        for chunk in doc_chunks
    ] + [
        (web.web_ref, f"Web:{web.title[:40]}", web.snippet)
        for web in web_results
    ]

    alerts: list[ConflictAlertItem] = []
    for i in range(len(sources)):
        ref_a, label_a, text_a = sources[i]
        kw_a = _keywords(text_a)
        nums_a = set(_NUMBER_TOKEN_RE.findall(text_a))
        neg_a = bool(_NEGATION_RE.search(text_a))

        for j in range(i + 1, len(sources)):
            ref_b, label_b, text_b = sources[j]
            # Only flag conflicts between distinct files/origins (Doc vs Web or different Docs)
            if label_a == label_b:
                continue
            kw_b = _keywords(text_b)
            shared = sorted(kw_a & kw_b)
            if len(shared) < 3:
                continue

            nums_b = set(_NUMBER_TOKEN_RE.findall(text_b))
            neg_b = bool(_NEGATION_RE.search(text_b))

            if (
                nums_a
                and nums_b
                and nums_a != nums_b
                and not (nums_a <= nums_b or nums_b <= nums_a)
            ):
                alerts.append(
                    ConflictAlertItem(
                        topic_overlap=shared[:5],
                        source_a_ref=ref_a,
                        source_b_ref=ref_b,
                        detail=(
                            f"{label_a} [{ref_a}] cites numbers {sorted(nums_a)[:3]} whereas "
                            f"{label_b} [{ref_b}] cites {sorted(nums_b)[:3]} on shared topic "
                            f"({', '.join(shared[:4])})."
                        ),
                    )
                )
            elif neg_a != neg_b and len(shared) >= 4:
                alerts.append(
                    ConflictAlertItem(
                        topic_overlap=shared[:5],
                        source_a_ref=ref_a,
                        source_b_ref=ref_b,
                        detail=(
                            f"Polarity difference detected between {label_a} [{ref_a}] and "
                            f"{label_b} [{ref_b}] regarding ({', '.join(shared[:4])})."
                        ),
                    )
                )
            if len(alerts) >= 4:
                return alerts
    return alerts


async def verify_answer_claims(
    *,
    answer: str,
    doc_chunks: list[RetrievedChunk],
    web_results: list[WebSearchResult],
    embedding_provider: EmbeddingProvider,
) -> VerificationReport:
    """Compute per-claim semantic alignment against retrieved evidence and detect conflicts."""
    conflicts = detect_cross_source_conflicts(doc_chunks, web_results)
    claims = split_atomic_claims(answer)
    evidence_entries: list[tuple[str, str, str]] = [
        (chunk.chunk_ref, chunk.filename, chunk.content)
        for chunk in doc_chunks
    ] + [
        (web.web_ref, web.title[:60], web.snippet)
        for web in web_results
    ]

    if not claims or not evidence_entries:
        return VerificationReport(
            grounding_score=0.0,
            verified_count=0,
            total_claims=0,
            claims=[],
            conflicts=conflicts,
        )

    claim_vectors = await embedding_provider.embed_documents(claims)
    evidence_vectors = await embedding_provider.embed_documents(
        [entry[2] for entry in evidence_entries]
    )

    audited_claims: list[ClaimVerificationItem] = []
    verified_count = 0

    for claim_text, c_vec in zip(claims, claim_vectors, strict=True):
        best_score = -1.0
        best_ref: str | None = None
        best_label: str | None = None
        for (ref, label, _), e_vec in zip(evidence_entries, evidence_vectors, strict=True):
            sim = _cosine(c_vec, e_vec)
            if sim > best_score:
                best_score = sim
                best_ref = ref
                best_label = label

        score = round(max(0.0, best_score), 4)
        status: Literal["verified", "synthesis", "unverified"]
        if score >= 0.56:
            status = "verified"
            verified_count += 1
        elif score >= 0.40:
            status = "synthesis"
            verified_count += 1
        else:
            status = "unverified"

        audited_claims.append(
            ClaimVerificationItem(
                claim=claim_text,
                status=status,
                best_source_ref=best_ref,
                best_source_label=best_label,
                alignment_score=score,
            )
        )

    avg_score = round(
        sum(item.alignment_score for item in audited_claims) / len(audited_claims), 4
    )
    return VerificationReport(
        grounding_score=avg_score,
        verified_count=verified_count,
        total_claims=len(audited_claims),
        claims=audited_claims,
        conflicts=conflicts,
    )
