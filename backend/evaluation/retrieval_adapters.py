"""Offline adapters for the five EnterpriseRAG retrieval experiments.

These adapters reuse the production embedding, ChromaDB, BM25, RRF and
reranker services. They keep experiment controls outside the online API.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from time import perf_counter
from typing import Literal

# Production services are imported lazily so metric/orchestration tests can
# run in lightweight environments without loading the application stack.


def get_embedding_client():
    """Return the production singleton Embedding client."""
    from backend.app.services.document_ingestion import get_embedding_client as factory
    return factory()


def get_vector_store():
    """Return the production singleton ChromaDB client."""
    from backend.app.services.document_ingestion import get_vector_store as factory
    return factory()


def retrieve_bm25_chunks(*args, **kwargs):
    """Delegate to the production BM25 retrieval service."""
    from backend.app.services.bm25_retrieval import retrieve_bm25_chunks as retrieve
    return retrieve(*args, **kwargs)


def _rrf_fusion(*args, **kwargs):
    """Delegate to the production RRF implementation."""
    from backend.app.services.retrieval import _rrf_fusion as fusion
    return fusion(*args, **kwargs)


def rerank_chunks(*args, **kwargs):
    """Delegate to the production BGE-Reranker service."""
    from backend.app.services.rerank_service import rerank_chunks as rerank
    return rerank(*args, **kwargs)


ExperimentMethod = Literal[
    "dense",
    "bm25",
    "hybrid",
    "hybrid_reranker",
    "hybrid_reranker_rewrite",
]

EXPERIMENT_METHODS: tuple[ExperimentMethod, ...] = (
    "dense",
    "bm25",
    "hybrid",
    "hybrid_reranker",
    "hybrid_reranker_rewrite",
)

EXPERIMENT_NAMES: dict[str, str] = {
    "dense": "Dense",
    "bm25": "BM25",
    "hybrid": "Hybrid",
    "hybrid_reranker": "Hybrid+Reranker",
    "hybrid_reranker_rewrite": "Hybrid+Reranker+Rewrite",
}

RETRIEVAL_MULTIPLIER = 3
MIN_CANDIDATE_K = 10

TIMING_KEYS: tuple[str, ...] = (
    "embedding_ms",
    "dense_ms",
    "document_mapping_ms",
    "bm25_ms",
    "rrf_ms",
    "reranker_ms",
    "total_ms",
)


class EvaluationRetrievalError(RuntimeError):
    """Raised when a production retrieval adapter cannot complete an experiment."""


@dataclass(slots=True)
class RetrievalOutcome:
    """Ordered retrieval results plus stage-level wall-clock timings."""

    results: list[dict]
    query_used: str
    rewrite_applied: bool
    timings_ms: dict[str, float] = field(default_factory=dict)


def candidate_k_for(top_k: int) -> int:
    """Use the same candidate multiplier and minimum as online retrieval."""
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k 必须为正整数")
    return max(top_k * RETRIEVAL_MULTIPLIER, MIN_CANDIDATE_K)


def _retrieve_dense(
    db: Session,
    user_id: int,
    query: str,
    candidate_k: int,
    min_similarity: float = 0.0,
) -> tuple[list[dict], dict[str, float]]:
    """Run the production BGE-M3 + ChromaDB path with user-scoped SQL mapping."""
    timings = {
        "embedding_ms": 0.0,
        "dense_ms": 0.0,
        "document_mapping_ms": 0.0,
    }
    from sqlalchemy import select
    from backend.app.db.models import Document

    vector_store = get_vector_store()
    if vector_store.count() <= 0:
        return [], timings

    stage_start = perf_counter()
    embeddings = get_embedding_client().embed_texts([query])
    timings["embedding_ms"] = (perf_counter() - stage_start) * 1000
    if not embeddings:
        raise EvaluationRetrievalError("Query Embedding 返回空结果")

    stage_start = perf_counter()
    matches = vector_store.search(
        query_embedding=embeddings[0],
        top_k=candidate_k,
        user_id=user_id,
    ) or []
    timings["dense_ms"] = (perf_counter() - stage_start) * 1000

    stage_start = perf_counter()
    document_ids: set[int] = set()
    for item in matches:
        metadata = item.get("metadata") or {}
        try:
            document_ids.add(int(metadata["document_id"]))
        except (KeyError, TypeError, ValueError):
            continue

    document_map: dict[int, Document] = {}
    if document_ids:
        documents = db.scalars(
            select(Document).where(
                Document.id.in_(document_ids),
                Document.user_id == user_id,
            )
        ).all()
        document_map = {document.id: document for document in documents}

    results: list[dict] = []
    for item in matches:
        metadata = item.get("metadata") or {}
        try:
            document_id = int(metadata["document_id"])
            chunk_index = int(metadata["chunk_index"])
            chunk_id = str(item["chunk_id"]).strip()
            distance = float(item["distance"])
            content = item["content"]
            document = document_map.get(document_id)

            if (
                document is None
                or not chunk_id
                or not isfinite(distance)
                or not isinstance(content, str)
                or not content.strip()
            ):
                continue

            similarity = 1.0 - distance
            if similarity < min_similarity:
                continue

            results.append(
                {
                    "chunk_id": chunk_id,
                    "document_id": document_id,
                    "filename": document.original_filename,
                    "chunk_index": chunk_index,
                    "content": content,
                    "distance": distance,
                    "similarity": similarity,
                }
            )
        except (KeyError, TypeError, ValueError):
            continue

    timings["document_mapping_ms"] = (perf_counter() - stage_start) * 1000
    return results, timings


def run_retrieval_experiment(
    db: Session,
    user_id: int,
    query: str,
    method: ExperimentMethod,
    top_k: int = 5,
    *,
    rewritten_query: str | None = None,
    min_similarity: float = 0.0,
) -> RetrievalOutcome:
    """Execute one of the five controlled retrieval configurations.

    E uses a precomputed `rewritten_query`, making the rewrite experiment
    deterministic and independent of online LLM sampling.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query 不能为空")
    if isinstance(user_id, bool) or not isinstance(user_id, int):
        raise ValueError("user_id 必须为整数")
    if method not in EXPERIMENT_METHODS:
        raise ValueError(f"未知实验方法: {method}")
    candidate_k = candidate_k_for(top_k)

    original_query = query.strip()
    rewrite_applied = (
        method == "hybrid_reranker_rewrite"
        and isinstance(rewritten_query, str)
        and bool(rewritten_query.strip())
    )
    query_used = rewritten_query.strip() if rewrite_applied else original_query

    timings = {key: 0.0 for key in TIMING_KEYS}
    total_start = perf_counter()

    if method == "dense":
        results, dense_timings = _retrieve_dense(
            db, user_id, query_used, candidate_k, min_similarity
        )
        timings.update(dense_timings)
        results = results[:top_k]

    elif method == "bm25":
        stage_start = perf_counter()
        results = retrieve_bm25_chunks(
            db=db,
            user_id=user_id,
            query=query_used,
            top_k=candidate_k,
        ) or []
        timings["bm25_ms"] = (perf_counter() - stage_start) * 1000
        results = results[:top_k]

    else:
        dense_results, dense_timings = _retrieve_dense(
            db, user_id, query_used, candidate_k, min_similarity
        )
        timings.update(dense_timings)

        stage_start = perf_counter()
        bm25_results = retrieve_bm25_chunks(
            db=db,
            user_id=user_id,
            query=query_used,
            top_k=candidate_k,
        ) or []
        timings["bm25_ms"] = (perf_counter() - stage_start) * 1000

        stage_start = perf_counter()
        candidates = _rrf_fusion(
            dense_results=dense_results,
            bm25_results=bm25_results,
            top_k=candidate_k,
        )
        timings["rrf_ms"] = (perf_counter() - stage_start) * 1000

        if method in ("hybrid_reranker", "hybrid_reranker_rewrite"):
            stage_start = perf_counter()
            results = rerank_chunks(
                query=query_used,
                chunks=candidates,
                top_k=top_k,
            )
            timings["reranker_ms"] = (perf_counter() - stage_start) * 1000
        else:
            results = candidates[:top_k]

    timings["total_ms"] = (perf_counter() - total_start) * 1000
    return RetrievalOutcome(
        results=results,
        query_used=query_used,
        rewrite_applied=rewrite_applied,
        timings_ms=timings,
    )
