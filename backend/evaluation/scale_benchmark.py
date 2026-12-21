"""EnterpriseRAG scale benchmark using the actual production service interfaces.

Run this file directly:
    python backend/evaluation/scale_benchmark.py run --scales 100,500

Direct-file execution avoids importing backend.evaluation.__init__, which
currently imports the optional Pydantic-backed golden-dataset package.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import random
import statistics
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_SCALES = (100, 500, 1000, 5000, 10000)
DEFAULT_QUERIES = (
    "FastAPI SQLAlchemy 用户认证 API 路由",
    "ChromaDB 向量检索 embedding cosine similarity",
    "BM25 中文分词 jieba 倒排索引",
    "BGE Reranker 候选文档相关性精排",
    "SQLAlchemy 数据库连接池 并发事务",
)
STRATEGIES = ("dense", "bm25", "hybrid", "hybrid_reranker")
STRATEGY_NAMES = {
    "dense": "Dense",
    "bm25": "BM25",
    "hybrid": "Hybrid",
    "hybrid_reranker": "Hybrid + Reranker",
}
TIMING_KEYS = (
    "embedding_ms",
    "dense_ms",
    "document_mapping_ms",
    "bm25_ms",
    "rrf_ms",
    "reranker_ms",
    "total_ms",
)
RETRIEVAL_MULTIPLIER = 3
MIN_CANDIDATE_K = 10
DEFAULT_OUTPUT_DIR = ROOT / "backend" / "evaluation" / "performance_results"

TOPICS = (
    (
        "FastAPI 后端接口与用户认证",
        "FastAPI SQLAlchemy API authentication",
        "router dependency injection JWT middleware endpoint",
    ),
    (
        "ChromaDB 向量数据库与语义检索",
        "ChromaDB vector database semantic retrieval",
        "embedding cosine distance collection metadata vector",
    ),
    (
        "BM25 中文关键词检索与文本分词",
        "BM25 keyword retrieval and tokenization",
        "jieba tokenizer inverted index term frequency IDF",
    ),
    (
        "BGE Reranker 文档相关性精排",
        "BGE Reranker document relevance ranking",
        "cross encoder candidate ranking relevance score batch",
    ),
    (
        "SQLAlchemy 数据库连接池与事务管理",
        "SQLAlchemy database connection pool transaction",
        "session engine pool concurrency commit rollback",
    ),
    (
        "RAG 文档解析与文本分块",
        "RAG document parsing and chunk splitting",
        "PDF parser recursive splitter overlap chunk metadata",
    ),
    (
        "Redis 缓存与 LRU 过期策略",
        "Redis cache and LRU expiration strategy",
        "cache hit miss TTL eviction key value",
    ),
    (
        "Python 自动化测试与持续集成",
        "Python automated testing and continuous integration",
        "pytest fixture mock coverage pipeline regression",
    ),
)


def candidate_k_for(top_k: int) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    return max(top_k * RETRIEVAL_MULTIPLIER, MIN_CANDIDATE_K)


def percentile(values: Sequence[float], quantile: float) -> float:
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be within [0, 1]")
    samples = sorted(float(value) for value in values)
    if not samples:
        return 0.0
    if any(not math.isfinite(value) for value in samples):
        raise ValueError("latency samples must be finite")
    rank = max(1, math.ceil(quantile * len(samples)))
    return samples[min(rank - 1, len(samples) - 1)]


def summarize_latency(values: Sequence[float]) -> dict[str, float | int]:
    samples = [float(value) for value in values]
    if any(not math.isfinite(value) for value in samples):
        raise ValueError("latency samples must be finite")
    if not samples:
        return {
            "count": 0, "mean_ms": 0.0, "min_ms": 0.0,
            "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0,
        }
    return {
        "count": len(samples),
        "mean_ms": round(statistics.fmean(samples), 3),
        "min_ms": round(min(samples), 3),
        "p50_ms": round(percentile(samples, 0.50), 3),
        "p95_ms": round(percentile(samples, 0.95), 3),
        "p99_ms": round(percentile(samples, 0.99), 3),
        "max_ms": round(max(samples), 3),
    }


def parse_int_list(value: str) -> tuple[int, ...]:
    try:
        parsed = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not parsed or any(item <= 0 for item in parsed):
        raise argparse.ArgumentTypeError("all scales must be positive integers")
    if len(parsed) != len(set(parsed)):
        raise argparse.ArgumentTypeError("duplicate scales are not allowed")
    return parsed


def parse_strategy_list(value: str) -> tuple[str, ...]:
    parsed = tuple(part.strip().lower() for part in value.split(",") if part.strip())
    if not parsed:
        raise argparse.ArgumentTypeError("at least one strategy is required")
    unknown = sorted(set(parsed) - set(STRATEGIES))
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown strategies: {', '.join(unknown)}")
    if len(parsed) != len(set(parsed)):
        raise argparse.ArgumentTypeError("duplicate strategies are not allowed")
    return parsed


def _synthetic_text(index: int, rng: random.Random) -> str:
    zh, en, terms = TOPICS[index % len(TOPICS)]
    component = rng.choice(("服务层", "数据层", "检索层", "模型层", "工程层"))
    scenario = rng.choice((
        "请求处理与异常追踪", "批量任务和资源调度", "索引构建与增量更新",
        "性能监控和日志分析", "权限隔离与数据一致性", "模型推理与结果排序",
    ))
    return (
        f"文档编号 {index:06d}。主题：{zh}。英文主题：{en}。"
        f"所属模块：{component}。应用场景：{scenario}。关键技术：{terms}。"
        "工程说明：系统通过清晰的模块边界组织业务逻辑，对输入参数、"
        "数据结构、异常路径和运行日志进行统一管理。"
        "任务批次使用可复现配置记录处理过程，并观察响应时间、资源使用"
        "和结果稳定性。Implementation note: deterministic execution, "
        "structured metadata, bounded batches, cache lifecycle management, "
        "and repeatable evaluation for enterprise retrieval workloads."
    )


def build_synthetic_texts(
    chunk_count: int, seed: int = 20261216
) -> list[str]:
    if isinstance(chunk_count, bool) or not isinstance(chunk_count, int) or chunk_count <= 0:
        raise ValueError("chunk_count must be a positive integer")
    rng = random.Random(seed)
    return [_synthetic_text(index, rng) for index in range(chunk_count)]


def _production_services() -> dict[str, Any]:
    """Import the real EnterpriseRAG production components lazily."""
    from backend.app.db.models import Document, DocumentChunk
    from backend.app.services.document_ingestion import get_embedding_client
    from backend.app.vectorstore.chroma import ChromaVectorStore
    from backend.app.services.bm25_retrieval import (
        retrieve_bm25_chunks,
        invalidate_bm25_cache,
        clear_bm25_cache,
    )
    from backend.app.services.retrieval import _rrf_fusion
    from backend.app.services.rerank_service import rerank_chunks
    from backend.app.reranker.client import get_reranker_client

    return {
        "Document": Document,
        "DocumentChunk": DocumentChunk,
        "get_embedding_client": get_embedding_client,
        "ChromaVectorStore": ChromaVectorStore,
        "retrieve_bm25_chunks": retrieve_bm25_chunks,
        "invalidate_bm25_cache": invalidate_bm25_cache,
        "clear_bm25_cache": clear_bm25_cache,
        "rrf_fusion": _rrf_fusion,
        "rerank_chunks": rerank_chunks,
        "get_reranker_client": get_reranker_client,
    }


def _to_list(vector: Any) -> list[float]:
    if hasattr(vector, "tolist"):
        vector = vector.tolist()
    return [float(value) for value in vector]


def _create_isolated_database(workspace: Path, services: dict[str, Any], chunk_count: int, seed: int):
    """Create a temporary SQLite DB with actual production ORM models."""
    from sqlalchemy import create_engine, event
    from sqlalchemy.orm import sessionmaker

    Document = services["Document"]
    DocumentChunk = services["DocumentChunk"]
    database_path = workspace / "synthetic_benchmark.sqlite3"
    engine = create_engine(
        f"sqlite:///{database_path.as_posix()}",
        connect_args={"check_same_thread": False},
    )

    # The synthetic benchmark uses a reserved user ID and does not create user
    # accounts. Foreign-key checks are disabled only on this temporary SQLite DB.
    @event.listens_for(engine, "connect")
    def _disable_fk(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=OFF")
        cursor.close()

    Document.__table__.create(engine)
    DocumentChunk.__table__.create(engine)

    SessionLocal = sessionmaker(
        bind=engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )
    db = SessionLocal()

    user_id = 8_000_000 + chunk_count
    chunks_per_document = 100
    document_count = math.ceil(chunk_count / chunks_per_document)
    documents = []

    for document_index in range(document_count):
        document = Document(
            user_id=user_id,
            original_filename=f"scale_document_{document_index:04d}.txt",
            stored_filename=f"scale_{chunk_count}_{seed}_{document_index:04d}.txt",
            storage_path=f"synthetic://scale/{chunk_count}/{document_index}",
            file_extension=".txt",
            content_type="text/plain",
            file_size=0,
        )
        documents.append(document)

    db.add_all(documents)
    db.commit()
    for document in documents:
        db.refresh(document)

    texts = build_synthetic_texts(chunk_count, seed)
    chunk_rows = []
    for index, content in enumerate(texts):
        document = documents[index // chunks_per_document]
        chunk_rows.append(DocumentChunk(
            document_id=document.id,
            chunk_index=index % chunks_per_document,
            content=content,
            char_count=len(content),
        ))
    db.add_all(chunk_rows)
    db.commit()
    for chunk in chunk_rows:
        db.refresh(chunk)

    return engine, db, user_id, documents, chunk_rows



def _restore_database(workspace, services, chunk_count, seed):
    from sqlalchemy import create_engine, select
    from sqlalchemy.orm import sessionmaker

    database_path = workspace / "synthetic_benchmark.sqlite3"

    if not database_path.is_file():
        raise RuntimeError("Existing SQLite database not found")

    Document = services["Document"]
    DocumentChunk = services["DocumentChunk"]

    engine = create_engine(
        f"sqlite:///{database_path.as_posix()}"
    )

    db = sessionmaker(bind=engine)()

    try:
        user_id = 8_000_000 + chunk_count

        documents = db.scalars(
            select(Document).order_by(Document.id)
        ).all()

        chunks = db.scalars(
            select(DocumentChunk).order_by(DocumentChunk.id)
        ).all()

        if len(chunks) != chunk_count:
            raise RuntimeError("Existing corpus size mismatch")

        if len(documents) != math.ceil(chunk_count / 100):
            raise RuntimeError("Existing document count mismatch")

        if any(d.user_id != user_id for d in documents):
            raise RuntimeError("Workspace user mismatch")

        if [c.content for c in chunks] != build_synthetic_texts(
            chunk_count, seed
        ):
            raise RuntimeError("Existing corpus content mismatch")

        for index, chunk in enumerate(chunks):
            if (
                chunk.document_id != documents[index // 100].id
                or chunk.chunk_index != index % 100
            ):
                raise RuntimeError("Chunk metadata mismatch")

        print(
            f"[Resume] SQLite restored: {len(chunks)} chunks",
            flush=True,
        )

        return engine, db, user_id, documents, chunks

    except Exception:
        db.close()
        engine.dispose()
        raise


def _index_vectors(
    chunks: Sequence[Any],
    user_id: int,
    embedding_client: Any,
    vector_store: Any,
    batch_size: int,
) -> float:
    start = time.perf_counter()

    existing = vector_store.collection.get(
        include=["documents", "metadatas"]
    )

    expected = {str(c.id): c for c in chunks}
    existing_ids = set(existing["ids"])

    for cid, content, metadata in zip(
        existing["ids"],
        existing["documents"],
        existing["metadatas"],
    ):
        chunk = expected.get(cid)

        if chunk is None:
            raise RuntimeError("Unexpected existing vector ID")

        if (
            content != chunk.content
            or metadata.get("user_id") != user_id
            or metadata.get("document_id") != chunk.document_id
            or metadata.get("chunk_index") != chunk.chunk_index
        ):
            raise RuntimeError("Existing vector metadata mismatch")

    chunks = [
        c for c in chunks
        if str(c.id) not in existing_ids
    ]

    print(f"[Resume] Reused vectors: {len(existing_ids)}", flush=True)
    print(f"[Resume] Missing vectors: {len(chunks)}", flush=True)

    for offset in range(0, len(chunks), batch_size):
        batch = chunks[offset:offset + batch_size]
        texts = [chunk.content for chunk in batch]
        embeddings = embedding_client.embed_texts(texts)
        if len(embeddings) != len(batch):
            raise RuntimeError(
                f"Embedding count mismatch: expected={len(batch)}, got={len(embeddings)}"
            )
        vectors = [_to_list(item) for item in embeddings]
        if any(len(vector) != vector_store.DIMENSION for vector in vectors):
            raise RuntimeError(
                f"Embedding dimension mismatch; expected {vector_store.DIMENSION}"
            )
        vector_store.collection.upsert(
            ids=[str(chunk.id) for chunk in batch],
            embeddings=vectors,
            documents=texts,
            metadatas=[
                {
                    "document_id": int(chunk.document_id),
                    "chunk_index": int(chunk.chunk_index),
                    "user_id": int(user_id),
                }
                for chunk in batch
            ],
        )
    return (time.perf_counter() - start) * 1000


def _dense_retrieve(
    query: str,
    user_id: int,
    candidate_k: int,
    min_similarity: float,
    db: Any,
    embedding_client: Any,
    vector_store: Any,
    services: dict[str, Any],
) -> tuple[list[dict], dict[str, float]]:
    from sqlalchemy import select

    timings = {
        "embedding_ms": 0.0,
        "dense_ms": 0.0,
        "document_mapping_ms": 0.0,
    }

    start = time.perf_counter()
    embeddings = embedding_client.embed_texts([query])
    timings["embedding_ms"] = (time.perf_counter() - start) * 1000
    if not embeddings:
        raise RuntimeError("Query Embedding returned an empty result")

    start = time.perf_counter()
    matches = vector_store.search(
        query_embedding=_to_list(embeddings[0]),
        top_k=candidate_k,
        user_id=user_id,
    ) or []
    timings["dense_ms"] = (time.perf_counter() - start) * 1000

    Document = services["Document"]
    document_ids = set()
    for item in matches:
        try:
            document_ids.add(int((item.get("metadata") or {})["document_id"]))
        except (KeyError, TypeError, ValueError):
            continue

    start = time.perf_counter()
    document_map = {}
    if document_ids:
        records = db.scalars(
            select(Document).where(
                Document.id.in_(document_ids),
                Document.user_id == user_id,
            )
        ).all()
        document_map = {item.id: item for item in records}

    results = []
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
                document is None or not chunk_id
                or not math.isfinite(distance)
                or not isinstance(content, str) or not content.strip()
            ):
                continue
            similarity = 1.0 - distance
            if similarity < min_similarity:
                continue
            results.append({
                "chunk_id": chunk_id,
                "document_id": document_id,
                "filename": document.original_filename,
                "chunk_index": chunk_index,
                "content": content,
                "distance": distance,
                "similarity": similarity,
            })
        except (KeyError, TypeError, ValueError):
            continue

    timings["document_mapping_ms"] = (time.perf_counter() - start) * 1000
    return results, timings


def _run_one(
    strategy: str,
    query: str,
    user_id: int,
    candidate_k: int,
    top_k: int,
    min_similarity: float,
    db: Any,
    embedding_client: Any,
    vector_store: Any,
    services: dict[str, Any],
) -> dict[str, Any]:
    timings = {key: 0.0 for key in TIMING_KEYS}
    total_start = time.perf_counter()
    dense_results = []
    bm25_results = []
    results = []
    candidate_count = 0
    reranker_input_count = 0

    if strategy in ("dense", "hybrid", "hybrid_reranker"):
        dense_results, dense_timings = _dense_retrieve(
            query, user_id, candidate_k, min_similarity,
            db, embedding_client, vector_store, services,
        )
        timings.update(dense_timings)

    if strategy in ("bm25", "hybrid", "hybrid_reranker"):
        start = time.perf_counter()
        bm25_results = services["retrieve_bm25_chunks"](
            db=db,
            user_id=user_id,
            query=query,
            top_k=candidate_k,
        ) or []
        timings["bm25_ms"] = (time.perf_counter() - start) * 1000

    if strategy == "dense":
        results = dense_results[:top_k]
        candidate_count = len(dense_results)
    elif strategy == "bm25":
        results = bm25_results[:top_k]
        candidate_count = len(bm25_results)
    else:
        start = time.perf_counter()
        candidates = services["rrf_fusion"](
            dense_results=dense_results,
            bm25_results=bm25_results,
            top_k=candidate_k,
        )
        timings["rrf_ms"] = (time.perf_counter() - start) * 1000
        candidate_count = len(candidates)

        if strategy == "hybrid":
            results = candidates[:top_k]
        else:
            reranker_input_count = len(candidates)
            start = time.perf_counter()
            results = services["rerank_chunks"](
                query=query,
                chunks=candidates,
                top_k=top_k,
            )
            timings["reranker_ms"] = (time.perf_counter() - start) * 1000

    timings["total_ms"] = (time.perf_counter() - total_start) * 1000
    return {
        "strategy": strategy,
        "status": "success",
        "error": None,
        "timings_ms": {key: round(float(value), 4) for key, value in timings.items()},
        "candidate_count": candidate_count,
        "reranker_input_count": reranker_input_count,
        "result_count": len(results),
        "retrieved_chunk_ids": [str(item.get("chunk_id")) for item in results],
    }


def _summarize(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    successful = [item for item in samples if item["status"] == "success"]
    failed = [item for item in samples if item["status"] == "failed"]
    summary = {
        "requested_samples": len(samples),
        "successful_samples": len(successful),
        "failed_samples": len(failed),
        "error_rate": round(len(failed) / len(samples), 4) if samples else 0.0,
        "latency": summarize_latency(
            [item["timings_ms"]["total_ms"] for item in successful]
        ),
        "stage_latency": {},
        "mean_candidate_count": round(
            statistics.fmean(item["candidate_count"] for item in successful), 2
        ) if successful else 0.0,
        "mean_reranker_input_count": round(
            statistics.fmean(item["reranker_input_count"] for item in successful), 2
        ) if successful else 0.0,
        "mean_result_count": round(
            statistics.fmean(item["result_count"] for item in successful), 2
        ) if successful else 0.0,
        "errors": [item["error"] for item in failed[:10]],
    }
    for key in TIMING_KEYS:
        summary["stage_latency"][key] = summarize_latency(
            [item["timings_ms"][key] for item in successful]
        )
    return summary


def run_scale_benchmark(
    chunk_count: int,
    strategies: Sequence[str] = STRATEGIES,
    queries: Sequence[str] = DEFAULT_QUERIES,
    warmup: int = 1,
    repeat: int = 3,
    top_k: int = 5,
    min_similarity: float = 0.0,
    embedding_batch_size: int = 32,
    seed: int = 20261216,
    keep_workspace: bool = False,
) -> dict[str, Any]:
    if chunk_count <= 0:
        raise ValueError("chunk_count must be positive")
    if not strategies or any(item not in STRATEGIES for item in strategies):
        raise ValueError("unsupported strategy")
    if not queries or any(not isinstance(item, str) or not item.strip() for item in queries):
        raise ValueError("queries must contain non-empty strings")
    if warmup < 0 or repeat <= 0 or embedding_batch_size <= 0:
        raise ValueError("invalid warmup, repeat or embedding batch size")
    if not math.isfinite(float(min_similarity)):
        raise ValueError("min_similarity must be finite")

    services = _production_services()
    run_id = uuid.uuid4().hex[:10]

    resume_path = os.getenv("ENTERPRISERAG_SCALE_RESUME")

    if resume_path:
        workspace = Path(resume_path).resolve()
        workspace_root = (DEFAULT_OUTPUT_DIR / "workspaces").resolve()

        if workspace.parent != workspace_root:
            raise RuntimeError("Invalid resume workspace directory")

        if not workspace.is_dir():
            raise RuntimeError("Resume workspace does not exist")

        if not workspace.name.startswith(f"scale_{chunk_count}_"):
            raise RuntimeError("Resume scale mismatch")

        run_id = workspace.name.rsplit("_", 1)[-1]
        temporary = None
        keep_workspace = True

    elif keep_workspace:
        workspace = DEFAULT_OUTPUT_DIR / "workspaces" / f"scale_{chunk_count}_{run_id}"
        workspace.mkdir(parents=True, exist_ok=False)
        temporary = None
    else:
        temporary = tempfile.TemporaryDirectory(prefix=f"enterpriserag_scale_{chunk_count}_")
        workspace = Path(temporary.name)

    engine = db = vector_store = None
    user_id = 8_000_000 + chunk_count
    try:
        database_factory = (
            _restore_database
            if resume_path
            else _create_isolated_database
        )

        engine, db, user_id, documents, chunks = database_factory(
            workspace, services, chunk_count, seed
        )

        # The real BM25 builder reads chunk.document_id -> Document and scopes
        # by user_id. This benchmark's reserved user ID isolates its cache key.
        embedding_client = services["get_embedding_client"]()
        collection_name = f"scale_{chunk_count}_{run_id}"
        vector_store = services["ChromaVectorStore"](
            persist_directory=str(workspace / "chroma"),
            collection_name=collection_name,
        )

        index_build_ms = _index_vectors(
            chunks, user_id, embedding_client, vector_store, embedding_batch_size
        )

        if vector_store.count() != chunk_count:
            raise RuntimeError("Final vector count mismatch")

        print(
            f"[Resume] Index ready: {vector_store.count()}/{chunk_count}",
            flush=True,
        )

        services["invalidate_bm25_cache"](user_id)
        bm25_cold = {
            "status": "skipped", "latency_ms": None, "result_count": 0, "error": None
        }
        if any(item in strategies for item in ("bm25", "hybrid", "hybrid_reranker")):
            try:
                start = time.perf_counter()
                cold_results = services["retrieve_bm25_chunks"](
                    db=db, user_id=user_id, query=queries[0],
                    top_k=candidate_k_for(top_k),
                ) or []
                bm25_cold = {
                    "status": "success",
                    "latency_ms": round((time.perf_counter() - start) * 1000, 3),
                    "result_count": len(cold_results),
                    "error": None,
                }
            except Exception as exc:
                bm25_cold = {
                    "status": "failed", "latency_ms": None, "result_count": 0,
                    "error": f"{type(exc).__name__}: {exc}",
                }

        reranker_init_ms = None
        reranker_init_error = None
        if "hybrid_reranker" in strategies:
            try:
                start = time.perf_counter()
                services["get_reranker_client"]()
                reranker_init_ms = round((time.perf_counter() - start) * 1000, 3)
            except Exception as exc:
                reranker_init_error = f"{type(exc).__name__}: {exc}"

        samples_by_strategy = {strategy: [] for strategy in strategies}

        for index in range(warmup):
            query = queries[index % len(queries)]
            for strategy in strategies:
                try:
                    _run_one(
                        strategy, query, user_id, candidate_k_for(top_k), top_k,
                        min_similarity, db, embedding_client, vector_store, services,
                    )
                except Exception:
                    # Warmup errors are excluded from latency samples. The same
                    # execution path is recorded in the measured iterations.
                    pass

        for iteration in range(repeat):
            for query_index, query in enumerate(queries):
                for strategy in strategies:
                    try:
                        sample = _run_one(
                            strategy, query, user_id, candidate_k_for(top_k), top_k,
                            min_similarity, db, embedding_client, vector_store, services,
                        )
                    except Exception as exc:
                        sample = {
                            "strategy": strategy,
                            "status": "failed",
                            "error": f"{type(exc).__name__}: {exc}",
                            "timings_ms": {key: 0.0 for key in TIMING_KEYS},
                            "candidate_count": 0,
                            "reranker_input_count": 0,
                            "result_count": 0,
                            "retrieved_chunk_ids": [],
                        }
                    sample["iteration"] = iteration + 1
                    sample["query_index"] = query_index
                    samples_by_strategy[strategy].append(sample)

        experiments = {
            strategy: {
                "name": STRATEGY_NAMES[strategy],
                "metrics": _summarize(samples),
                "per_query": samples,
            }
            for strategy, samples in samples_by_strategy.items()
        }

        return {
            "chunk_count": chunk_count,
            "user_id": user_id,
            "document_count": len(documents),
            "candidate_k": candidate_k_for(top_k),
            "top_k": top_k,
            "query_count": len(queries),
            "warmup_runs_per_strategy": warmup,
            "repeat": repeat,
            "sample_count_per_strategy": repeat * len(queries),
            "seed": seed,
            "embedding_index_build_ms": round(index_build_ms, 3),
            "resumed_workspace": bool(resume_path),
            "index_build_scope": (
                "incremental" if resume_path else "full"
            ),
            "vector_count": int(vector_store.count()),
            "bm25_cache": {
                "cold": bm25_cold,
                "hot": experiments.get("bm25", {}).get("metrics", {}).get(
                    "stage_latency", {}
                ).get("bm25_ms"),
            },
            "reranker": {
                "initialization_ms": reranker_init_ms,
                "initialization_error": reranker_init_error,
            },
            "experiments": experiments,
            "workspace": str(workspace) if keep_workspace else None,
            "status": (
                "success"
                if any(item["metrics"]["successful_samples"] > 0
                       for item in experiments.values())
                else "failed"
            ),
        }
    finally:
        try:
            services["invalidate_bm25_cache"](user_id)
            services["clear_bm25_cache"]()
        except Exception:
            pass
        if db is not None:
            db.close()
        if engine is not None:
            engine.dispose()
        # Release the isolated benchmark Chroma system before
        # removing its temporary files on Windows.
        if temporary is not None and vector_store is not None:
            chroma_client = getattr(vector_store, "client", None)
            chroma_system = getattr(chroma_client, "_system", None)

            if chroma_system is not None:
                stop = getattr(chroma_system, "stop", None)
                if callable(stop):
                    try:
                        stop()
                    except Exception as exc:
                        print(
                            f"[Chroma Shutdown Warning] {exc}",
                            flush=True,
                        )

            # Drop references to collections and clients.
            try:
                vector_store.collection = None
                vector_store.client = None
            except Exception:
                pass

            del chroma_system, chroma_client

        vector_store = None
        gc.collect()

        if temporary is not None:
            import time as _cleanup_time

            for attempt in range(1, 6):
                try:
                    temporary.cleanup()
                    print(
                        "[Cleanup] Temporary workspace removed",
                        flush=True,
                    )
                    break
                except PermissionError as exc:
                    if attempt == 5:
                        print(
                            f"[Cleanup Warning] After 5 attempts: {exc}",
                            flush=True,
                        )
                    else:
                        gc.collect()
                        _cleanup_time.sleep(0.5 * attempt)


def run_benchmark(
    scales: Sequence[int],
    strategies: Sequence[str],
    warmup: int,
    repeat: int,
    top_k: int,
    min_similarity: float,
    embedding_batch_size: int,
    seed: int,
    keep_workspace: bool,
) -> dict[str, Any]:
    results = []
    for scale in scales:
        print(f"\n========== SCALE {scale:,} CHUNKS ==========", flush=True)
        try:
            item = run_scale_benchmark(
                chunk_count=scale,
                strategies=strategies,
                warmup=warmup,
                repeat=repeat,
                top_k=top_k,
                min_similarity=min_similarity,
                embedding_batch_size=embedding_batch_size,
                seed=seed,
                keep_workspace=keep_workspace,
            )
        except Exception as exc:
            item = {
                "chunk_count": scale,
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "experiments": {},
            }
        results.append(item)

        checkpoint_dir = DEFAULT_OUTPUT_DIR / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        checkpoint = checkpoint_dir / f"scale_{scale}_{uuid.uuid4().hex[:8]}.json"
        temporary_file = checkpoint.with_suffix(".tmp")

        temporary_file.write_text(
            json.dumps(item, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary_file.replace(checkpoint)

        print(f"Checkpoint saved: {checkpoint}", flush=True)
        print(f"Scale {scale:,}: {item['status']}", flush=True)
        for strategy, experiment in item.get("experiments", {}).items():
            latency = experiment["metrics"]["latency"]
            print(
                f"  {strategy:18s} "
                f"P50={latency['p50_ms']:.2f}ms "
                f"P95={latency['p95_ms']:.2f}ms "
                f"failed={experiment['metrics']['failed_samples']}",
                flush=True,
            )

    return {
        "schema_version": "1.1",
        "benchmark": "EnterpriseRAG production retrieval scale benchmark",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scope": (
            "Uses production EmbeddingClient, ChromaVectorStore, BM25 retrieval, "
            "RRF fusion and rerank_chunks. SQL data is stored in an isolated "
            "temporary SQLite database using production Document/DocumentChunk "
            "ORM models. Chroma uses a dedicated temporary collection. "
            "HTTP/API overhead and external SQL database latency are excluded."
        ),
        "environment": {
            "platform": sys.platform,
            "python": sys.version,
            "cpu_count": os.cpu_count(),
        },
        "config": {
            "scales": list(scales),
            "strategies": list(strategies),
            "queries": list(DEFAULT_QUERIES),
            "warmup": warmup,
            "repeat": repeat,
            "top_k": top_k,
            "candidate_k": candidate_k_for(top_k),
            "min_similarity": min_similarity,
            "embedding_batch_size": embedding_batch_size,
            "seed": seed,
            "keep_workspace": keep_workspace,
        },
        "scale_results": results,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# EnterpriseRAG 规模化检索性能报告",
        "",
        f"- 生成时间：{report.get('generated_at', '')}",
        f"- 测试范围：{report.get('scope', '')}",
        f"- 测试策略：{', '.join(report.get('config', {}).get('strategies', []))}",
        "",
        "## 1. 不同 Chunk 规模的 P95 延迟",
        "",
        "| Chunk 数 | Dense P95 (ms) | BM25 P95 (ms) | Hybrid P95 (ms) | Hybrid+Reranker P95 (ms) |",
        "|---:|---:|---:|---:|---:|",
    ]
    for item in report.get("scale_results", []):
        if item.get("status") != "success":
            lines.append(f"| {item.get('chunk_count')} | 失败 | 失败 | 失败 | 失败 |")
            continue
        cells = []
        for strategy in STRATEGIES:
            metrics = item.get("experiments", {}).get(strategy, {}).get("metrics", {})
            p95 = metrics.get("latency", {}).get("p95_ms")
            cells.append(f"{p95:.3f}" if isinstance(p95, (int, float)) else "—")
        lines.append(f"| {item['chunk_count']} | " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "## 2. BM25 冷热缓存",
        "",
        "| Chunk 数 | 冷启动耗时 (ms) | 冷启动返回数 | 热缓存 P95 (ms) |",
        "|---:|---:|---:|---:|",
    ])
    for item in report.get("scale_results", []):
        if item.get("status") != "success":
            continue
        cold = item.get("bm25_cache", {}).get("cold", {})
        hot = item.get("bm25_cache", {}).get("hot", {})
        lines.append(
            f"| {item['chunk_count']} | {cold.get('latency_ms', '—')} | "
            f"{cold.get('result_count', '—')} | "
            f"{hot.get('p95_ms', '—') if isinstance(hot, dict) else '—'} |"
        )

    lines.extend([
        "",
        "## 3. Reranker 候选规模",
        "",
        "| Chunk 数 | Candidate-K | 平均精排输入数 | Reranker 初始化 (ms) |",
        "|---:|---:|---:|---:|",
    ])
    for item in report.get("scale_results", []):
        if item.get("status") != "success":
            continue
        metrics = item.get("experiments", {}).get(
            "hybrid_reranker", {}
        ).get("metrics", {})
        lines.append(
            f"| {item['chunk_count']} | {item.get('candidate_k')} | "
            f"{metrics.get('mean_reranker_input_count', '—')} | "
            f"{item.get('reranker', {}).get('initialization_ms', '—')} |"
        )

    lines.extend([
        "",
        "## 4. 口径说明",
        "",
        "- Embedding 索引构建耗时单独记录，不计入在线 Query 检索延迟。",
        "- BM25 冷启动包含索引构建和首次查询；正式样本反映缓存命中后的查询。",
        "- Candidate-K 沿用线上策略：`max(top_k * 3, 10)`。",
        "- 测试数据位于临时 SQLite 与独立 Chroma collection。",
        "- HTTP/API 开销和外部数据库网络延迟不在本次组件级基准范围内。",
        "",
    ])
    return "\n".join(lines)


def save_reports(report: dict[str, Any], output_dir: str | Path) -> tuple[Path, Path, Path]:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_utc")
    stem = f"scale_benchmark_{timestamp}"
    json_path = directory / f"{stem}.json"
    csv_path = directory / f"{stem}.csv"
    md_path = directory / f"{stem}.md"

    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    md_path.write_text(render_markdown_report(report), encoding="utf-8")

    fields = [
        "chunk_count", "strategy", "strategy_name", "status",
        "requested_samples", "successful_samples", "failed_samples",
        "error_rate", "mean_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms",
        "embedding_p95_ms", "dense_p95_ms", "document_mapping_p95_ms",
        "bm25_p95_ms", "rrf_p95_ms", "reranker_p95_ms",
        "mean_candidate_count", "mean_reranker_input_count",
        "mean_result_count", "error",
    ]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for scale in report.get("scale_results", []):
            if scale.get("status") != "success":
                writer.writerow({
                    "chunk_count": scale.get("chunk_count"),
                    "status": "failed",
                    "error": scale.get("error", ""),
                })
                continue
            for strategy, experiment in scale.get("experiments", {}).items():
                metrics = experiment.get("metrics", {})
                latency = metrics.get("latency", {})
                stages = metrics.get("stage_latency", {})
                writer.writerow({
                    "chunk_count": scale["chunk_count"],
                    "strategy": strategy,
                    "strategy_name": experiment.get("name"),
                    "status": "success" if metrics.get("successful_samples", 0) else "failed",
                    "requested_samples": metrics.get("requested_samples"),
                    "successful_samples": metrics.get("successful_samples"),
                    "failed_samples": metrics.get("failed_samples"),
                    "error_rate": metrics.get("error_rate"),
                    "mean_ms": latency.get("mean_ms"),
                    "p50_ms": latency.get("p50_ms"),
                    "p95_ms": latency.get("p95_ms"),
                    "p99_ms": latency.get("p99_ms"),
                    "max_ms": latency.get("max_ms"),
                    "embedding_p95_ms": stages.get("embedding_ms", {}).get("p95_ms"),
                    "dense_p95_ms": stages.get("dense_ms", {}).get("p95_ms"),
                    "document_mapping_p95_ms": stages.get("document_mapping_ms", {}).get("p95_ms"),
                    "bm25_p95_ms": stages.get("bm25_ms", {}).get("p95_ms"),
                    "rrf_p95_ms": stages.get("rrf_ms", {}).get("p95_ms"),
                    "reranker_p95_ms": stages.get("reranker_ms", {}).get("p95_ms"),
                    "mean_candidate_count": metrics.get("mean_candidate_count"),
                    "mean_reranker_input_count": metrics.get("mean_reranker_input_count"),
                    "mean_result_count": metrics.get("mean_result_count"),
                    "error": "; ".join(metrics.get("errors", [])),
                })
    return json_path, csv_path, md_path


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="EnterpriseRAG production-component scale benchmark"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="run the benchmark")
    run_parser.add_argument("--scales", type=parse_int_list, default=DEFAULT_SCALES)
    run_parser.add_argument("--strategies", type=parse_strategy_list, default=STRATEGIES)
    run_parser.add_argument("--warmup", type=int, default=1)
    run_parser.add_argument("--repeat", type=int, default=3)
    run_parser.add_argument("--top-k", type=int, default=5)
    run_parser.add_argument("--min-similarity", type=float, default=0.0)
    run_parser.add_argument("--embedding-batch-size", type=int, default=32)
    run_parser.add_argument("--seed", type=int, default=20261216)
    run_parser.add_argument("--keep-workspace", action="store_true")
    run_parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)

    args = parser.parse_args()
    if args.command == "run":
        report = run_benchmark(
            scales=args.scales,
            strategies=args.strategies,
            warmup=args.warmup,
            repeat=args.repeat,
            top_k=args.top_k,
            min_similarity=args.min_similarity,
            embedding_batch_size=args.embedding_batch_size,
            seed=args.seed,
            keep_workspace=args.keep_workspace,
        )
        paths = save_reports(report, args.output_dir)
        print("\n========== REPORTS SAVED ==========")
        print("JSON:", paths[0])
        print("CSV:", paths[1])
        print("Markdown:", paths[2])


if __name__ == "__main__":
    _main()
