"""Task 8.6 retrieval-quality experiment harness on the Golden Dataset.

Strategies:
    A dense                       B bm25
    C hybrid_weighted             D hybrid_rrf (RRF k=60)
    E hybrid_rrf_rerank           F rewrite_hybrid_rrf
    G rewrite_hybrid_rrf_rerank

Every strategy is timed with its full per-query online pipeline (query
embedding, BM25 scoring, fusion, reranker) so latencies are directly
comparable. Only the offline chunk index (chunk embeddings / BM25 corpus) is
precomputed once, matching production behaviour.

Run:
    python -m backend.evaluation.golden_dataset.run_retrieval_experiment
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("BGE_M3_BACKEND", "openvino")
os.environ.setdefault("BGE_M3_OV_DEVICE", "GPU")
os.environ.setdefault("BGE_M3_OV_MODEL_PATH", "models/openvino/bge-m3-dense-fp32/openvino_model.xml")
os.environ.setdefault("BGE_RERANKER_BACKEND", "openvino")
os.environ.setdefault("BGE_RERANKER_OV_DEVICE", "GPU")
os.environ.setdefault("BGE_RERANKER_OV_PRECISION", "f32")
os.environ.setdefault("BGE_RERANKER_BATCH_SIZE", "16")
os.environ.setdefault("BGE_RERANKER_MAX_LENGTH", "128")
os.environ.setdefault("BGE_RERANKER_OV_MAX_CONCURRENT_REQUESTS", "1")

import numpy as np
from rank_bm25 import BM25Okapi

from backend.evaluation.golden_dataset.build_dataset import build_chunks, load_corpus
from backend.app.services.bm25_retrieval import tokenize_text
from backend.app.services.rerank_service import rerank_chunks

ROOT = Path(__file__).resolve().parent
DATASET_PATH = ROOT / "golden_dataset.jsonl"
OUT_PATH = ROOT / "retrieval_experiment_results.json"
RRF_K = 60
TOP_K = 5
CANDIDATE_K = 10
KS = (1, 3, 5)


def load_queries() -> list[dict[str, Any]]:
    return [json.loads(l) for l in DATASET_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]


def _metrics(ranked: list[str], grades: dict[str, int], k: int) -> dict[str, float]:
    positive = {cid: g for cid, g in grades.items() if g > 0}
    if not positive:
        return {}
    top = [c for c in ranked if c][:k]
    hits = len(set(top) & set(positive))
    recall = hits / len(positive)
    mrr = 0.0
    for rank, cid in enumerate(top, 1):
        if cid in positive:
            mrr = 1.0 / rank
            break
    dcg, seen = 0.0, set()
    for rank, cid in enumerate(top, 1):
        g = positive.get(cid, 0)
        if g > 0 and cid not in seen:
            dcg += (2 ** g - 1) / math.log2(rank + 1)
            seen.add(cid)
    ideal = sorted(positive.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(r + 1) for r, g in enumerate(ideal, 1))
    return {"recall": recall, "mrr": mrr, "ndcg": dcg / idcg if idcg else 0.0,
            "hit": 1.0 if hits else 0.0}


def main() -> None:
    from backend.app.services.document_ingestion import get_embedding_client

    queries = load_queries()
    chunks = build_chunks(load_corpus())
    chunk_ids = [c["chunk_id"] for c in chunks]
    content_by_id = {c["chunk_id"]: c["content"] for c in chunks}
    chunk_vecs = np.asarray(
        get_embedding_client().embed_texts([c["content"] for c in chunks]), dtype=np.float64
    )
    chunk_norms = np.linalg.norm(chunk_vecs, axis=1)
    bm25 = BM25Okapi([tokenize_text(c["content"]) for c in chunks], k1=1.5, b=0.75)

    scored = [q for q in queries if any(g > 0 for g in q["relevant_chunk_grades"].values())]
    no_answer = [q for q in queries if q["category"] == "no_answer"]

    def _dense_rank(text: str) -> list[str]:
        qv = np.asarray(get_embedding_client().embed_texts([text])[0], dtype=np.float64)
        sims = chunk_vecs @ qv / (chunk_norms * np.linalg.norm(qv) + 1e-12)
        return [chunk_ids[i] for i in np.argsort(-sims)]

    def _dense_scores(text: str) -> np.ndarray:
        qv = np.asarray(get_embedding_client().embed_texts([text])[0], dtype=np.float64)
        return chunk_vecs @ qv / (chunk_norms * np.linalg.norm(qv) + 1e-12)

    def _bm25_scores(text: str) -> np.ndarray:
        return np.asarray(bm25.get_scores(tokenize_text(text)), dtype=np.float64)

    def _rank(scores: np.ndarray) -> list[str]:
        return [chunk_ids[i] for i in np.argsort(-scores)]

    def _rrf(dense_rank: list[str], bm25_rank: list[str]) -> list[str]:
        score: dict[str, float] = {}
        for r, cid in enumerate(dense_rank, 1):
            score[cid] = score.get(cid, 0.0) + 1.0 / (RRF_K + r)
        for r, cid in enumerate(bm25_rank, 1):
            score[cid] = score.get(cid, 0.0) + 1.0 / (RRF_K + r)
        return sorted(score, key=lambda c: score[c], reverse=True)

    def _rerank(text: str, base_rank: list[str]) -> list[str]:
        cand = [{"chunk_id": c, "content": content_by_id[c]} for c in base_rank[:CANDIDATE_K]]
        out = rerank_chunks(query=text, chunks=cand, top_k=len(cand))
        return [item["chunk_id"] for item in out]

    # Fresh, self-contained per-query strategies.
    def s_dense(q):
        return _dense_rank(q["query"])

    def s_bm25(q):
        return _rank(_bm25_scores(q["query"]))

    def s_hybrid_weighted(q):
        ds, bs = _dense_scores(q["query"]), _bm25_scores(q["query"])
        dn = (ds - ds.min()) / (ds.max() - ds.min() + 1e-12)
        bn = (bs - bs.min()) / (bs.max() - bs.min() + 1e-12)
        return _rank(0.5 * dn + 0.5 * bn)

    def s_hybrid_rrf(q):
        return _rrf(_rank(_dense_scores(q["query"])), _rank(_bm25_scores(q["query"])))

    def s_hybrid_rerank(q):
        return _rerank(q["query"], _rrf(_rank(_dense_scores(q["query"])), _rank(_bm25_scores(q["query"]))))

    def s_rewrite_rrf(q):
        text = q.get("rewritten_query") or q["query"]
        return _rrf(_rank(_dense_scores(text)), _rank(_bm25_scores(text)))

    def s_rewrite_rerank(q):
        text = q.get("rewritten_query") or q["query"]
        base = _rrf(_rank(_dense_scores(text)), _rank(_bm25_scores(text)))
        return _rerank(text, base)

    strategies = {
        "A_dense": s_dense,
        "B_bm25": s_bm25,
        "C_hybrid_weighted": s_hybrid_weighted,
        "D_hybrid_rrf": s_hybrid_rrf,
        "E_hybrid_rrf_rerank": s_hybrid_rerank,
        "F_rewrite_hybrid_rrf": s_rewrite_rrf,
        "G_rewrite_hybrid_rrf_rerank": s_rewrite_rerank,
    }

    # Warm up model loading / kernels before any timed run.
    s_rewrite_rerank(scored[0])

    results: dict[str, Any] = {
        "dataset_version": "1.0.0",
        "chunk_count": len(chunks), "query_count": len(queries), "scored_query_count": len(scored),
        "top_k": TOP_K, "candidate_k": CANDIDATE_K, "rrf_k": RRF_K, "strategies": {},
    }

    for name, fn in strategies.items():
        rows, lat = [], []
        for q in scored:
            t = time.perf_counter()
            ranked = fn(q)
            lat.append((time.perf_counter() - t) * 1000)
            m = {}
            for k in KS:
                for key, val in _metrics(ranked, q["relevant_chunk_grades"], k).items():
                    m[f"{key}@{k}"] = val
            rows.append(m)
        agg = {key: round(sum(r[key] for r in rows) / len(rows), 4) for key in rows[0]}
        lat_s = sorted(lat)
        p95 = lat_s[min(len(lat_s) - 1, math.ceil(0.95 * len(lat_s)) - 1)]
        total_s = sum(lat) / 1000.0
        results["strategies"][name] = {
            "metrics": agg,
            "latency_ms": {"mean": round(sum(lat) / len(lat), 3),
                           "p50": round(lat_s[len(lat_s) // 2], 3), "p95": round(p95, 3)},
            "rps": round(len(scored) / total_s, 3) if total_s else None,
        }

    # No-answer handling: top reranker score for unanswerable questions.
    diag = []
    for q in no_answer:
        base = _rrf(_rank(_dense_scores(q["query"])), _rank(_bm25_scores(q["query"])))
        cand = [{"chunk_id": c, "content": content_by_id[c]} for c in base[:CANDIDATE_K]]
        rr = rerank_chunks(query=q["query"], chunks=cand, top_k=3)
        diag.append({"query_id": q["query_id"],
                     "top_rerank_score": round(float(rr[0].get("_rerank_score", 0.0)), 4),
                     "top_chunk": rr[0]["chunk_id"]})
    results["no_answer_diagnostics"] = diag

    OUT_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"chunks={len(chunks)} queries={len(queries)} scored={len(scored)}")
    print(f"{'strategy':<30}{'R@5':>7}{'MRR@5':>8}{'NDCG@5':>8}{'Hit@5':>8}{'P50ms':>9}{'P95ms':>9}{'RPS':>8}")
    for name, d in results["strategies"].items():
        m, lt = d["metrics"], d["latency_ms"]
        print(f"{name:<30}{m['recall@5']:>7.3f}{m['mrr@5']:>8.3f}{m['ndcg@5']:>8.3f}{m['hit@5']:>8.3f}"
              f"{lt['p50']:>9.1f}{lt['p95']:>9.1f}{d['rps']:>8.2f}")
    print("no_answer:", diag)


if __name__ == "__main__":
    main()
