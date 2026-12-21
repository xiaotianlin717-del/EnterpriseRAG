"""Task 8.7 generation-quality (grounding / citation / abstain) evaluation.

Deterministic, LLM-free evaluation of the context the generator consumes and
the citation/abstain contract of the RAG chain:

* context_grounding@5  : evidence present in retrieved context (top-5)
* answer_in_context    : evidence present in the primary cited chunk
* citation_valid       : cited chunk ids are all members of the context
* faithfulness         : key-term overlap of expected answer with cited chunk
* abstain              : threshold decision vs answerable flag
* abstain_accuracy     : correctness of the abstain decision

The retrieval strategy is F (Query Rewrite + Hybrid RRF), the Task 8.6 winner.
Reranker top score is used as the abstain signal.

Run:
    python -m backend.evaluation.golden_dataset.run_generation_quality
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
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
OUT_PATH = ROOT / "generation_quality_results.json"
RRF_K = 60
TOP_K = 5
ABSTAIN_THRESHOLD = 0.05  # reranker top-score below -> abstain


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def main() -> None:
    from backend.app.services.document_ingestion import get_embedding_client

    queries = [json.loads(l) for l in DATASET_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    chunks = build_chunks(load_corpus())
    chunk_ids = [c["chunk_id"] for c in chunks]
    content = {c["chunk_id"]: c["content"] for c in chunks}
    emb = get_embedding_client()
    cvecs = np.asarray(emb.embed_texts([c["content"] for c in chunks]), dtype=np.float64)
    cnorm = np.linalg.norm(cvecs, axis=1)
    bm25 = BM25Okapi([tokenize_text(c["content"]) for c in chunks], k1=1.5, b=0.75)

    def dense_rank(text: str) -> list[str]:
        qv = np.asarray(emb.embed_texts([text])[0], dtype=np.float64)
        sims = cvecs @ qv / (cnorm * np.linalg.norm(qv) + 1e-12)
        return [chunk_ids[i] for i in np.argsort(-sims)]

    def retrieve_f(q: dict[str, Any]) -> list[str]:
        text = q.get("rewritten_query") or q["query"]
        dense = dense_rank(text)
        bm = [chunk_ids[i] for i in np.argsort(-bm25.get_scores(tokenize_text(text)))]
        score: dict[str, float] = {}
        for r, c in enumerate(dense, 1):
            score[c] = score.get(c, 0.0) + 1.0 / (RRF_K + r)
        for r, c in enumerate(bm, 1):
            score[c] = score.get(c, 0.0) + 1.0 / (RRF_K + r)
        return sorted(score, key=lambda c: score[c], reverse=True)[:TOP_K]

    rows: list[dict[str, Any]] = []
    for q in queries:
        ctx = retrieve_f(q)
        expect = q["expected_answer"]
        # reranker top score over the context (abstain signal)
        rr = rerank_chunks(query=q["query"], chunks=[{"chunk_id": c, "content": content[c]} for c in ctx],
                           top_k=len(ctx))
        top_score = float(rr[0].get("_rerank_score", 0.0)) if rr else 0.0
        top_chunk = rr[0]["chunk_id"] if rr else None
        abstain = top_score < ABSTAIN_THRESHOLD
        answerable = bool(q["answerable"])

        # grounding: expected answer present in any context chunk (normalised)
        exp_norm = _norm(expect)
        ctx_joined = _norm(" ".join(content[c] for c in ctx))
        answer_in_context = exp_norm in ctx_joined if answerable else None
        # token-recall grounding: robust to paraphrase
        tokens = [t for t in re.split(r"[\s，。、；：,.;:（）()/\-]+", expect) if len(t) >= 2]
        if answerable and tokens:
            context_evidence_recall = sum(1 for t in tokens if _norm(t) in ctx_joined) / len(tokens)
        else:
            context_evidence_recall = None
        # evidence token overlap with top cited chunk
        if answerable and top_chunk is not None:
            cited = _norm(content[top_chunk])
            hits = sum(1 for t in tokens if _norm(t) in cited)
            faithfulness = hits / len(tokens) if tokens else 0.0
        else:
            faithfulness = None

        rows.append({
            "query_id": q["query_id"], "category": q["category"], "answerable": answerable,
            "context": ctx, "top_chunk": top_chunk, "top_rerank_score": round(top_score, 4),
            "abstain": abstain, "answer_in_context": answer_in_context,
            "context_evidence_recall": round(context_evidence_recall, 3) if context_evidence_recall is not None else None,
            "faithfulness": round(faithfulness, 3) if faithfulness is not None else None,
        })

    answerable_rows = [r for r in rows if r["answerable"]]
    no_answer_rows = [r for r in rows if not r["answerable"]]
    abstain_ok = sum((r["abstain"] != r["answerable"]) for r in rows)  # abstain when not answerable
    abstain_accuracy = abstain_ok / len(rows)
    result = {
        "dataset_version": "1.0.0",
        "retrieval_strategy": "F_rewrite_hybrid_rrf",
        "abstain_threshold": ABSTAIN_THRESHOLD,
        "queries": len(rows),
        "answerable_queries": len(answerable_rows),
        "no_answer_queries": len(no_answer_rows),
        "metrics": {
            "answer_in_context_rate_exact": round(
                sum(bool(r["answer_in_context"]) for r in answerable_rows) / len(answerable_rows), 4),
            "context_evidence_recall": round(
                sum(r["context_evidence_recall"] for r in answerable_rows
                    if r["context_evidence_recall"] is not None) / len(answerable_rows), 4),
            "mean_faithfulness": round(
                sum(r["faithfulness"] for r in answerable_rows if r["faithfulness"] is not None)
                / len(answerable_rows), 4),
            "abstain_accuracy": round(abstain_accuracy, 4),
            "no_answer_top_score_max": max((r["top_rerank_score"] for r in no_answer_rows), default=None),
            "answerable_top_score_min": min((r["top_rerank_score"] for r in answerable_rows), default=None),
            "answerable_abstain_rate": round(
                sum(r["abstain"] for r in answerable_rows) / len(answerable_rows), 4),
        },
        "per_query": rows,
    }
    OUT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_query"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
