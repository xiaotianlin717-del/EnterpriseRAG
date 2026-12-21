import json
import time
import math
import torch
from datetime import datetime

from pathlib import Path
from backend.app.reranker.client import get_reranker_client
from backend.evaluation.scale_benchmark import (
    build_synthetic_texts,
    summarize_latency,
)

ROOT = Path.cwd()

client = get_reranker_client()

documents = build_synthetic_texts(
    chunk_count=15,
    seed=20261216,
)

queries = [
    "FastAPI SQLAlchemy 用户认证 API 路由",
    "BGE Reranker 候选文档相关性精排",
]

REPEATS = 2

def baseline(query):
    return client.compute_scores(query, documents)

def optimized(query):
    pairs = [[query, doc] for doc in documents]

    scores = client.model.compute_score(
        pairs,
        batch_size=client.batch_size,
        max_length=client.max_length,
        normalize=True,
    )

    if isinstance(scores, (int, float)):
        scores = [scores]

    scores = [float(s) for s in scores]

    if len(scores) != len(documents):
        raise RuntimeError("Invalid score count")

    if not all(math.isfinite(s) for s in scores):
        raise RuntimeError("Invalid scores")

    return scores

def ranking(scores):
    return sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True,
    )

def timed_run(function, query):
    start = time.perf_counter()
    scores = function(query)
    elapsed = (time.perf_counter() - start) * 1000

    if len(scores) != len(documents):
        raise RuntimeError("Invalid score count")

    if not all(math.isfinite(s) for s in scores):
        raise RuntimeError("Invalid scores")

    return elapsed, scores

print("=" * 60)
print("EnterpriseRAG Reranker Batch Benchmark")
print("=" * 60)

config = {
    "device": client.device,
    "cpu_threads": torch.get_num_threads(),
    "batch_size": client.batch_size,
    "max_length": client.max_length,
    "candidate_count": len(documents),
    "torch_version": torch.__version__,
    "query_count": len(queries),
    "repeat": REPEATS,
    "warmup_per_method_per_query": 1,
}

print(json.dumps(config, indent=2))

baseline_times = []
optimized_times = []
comparisons = []

for query in queries:
    print("\nQuery:", query)

    print("Warming up...")
    baseline(query)
    optimized(query)

    for i in range(REPEATS):

        # Alternate execution order
        # to reduce systematic timing bias.
        if i % 2 == 0:
            old_ms, old_scores = timed_run(baseline, query)
            new_ms, new_scores = timed_run(optimized, query)
        else:
            new_ms, new_scores = timed_run(optimized, query)
            old_ms, old_scores = timed_run(baseline, query)

        baseline_times.append(old_ms)
        optimized_times.append(new_ms)

        old_order = ranking(old_scores)
        new_order = ranking(new_scores)

        comparison = {
            "query": query,
            "repeat": i + 1,
            "baseline_ms": old_ms,
            "optimized_ms": new_ms,
            "ranking_same": old_order == new_order,
            "top1_same": old_order[0] == new_order[0],
            "top5_overlap": len(
                set(old_order[:5]) & set(new_order[:5])
            ) / 5,
            "max_score_error": max(
                abs(a - b)
                for a, b in zip(old_scores, new_scores)
            ),
        }

        comparisons.append(comparison)

        print(
            json.dumps(
                comparison,
                ensure_ascii=False,
            )
        )

old_stats = summarize_latency(baseline_times)
new_stats = summarize_latency(optimized_times)

report = {
    "config": config,
    "baseline": old_stats,
    "optimized": new_stats,
    "speedup": (
        old_stats["mean_ms"] /
        new_stats["mean_ms"]
    ),
    "ranking_consistency": (
        sum(c["ranking_same"] for c in comparisons)
        / len(comparisons)
    ),
    "comparisons": comparisons,
}

out = ROOT / "backend/evaluation/performance_results"
out.mkdir(parents=True, exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

report_path = out / f"reranker_batch_comparison_{timestamp}.json"

report_path.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print("\n" + "=" * 60)
print(json.dumps(report, ensure_ascii=False, indent=2))
print("\nReport:", report_path)

