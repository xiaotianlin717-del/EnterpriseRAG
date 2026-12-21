import json
import math
import statistics
import time
from pathlib import Path

from transformers import AutoTokenizer
from backend.app.reranker.client import get_reranker_client
from backend.evaluation.reranker_quality_eval import metrics

dataset_path = Path(
    "backend/evaluation/data/reranker_quality_50.json"
)

output_path = Path(
    "backend/evaluation/performance_results/"
    "reranker_quality_50_comparison.json"
)

cases = json.loads(dataset_path.read_text(encoding="utf-8"))

if len(cases) != 50:
    raise RuntimeError("Expected 50 quality cases")

reranker = get_reranker_client()

if reranker.backend != "openvino":
    raise RuntimeError("Expected OpenVINO backend")

original_tokenizer = reranker.model.tokenizer
original_batch = reranker.batch_size
original_length = reranker.max_length

model_path = "models/openvino/bge-reranker-v2-m3-fp32"

configs = [
    ("fast_128", True, 128),
    ("fast_256", True, 256),
    ("slow_128", False, 128),
    ("slow_256", False, 256),
]

results = {}

try:
    reranker.batch_size = 8

    for name, use_fast, max_length in configs:

        print(f"\n=== {name} ===", flush=True)

        reranker.model.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            local_files_only=True,
            use_fast=use_fast,
        )

        reranker.max_length = max_length

        rows = []

        # Warmup
        first = cases[0]
        reranker.compute_scores(
            first["query"],
            [item["text"] for item in first["docs"]],
        )

        for case in cases:

            docs = [item["text"] for item in case["docs"]]
            grades = [
                item["relevance"] for item in case["docs"]
            ]

            start = time.perf_counter()

            scores = reranker.compute_scores(
                case["query"],
                docs,
            )

            elapsed_ms = (time.perf_counter() - start) * 1000

            if len(scores) != len(docs):
                raise RuntimeError("Invalid score count")

            if any(not math.isfinite(float(s)) for s in scores):
                raise RuntimeError("Invalid score value")

            order = sorted(
                range(len(scores)),
                key=lambda i: (-float(scores[i]), i),
            )

            ranked_grades = [grades[i] for i in order]

            rows.append({
                "id": case["id"],
                "ranked_indices": order,
                "latency_ms": round(elapsed_ms, 3),
                **metrics(ranked_grades, grades),
            })

        summary = {
            "recall_at_5": statistics.mean(
                row["recall_at_5"] for row in rows
            ),
            "mrr_at_5": statistics.mean(
                row["mrr_at_5"] for row in rows
            ),
            "ndcg_at_5": statistics.mean(
                row["ndcg_at_5"] for row in rows
            ),
            "mean_latency_ms": statistics.mean(
                row["latency_ms"] for row in rows
            ),
        }

        results[name] = {
            "summary": summary,
            "queries": rows,
        }

        print(
            f"NDCG@5={summary['ndcg_at_5']:.4f} "
            f"MRR@5={summary['mrr_at_5']:.4f} "
            f"Latency={summary['mean_latency_ms']:.2f}ms",
            flush=True,
        )

finally:
    reranker.model.tokenizer = original_tokenizer
    reranker.batch_size = original_batch
    reranker.max_length = original_length

baseline = results["fast_256"]["queries"]

for name, data in results.items():
    same = sum(
        x["ranked_indices"] == y["ranked_indices"]
        for x, y in zip(baseline, data["queries"])
    )

    data["identical_rankings_vs_fast256"] = same

output = {
    "mode": "synthetic_labeled_quality_50",
    "case_count": len(cases),
    "external_llm_calls": 0,
    "results": results,
}

output_path.parent.mkdir(parents=True, exist_ok=True)

output_path.write_text(
    json.dumps(output, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print("\n=== FINAL COMPARISON ===")

for name, data in results.items():
    s = data["summary"]

    print(
        f"{name}: "
        f"NDCG={s['ndcg_at_5']:.4f} "
        f"MRR={s['mrr_at_5']:.4f} "
        f"Recall={s['recall_at_5']:.4f} "
        f"Latency={s['mean_latency_ms']:.2f}ms "
        f"SameRankings={data['identical_rankings_vs_fast256']}/50"
    )

print("\nReport:", output_path)
print("QUALITY 50 COMPARISON COMPLETE")
