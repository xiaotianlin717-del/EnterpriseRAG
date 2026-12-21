import json
import os

from pathlib import Path
from backend.evaluation import scale_benchmark as sb

os.environ.pop("ENTERPRISERAG_SCALE_RESUME", None)

print("=== ENTERPRISERAG FULL GPU BENCHMARK ===")

report = sb.run_benchmark(
    scales=[1000],
    strategies=[
        "dense",
        "bm25",
        "hybrid",
        "hybrid_reranker",
    ],
    warmup=2,
    repeat=5,
    top_k=5,
    min_similarity=0.0,
    embedding_batch_size=16,
    seed=20261216,
    keep_workspace=False,
)

report["config"]["embedding_backend"] = "openvino"
report["config"]["embedding_device"] = "GPU"
report["config"]["embedding_precision"] = "f32"
report["config"]["reranker_backend"] = "openvino"
report["config"]["reranker_device"] = "GPU"
report["config"]["reranker_precision"] = "f32"

paths = sb.save_reports(
    report,
    sb.DEFAULT_OUTPUT_DIR,
)

scale = report["scale_results"][0]

if scale.get("status") != "success":
    raise RuntimeError(
        f"Benchmark failed: {scale.get('error')}"
    )

print("\n=== FINAL PERFORMANCE RESULTS ===")

print(
    "Index Build:",
    scale["embedding_index_build_ms"],
    "ms",
)

for strategy, experiment in scale["experiments"].items():

    metrics = experiment["metrics"]
    latency = metrics["latency"]
    stages = metrics["stage_latency"]

    print(f"\nStrategy: {strategy}")
    print("Mean:", latency["mean_ms"], "ms")
    print("P95:", latency["p95_ms"], "ms")
    print("Embedding:", stages["embedding_ms"]["mean_ms"], "ms")
    print("Reranker:", stages["reranker_ms"]["mean_ms"], "ms")
    print("Failures:", metrics["failed_samples"])

    if metrics["failed_samples"]:
        raise RuntimeError(
            f"{strategy} contains failed samples"
        )

print("\nFULL GPU BENCHMARK PASS")

for path in paths:
    print("Report:", path)
