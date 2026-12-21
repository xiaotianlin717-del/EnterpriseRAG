import argparse
import json
import statistics
import sys
import time

from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.app.reranker.openvino_backend import OpenVINOReranker

parser = argparse.ArgumentParser()

parser.add_argument(
    "--precision",
    choices=["auto", "f32"],
    required=True,
)

parser.add_argument("--file", required=True)

args = parser.parse_args()

reference_file = Path(args.file)

reference = json.loads(
    reference_file.read_text(encoding="utf-8")
)

start = time.perf_counter()

model = OpenVINOReranker(
    ROOT / "models/openvino/bge-reranker-v2-m3-fp32",
    device="GPU",
    precision_hint=(
        None if args.precision == "auto"
        else args.precision
    ),
)

init_ms = (time.perf_counter() - start) * 1000

properties = {}

for name in [
    "EXECUTION_DEVICES",
    "INFERENCE_PRECISION_HINT",
]:
    try:
        properties[name] = str(
            model.compiled_model.get_property(name)
        )
    except Exception:
        properties[name] = "unavailable"

results = []

for case in reference["cases"]:

    pairs = case["pairs"]
    expected = case["scores"]

    kwargs = {
        "batch_size": 4,
        "max_length": reference["max_length"],
        "query_max_length": reference["query_max_length"],
    }

    encoded = model.encode_pairs(
        pairs,
        max_length=reference["max_length"],
        query_max_length=reference["query_max_length"],
    )

    assert encoded == case["encoded"]

    model.compute_score(pairs, **kwargs)

    timings = []

    for _ in range(3):

        start = time.perf_counter()

        scores = model.compute_score(
            pairs,
            **kwargs,
        )

        timings.append(
            (time.perf_counter() - start) * 1000
        )

    old_rank = sorted(
        range(len(expected)),
        key=lambda i: expected[i],
        reverse=True,
    )

    new_rank = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True,
    )

    max_error = max(
        abs(a - b)
        for a, b in zip(expected, scores)
    )

    old_gap = (
        expected[old_rank[0]]
        - expected[old_rank[1]]
    )

    result = {
        "query": pairs[0][0],
        "precision": args.precision,
        "mean_ms": statistics.mean(timings),
        "median_ms": statistics.median(timings),
        "rank_same": old_rank == new_rank,
        "top1_same": old_rank[0] == new_rank[0],
        "top5_overlap": len(
            set(old_rank[:5]) & set(new_rank[:5])
        ) / 5,
        "max_score_error": max_error,
        "reference_top1": old_rank[0],
        "gpu_top1": new_rank[0],
        "reference_top1_score": expected[old_rank[0]],
        "reference_top2_score": expected[old_rank[1]],
        "reference_top1_gap": old_gap,
        "within_observed_error_bound": (
            old_gap <= 2 * max_error
        ),
        "reference_scores": expected,
        "gpu_scores": scores,
    }

    results.append(result)

    print(json.dumps(result, indent=2))

report = {
    "requested_precision": args.precision,
    "runtime_properties": properties,
    "initialization_ms": init_ms,
    "mean_ms": statistics.mean(
        r["mean_ms"] for r in results
    ),
    "top1_consistency": statistics.mean(
        r["top1_same"] for r in results
    ),
    "ranking_consistency": statistics.mean(
        r["rank_same"] for r in results
    ),
    "results": results,
}

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

output = reference_file.parent / (
    f"reranker_precision_{args.precision}_{timestamp}.json"
)

output.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print("\nSUMMARY")
print(json.dumps(report, indent=2))
print("Report:", output)
