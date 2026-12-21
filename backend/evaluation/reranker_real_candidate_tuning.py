import argparse
import json
import os
import sys
import time
import statistics

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

parser = argparse.ArgumentParser()
parser.add_argument(
    "mode", choices=["capture", "reference", "tune"]
)
parser.add_argument("--file", required=True)
args = parser.parse_args()

path = Path(args.file)
path.parent.mkdir(parents=True, exist_ok=True)

reference_path = path.with_name(
    path.stem + "_reference.json"
)

if args.mode == "capture":

    from backend.evaluation import scale_benchmark as sb

    resume = os.getenv("ENTERPRISERAG_SCALE_RESUME")

    if resume:
        workspace = Path(resume).resolve()

        if not workspace.is_dir():
            raise RuntimeError("Resume workspace missing")

        print("Reusing workspace:", workspace)
    else:
        print("Creating a fresh benchmark workspace")

    original_factory = sb._production_services
    captured = []

    def patched_factory():

        services = original_factory()
        original_fusion = services["rrf_fusion"]

        def capture_fusion(*args, **kwargs):

            results = original_fusion(*args, **kwargs)

            captured.append([
                {
                    "chunk_id": str(item["chunk_id"]),
                    "content": item["content"],
                }
                for item in results
            ])

            return results

        services["rrf_fusion"] = capture_fusion

        return services

    sb._production_services = patched_factory

    queries = list(sb.DEFAULT_QUERIES)

    try:

        result = sb.run_scale_benchmark(
            chunk_count=1000,
            strategies=["hybrid"],
            queries=queries,
            warmup=0,
            repeat=1,
            top_k=5,
            min_similarity=0.0,
            embedding_batch_size=32,
            seed=20261216,
            keep_workspace=True,
        )

    finally:
        sb._production_services = original_factory

    metrics = result["experiments"]["hybrid"]["metrics"]

    assert metrics["successful_samples"] == len(queries)
    assert len(captured) == len(queries)
    assert all(len(rows) == 15 for rows in captured)

    cases = [
        {
            "query": query,
            "candidates": rows,
        }
        for query, rows in zip(queries, captured)
    ]

    path.write_text(
        json.dumps(cases, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("CAPTURE SUCCESS")
    print("Queries:", len(cases))
    print("Candidates per query: 15")

elif args.mode == "reference":

    from backend.app.reranker.client import RerankerClient

    cases = json.loads(path.read_text(encoding="utf-8"))

    client = RerankerClient(
        backend="pytorch",
        device="cpu",
        batch_size=4,
        max_length=256,
    )

    for index, case in enumerate(cases):

        documents = [
            item["content"]
            for item in case["candidates"]
        ]

        case["reference_scores"] = client.compute_scores(
            case["query"],
            documents,
        )

        print(
            "Reference query",
            index + 1,
            "/",
            len(cases),
            flush=True,
        )

    reference_path.write_text(
        json.dumps(cases, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("PYTORCH REFERENCE SUCCESS")

else:

    from backend.app.reranker.client import RerankerClient
    from backend.evaluation.scale_benchmark import (
        summarize_latency,
    )

    cases = json.loads(
        reference_path.read_text(encoding="utf-8")
    )

    client = RerankerClient(
        backend="openvino",
        device="GPU",
        precision_hint="f32",
        batch_size=4,
        max_length=256,
    )

    results = []

    for batch_size in [2, 4, 8, 15]:

        client.batch_size = batch_size

        timings = []
        same_rank = []
        same_top1 = []
        top5_overlaps = []
        score_errors = []

        print(
            "\nTesting batch size:",
            batch_size,
            flush=True,
        )

        for case in cases:

            query = case["query"]

            documents = [
                item["content"]
                for item in case["candidates"]
            ]

            reference = case["reference_scores"]

            old_rank = sorted(
                range(len(reference)),
                key=lambda i: reference[i],
                reverse=True,
            )

            # Warmup
            client.compute_scores(query, documents)

            for _ in range(2):

                start = time.perf_counter()

                scores = client.compute_scores(
                    query, documents
                )

                timings.append(
                    (time.perf_counter() - start) * 1000
                )

                new_rank = sorted(
                    range(len(scores)),
                    key=lambda i: scores[i],
                    reverse=True,
                )

                same_rank.append(old_rank == new_rank)
                same_top1.append(old_rank[0] == new_rank[0])

                top5_overlaps.append(
                    len(
                        set(old_rank[:5])
                        & set(new_rank[:5])
                    ) / 5
                )

                score_errors.append(
                    max(
                        abs(a - b)
                        for a, b in zip(reference, scores)
                    )
                )

        result = {
            "batch_size": batch_size,
            "latency": summarize_latency(timings),
            "ranking_consistency": statistics.mean(
                same_rank
            ),
            "top1_consistency": statistics.mean(
                same_top1
            ),
            "top5_overlap": statistics.mean(
                top5_overlaps
            ),
            "max_score_error": max(score_errors),
        }

        results.append(result)

        print(json.dumps(result, indent=2), flush=True)

    output = path.with_name(
        path.stem + "_batch_tuning.json"
    )

    output.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("\nBATCH TUNING FINISHED")
    print("Report:", output)

