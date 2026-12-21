"""Run, aggregate, and export reproducible retrieval comparison experiments."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

from backend.evaluation.dataset import (
    DEFAULT_DATASET_PATH,
    assert_benchmark_ready,
    summarize_dataset,
)
from backend.evaluation.metrics import evaluate_dataset
from backend.evaluation.retrieval_adapters import (
    EXPERIMENT_METHODS,
    EXPERIMENT_NAMES,
    TIMING_KEYS,
    ExperimentMethod,
    RetrievalOutcome,
    candidate_k_for,
    run_retrieval_experiment,
)
from backend.evaluation.schemas import GoldenQuery


RetrievalAdapter = Callable[..., RetrievalOutcome]


def _percentile(values: Sequence[float], percentile: float) -> float:
    """Return nearest-rank percentile for a non-empty sequence."""
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return ordered[min(index, len(ordered) - 1)]


def summarize_timings(
    per_query: Sequence[dict[str, Any]],
) -> dict[str, dict[str, float]]:
    """Summarize mean, P50, P95, and max for each timing field."""
    summary: dict[str, dict[str, float]] = {}
    for key in TIMING_KEYS:
        values = [
            float(row.get("timings_ms", {}).get(key, 0.0))
            for row in per_query
        ]
        if not values:
            summary[key] = {"mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
            continue
        summary[key] = {
            "mean": mean(values),
            "p50": _percentile(values, 0.50),
            "p95": _percentile(values, 0.95),
            "max": max(values),
        }
    return summary


def run_experiments(
    queries: Sequence[GoldenQuery],
    *,
    db: Any,
    user_id: int,
    top_k: int = 5,
    adapter: RetrievalAdapter = run_retrieval_experiment,
    min_similarity: float = 0.0,
) -> dict[str, Any]:
    """Run A-E against the same ordered dataset and relevance annotations."""
    if not queries:
        raise ValueError("评估数据集为空")
    if isinstance(user_id, bool) or not isinstance(user_id, int):
        raise ValueError("user_id 必须为整数")
    candidate_k = candidate_k_for(top_k)

    experiment_results: dict[str, Any] = {}
    for method in EXPERIMENT_METHODS:
        outcomes: dict[str, RetrievalOutcome] = {}
        rankings: dict[str, list[str]] = {}

        for query in queries:
            outcome = adapter(
                db=db,
                user_id=user_id,
                query=query.query,
                method=method,
                top_k=top_k,
                rewritten_query=query.rewritten_query,
                min_similarity=min_similarity,
            )
            outcomes[query.query_id] = outcome
            rankings[query.query_id] = [
                str(item["chunk_id"])
                for item in outcome.results
                if isinstance(item, dict) and item.get("chunk_id") is not None
            ]

        evaluation = evaluate_dataset(queries, rankings)
        metric_per_query = {
            row["query_id"]: row for row in evaluation["per_query"]
        }

        per_query: list[dict[str, Any]] = []
        for query in queries:
            outcome = outcomes[query.query_id]
            metric_row = metric_per_query[query.query_id]
            per_query.append(
                {
                    **metric_row,
                    "query": query.query,
                    "rewritten_query": query.rewritten_query,
                    "query_used": outcome.query_used,
                    "rewrite_applied": outcome.rewrite_applied,
                    "timings_ms": {
                        key: float(outcome.timings_ms.get(key, 0.0))
                        for key in TIMING_KEYS
                    },
                }
            )

        experiment_results[method] = {
            "name": EXPERIMENT_NAMES[method],
            "candidate_k": candidate_k,
            "top_k": top_k,
            "metrics": evaluation["metrics"],
            "by_query_type": evaluation["by_query_type"],
            "latency": summarize_timings(per_query),
            "per_query": per_query,
            "rewrite_applied_count": sum(
                row["rewrite_applied"] for row in per_query
            ),
        }

    return {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "user_id": user_id,
        "dataset": summarize_dataset(queries),
        "experiment_config": {
            "top_k": top_k,
            "candidate_k": candidate_k,
            "min_similarity": min_similarity,
            "methods": list(EXPERIMENT_METHODS),
            "query_rewrite_source": "precomputed rewritten_query field",
            "metric_aggregation": (
                "macro average over queries with at least one positive relevance label"
            ),
        },
        "experiments": experiment_results,
    }


def save_experiment_results(
    results: dict[str, Any],
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Write full JSON results and a flattened per-query CSV."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / "results.json"
    csv_path = directory / "results.csv"

    json_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    metric_fields: list[str] = []
    for experiment in results["experiments"].values():
        for row in experiment["per_query"]:
            for key in row["metrics"]:
                if key not in metric_fields:
                    metric_fields.append(key)

    fieldnames = [
        "experiment",
        "experiment_name",
        "query_id",
        "query_type",
        "query",
        "query_used",
        "rewritten_query",
        "rewrite_applied",
        "answerable",
        "retrieved_chunk_ids",
        *metric_fields,
        *TIMING_KEYS,
    ]

    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for method, experiment in results["experiments"].items():
            for row in experiment["per_query"]:
                output_row: dict[str, Any] = {
                    "experiment": method,
                    "experiment_name": experiment["name"],
                    "query_id": row["query_id"],
                    "query_type": row["query_type"],
                    "query": row["query"],
                    "query_used": row["query_used"],
                    "rewritten_query": row["rewritten_query"] or "",
                    "rewrite_applied": row["rewrite_applied"],
                    "answerable": row["answerable"],
                    "retrieved_chunk_ids": json.dumps(
                        row["retrieved_chunk_ids"], ensure_ascii=False
                    ),
                }
                output_row.update(row["metrics"])
                output_row.update(row["timings_ms"])
                writer.writerow(output_row)

    return json_path, csv_path


def _main() -> None:
    """Run the real benchmark against the configured local database."""
    parser = argparse.ArgumentParser(
        description="EnterpriseRAG A-E retrieval comparison benchmark"
    )
    parser.add_argument("--user-id", type=int, required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-similarity", type=float, default=0.0)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
    )
    parser.add_argument("--min-queries", type=int, default=30)
    args = parser.parse_args()

    # Benchmark CLI requires actual, human-verified source-document labels.
    queries = assert_benchmark_ready(
        args.dataset,
        min_queries=args.min_queries,
    )

    from backend.app.db.session import get_db

    db_generator = get_db()
    db = next(db_generator)
    try:
        results = run_experiments(
            queries,
            db=db,
            user_id=args.user_id,
            top_k=args.top_k,
            min_similarity=args.min_similarity,
        )
        json_path, csv_path = save_experiment_results(
            results,
            args.output_dir,
        )
    finally:
        db.close()
        db_generator.close()

    print(f"Queries: {results['dataset']['total_queries']}")
    print(f"JSON: {json_path}")
    print(f"CSV: {csv_path}")
    for method, experiment in results["experiments"].items():
        metrics = experiment["metrics"]
        latency = experiment["latency"]["total_ms"]
        print(
            f"{method:28s} "
            f"Recall@5={metrics.get('recall@5', float('nan')):.4f} "
            f"MRR@5={metrics.get('mrr@5', float('nan')):.4f} "
            f"NDCG@5={metrics.get('ndcg@5', float('nan')):.4f} "
            f"P95={latency['p95']:.2f}ms"
        )


if __name__ == "__main__":
    _main()
