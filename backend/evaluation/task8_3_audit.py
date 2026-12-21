"""Audit a Task 8.3 stability result directory.

Validates trial/request counts, aggregate latency/throughput, resource peaks,
and GPU counter sampling quality from the persisted raw artifacts.

Usage:
    python -m backend.evaluation.task8_3_audit <result_dir>
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def audit(directory: Path) -> dict[str, Any]:
    raw = _load(directory / "raw_results.json")
    summary = _load(directory / "summary.json")
    identity = _load(directory / "gpu_identity.json")

    trials = raw if isinstance(raw, list) else []

    trials_count = len(trials)
    rounds = sorted({t.get("round") for t in trials})
    batches = sorted({t.get("batch_size") for t in trials})

    hr_rows: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    for trial in trials:
        for row in trial.get("rows", []):
            all_rows.append(row)
            if row.get("strategy") == "hybrid_reranker":
                hr_rows.append(row)

    hr_requests = sum(int(r.get("requests", 0)) for r in hr_rows)
    hr_failed = sum(int(r.get("failed", 0)) for r in hr_rows)
    all_requests = sum(int(r.get("requests", 0)) for r in all_rows)
    all_failed = sum(int(r.get("failed", -0)) for r in all_rows)

    # Per (batch, concurrency) aggregates recomputed from raw rows.
    aggregates: list[dict[str, Any]] = []
    for batch in batches:
        for concurrency in (1, 5, 10, 20):
            selected = [
                r for r in hr_rows
                if r.get("batch_size") == batch and r.get("concurrency") == concurrency
            ]
            if not selected:
                continue
            entry: dict[str, Any] = {
                "batch_size": batch,
                "concurrency": concurrency,
                "rounds": len(selected),
                "requests": sum(int(r["requests"]) for r in selected),
                "failed": sum(int(r["failed"]) for r in selected),
            }
            for field in ("mean_ms", "p50_ms", "p95_ms", "p99_ms", "throughput_rps"):
                values = [float(r[field]) for r in selected]
                entry[f"{field}_mean"] = round(statistics.mean(values), 3)
                entry[f"{field}_stdev"] = (
                    round(statistics.stdev(values), 3) if len(values) > 1 else None
                )
            aggregates.append(entry)

    # Resource peaks and GPU sampling quality from trials.
    resource_keys = (
        "sample_count",
        "system_cpu_pct_peak",
        "process_tree_rss_mib_peak",
        "process_tree_cpu_pct_peak",
        "gpu_engine_adapter_max_pct_peak",
        "gpu_engine_process_max_pct_peak",
        "gpu_adapter_shared_mib_peak",
        "gpu_adapter_dedicated_mib_peak",
        "gpu_process_shared_mib_peak",
        "gpu_process_dedicated_mib_peak",
        "gpu_process_local_mib_peak",
        "gpu_counter_query_ms_peak",
        "gpu_counter_query_ms_mean",
        "sample_collection_ms_peak",
        "sample_collection_ms_mean",
    )
    peaks: dict[str, Any] = {}
    for key in resource_keys:
        values = [
            float(t["resources"][key])
            for t in trials
            if isinstance(t.get("resources", {}).get(key), (int, float))
        ]
        if values:
            peaks[key] = max(values)

    total_samples = sum(int(t["resources"].get("sample_count", 0)) for t in trials)
    ok_samples = sum(int(t["resources"].get("gpu_counter_success_count", 0)) for t in trials)
    error_samples = sum(int(t["resources"].get("gpu_counter_error_count", 0)) for t in trials)

    error_positions: list[dict[str, Any]] = []
    for trial in trials:
        res_path = directory / f"batch_{trial['batch_size']}_round_{trial['round']}_resources.json"
        if not res_path.exists():
            continue
        samples = _load(res_path)
        if not isinstance(samples, list):
            continue
        error_idx = [i for i, s in enumerate(samples) if s.get("gpu_counter_status") == "error"]
        if error_idx:
            error_positions.append({
                "batch_size": trial["batch_size"],
                "round": trial["round"],
                "sample_count": len(samples),
                "error_indexes": error_idx,
                "is_last_sample": all(i == len(samples) - 1 for i in error_idx),
            })

    return {
        "directory": str(directory),
        "gpu_identity": identity,
        "trials_count": trials_count,
        "rounds": rounds,
        "batches": batches,
        "hybrid_reranker_requests": hr_requests,
        "hybrid_reranker_failed": hr_failed,
        "all_strategy_requests": all_requests,
        "all_strategy_failed": all_failed,
        "aggregates": aggregates,
        "summary_matches_raw": _summary_matches(summary, aggregates),
        "resource_peaks": peaks,
        "gpu_monitoring": {
            "total_samples": total_samples,
            "ok_samples": ok_samples,
            "error_samples": error_samples,
            "success_rate": round(ok_samples / total_samples, 4) if total_samples else None,
            "error_trials": error_positions,
        },
    }


def _summary_matches(summary: list[dict[str, Any]], aggregates: list[dict[str, Any]]) -> bool:
    index = {
        (s.get("batch_size"), s.get("concurrency")): s for s in summary
    }
    for agg in aggregates:
        ref = index.get((agg["batch_size"], agg["concurrency"]))
        if ref is None:
            return False
        for key in ("requests", "failed", "p95_ms_mean", "p99_ms_mean", "throughput_rps_mean"):
            if ref.get(key) is None or agg.get(key) is None:
                if ref.get(key) != agg.get(key):
                    return False
                continue
            if abs(float(ref[key]) - float(agg[key])) > 0.01:
                return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    result = audit(args.directory)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
