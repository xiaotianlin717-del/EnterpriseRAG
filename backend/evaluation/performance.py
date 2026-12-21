"""Service-level performance baseline for EnterpriseRAG retrieval.

The benchmark calls the production ``retrieve_chunks`` service directly.
It measures retrieval latency and BM25 cache behavior without including
HTTP server overhead, query rewriting, or LLM answer generation.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import platform
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from time import perf_counter
from typing import Sequence


def percentile(values: Sequence[float], quantile: float) -> float:
    """Return a nearest-rank percentile for values and quantile in [0, 1]."""
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile 必须位于 [0, 1]")
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return 0.0
    index = max(0, math.ceil(quantile * len(ordered)) - 1)
    return ordered[min(index, len(ordered) - 1)]


def summarize_latency(values: Sequence[float]) -> dict[str, float | int]:
    """Summarize latency samples in milliseconds."""
    samples = [float(value) for value in values]
    if not samples:
        return {
            "count": 0,
            "mean_ms": 0.0,
            "min_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "max_ms": 0.0,
        }
    return {
        "count": len(samples),
        "mean_ms": round(fmean(samples), 3),
        "min_ms": round(min(samples), 3),
        "p50_ms": round(percentile(samples, 0.50), 3),
        "p95_ms": round(percentile(samples, 0.95), 3),
        "p99_ms": round(percentile(samples, 0.99), 3),
        "max_ms": round(max(samples), 3),
    }


class ResourceMonitor:
    """Sample the benchmark process CPU and RSS memory during one test."""

    def __init__(self, interval_seconds: float = 0.2):
        try:
            import psutil
        except ImportError as exc:
            raise RuntimeError(
                "缺少 psutil，请执行：python -m pip install psutil"
            ) from exc

        self._psutil = psutil
        self._process = psutil.Process()
        self._interval = interval_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._cpu_samples: list[float] = []
        self._memory_samples: list[float] = []
        self._memory_start = 0.0
        self._memory_end = 0.0

    @staticmethod
    def _to_mb(value: int) -> float:
        return round(value / (1024 * 1024), 2)

    def _sample_loop(self) -> None:
        self._process.cpu_percent(interval=None)
        while not self._stop.wait(self._interval):
            try:
                self._cpu_samples.append(
                    float(self._process.cpu_percent(interval=None))
                )
                rss = self._process.memory_info().rss
                self._memory_samples.append(self._to_mb(rss))
            except self._psutil.Error:
                break

    def start(self) -> None:
        self._memory_start = self._to_mb(self._process.memory_info().rss)
        self._memory_samples.append(self._memory_start)
        self._thread = threading.Thread(
            target=self._sample_loop,
            name="enterpriserag-resource-monitor",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> dict[str, float]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self._interval * 4))

        try:
            self._memory_end = self._to_mb(self._process.memory_info().rss)
            self._memory_samples.append(self._memory_end)
        except self._psutil.Error:
            self._memory_end = self._memory_start

        return {
            "cpu_avg_percent": round(
                fmean(self._cpu_samples), 2
            ) if self._cpu_samples else 0.0,
            "cpu_peak_percent": round(
                max(self._cpu_samples), 2
            ) if self._cpu_samples else 0.0,
            "memory_start_mb": self._memory_start,
            "memory_peak_mb": round(
                max(self._memory_samples), 2
            ) if self._memory_samples else self._memory_end,
            "memory_end_mb": self._memory_end,
        }


def _retrieve_once(
    user_id: int,
    query: str,
    top_k: int,
    min_similarity: float,
) -> int:
    """Execute one production retrieval call with an isolated DB Session."""
    from backend.app.db.session import SessionLocal
    from backend.app.services.retrieval import retrieve_chunks

    db = SessionLocal()
    try:
        results = retrieve_chunks(
            db=db,
            user_id=user_id,
            query=query,
            top_k=top_k,
            min_similarity=min_similarity,
        )
        return len(results)
    finally:
        db.close()


def _timed_request(
    user_id: int,
    query: str,
    top_k: int,
    min_similarity: float,
) -> tuple[float, int | None, str | None]:
    start = perf_counter()
    try:
        result_count = _retrieve_once(
            user_id=user_id,
            query=query,
            top_k=top_k,
            min_similarity=min_similarity,
        )
        return (perf_counter() - start) * 1000, result_count, None
    except Exception as exc:
        return (perf_counter() - start) * 1000, None, type(exc).__name__


def run_load_test(
    *,
    user_id: int,
    queries: Sequence[str],
    concurrency: int,
    request_count: int,
    top_k: int = 5,
    min_similarity: float = 0.0,
) -> dict:
    """Run a fixed request count through a bounded thread pool."""
    if concurrency <= 0:
        raise ValueError("concurrency 必须大于 0")
    if request_count <= 0:
        raise ValueError("request_count 必须大于 0")
    if not queries:
        raise ValueError("queries 不能为空")

    monitor = ResourceMonitor()
    monitor.start()
    latencies: list[float] = []
    result_counts: list[int] = []
    error_types: dict[str, int] = {}

    wall_start = perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [
            executor.submit(
                _timed_request,
                user_id,
                queries[index % len(queries)],
                top_k,
                min_similarity,
            )
            for index in range(request_count)
        ]

        for future in as_completed(futures):
            elapsed_ms, result_count, error_type = future.result()
            latencies.append(elapsed_ms)
            if error_type is not None:
                error_types[error_type] = error_types.get(error_type, 0) + 1
            elif result_count is not None:
                result_counts.append(result_count)

    wall_time_ms = (perf_counter() - wall_start) * 1000
    resources = monitor.stop()

    completed = len(latencies)
    failed = sum(error_types.values())
    succeeded = completed - failed
    wall_seconds = wall_time_ms / 1000 if wall_time_ms > 0 else 0.0

    return {
        "concurrency": concurrency,
        "requested": request_count,
        "completed": completed,
        "succeeded": succeeded,
        "failed": failed,
        "error_rate": round(failed / completed, 4) if completed else 0.0,
        "error_types": error_types,
        "wall_time_ms": round(wall_time_ms, 3),
        "qps": round(completed / wall_seconds, 3) if wall_seconds else 0.0,
        "successful_qps": round(succeeded / wall_seconds, 3) if wall_seconds else 0.0,
        "latency": summarize_latency(latencies),
        "mean_results_per_success": round(
            fmean(result_counts), 3
        ) if result_counts else 0.0,
        "resources": resources,
    }


def benchmark_bm25_cache(
    *,
    user_id: int,
    query: str,
    top_k: int,
    hot_repeats: int,
) -> dict:
    """Measure one cold BM25 index build and repeated warm-cache queries."""
    from backend.app.db.session import SessionLocal
    from backend.app.services.bm25_retrieval import (
        clear_bm25_cache,
        get_bm25_cache_stats,
        retrieve_bm25_chunks,
    )

    def call_bm25() -> int:
        db = SessionLocal()
        try:
            results = retrieve_bm25_chunks(
                db=db,
                user_id=user_id,
                query=query,
                top_k=top_k,
            )
            return len(results)
        finally:
            db.close()

    clear_bm25_cache()

    cold_start = perf_counter()
    cold_result_count = call_bm25()
    cold_ms = (perf_counter() - cold_start) * 1000

    hot_latencies: list[float] = []
    hot_result_counts: list[int] = []
    for _ in range(hot_repeats):
        start = perf_counter()
        hot_result_counts.append(call_bm25())
        hot_latencies.append((perf_counter() - start) * 1000)

    return {
        "cold": {
            "latency_ms": round(cold_ms, 3),
            "result_count": cold_result_count,
        },
        "hot": {
            "latency": summarize_latency(hot_latencies),
            "mean_results": round(
                fmean(hot_result_counts), 3
            ) if hot_result_counts else 0.0,
        },
        "cache_stats_after_hot": get_bm25_cache_stats(),
    }


def run_benchmark(
    *,
    user_id: int,
    queries: Sequence[str],
    concurrency_levels: Sequence[int] = (1, 5, 10, 20),
    requests_per_level: int = 30,
    warmup_requests: int = 3,
    bm25_hot_repeats: int = 10,
    top_k: int = 5,
    min_similarity: float = 0.0,
) -> dict:
    """Warm model clients, measure BM25 cold/hot, then run concurrency levels."""
    if isinstance(user_id, bool) or not isinstance(user_id, int) or user_id <= 0:
        raise ValueError("user_id 必须为正整数")
    if not queries or any(not isinstance(q, str) or not q.strip() for q in queries):
        raise ValueError("至少提供一个非空 query")
    if not concurrency_levels or any(level <= 0 for level in concurrency_levels):
        raise ValueError("concurrency_levels 必须全部大于 0")
    if requests_per_level <= 0 or warmup_requests < 0 or bm25_hot_repeats <= 0:
        raise ValueError("requests_per_level、bm25_hot_repeats 必须大于 0，warmup_requests 允许为 0")
    if top_k <= 0:
        raise ValueError("top_k 必须大于 0")
    if not 0.0 <= min_similarity <= 1.0:
        raise ValueError("min_similarity 必须位于 [0, 1]")

    normalized_queries = [query.strip() for query in queries]

    warmup_latencies: list[float] = []
    for index in range(warmup_requests):
        start = perf_counter()
        _retrieve_once(
            user_id=user_id,
            query=normalized_queries[index % len(normalized_queries)],
            top_k=top_k,
            min_similarity=min_similarity,
        )
        warmup_latencies.append((perf_counter() - start) * 1000)

    bm25_cache = benchmark_bm25_cache(
        user_id=user_id,
        query=normalized_queries[0],
        top_k=max(top_k * 3, 10),
        hot_repeats=bm25_hot_repeats,
    )

    load_tests = []
    for concurrency in dict.fromkeys(concurrency_levels):
        load_tests.append(
            run_load_test(
                user_id=user_id,
                queries=normalized_queries,
                concurrency=concurrency,
                request_count=requests_per_level,
                top_k=top_k,
                min_similarity=min_similarity,
            )
        )

    return {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "target": "backend.app.services.retrieval.retrieve_chunks",
        "scope": (
            "Service-level retrieval benchmark; excludes HTTP server overhead, "
            "query rewrite, and LLM answer generation."
        ),
        "user_id": user_id,
        "machine": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": __import__("os").cpu_count(),
        },
        "config": {
            "query_count": len(normalized_queries),
            "warmup_requests": warmup_requests,
            "requests_per_concurrency": requests_per_level,
            "concurrency_levels": list(dict.fromkeys(concurrency_levels)),
            "top_k": top_k,
            "min_similarity": min_similarity,
            "bm25_hot_repeats": bm25_hot_repeats,
            "concurrency_cache_state": "BM25 warm cache",
        },
        "warmup": summarize_latency(warmup_latencies),
        "bm25_cache": bm25_cache,
        "load_tests": load_tests,
    }


def render_markdown_report(results: dict) -> str:
    """Render a compact Markdown performance report."""
    config = results["config"]
    bm25 = results["bm25_cache"]
    cold = bm25["cold"]
    hot = bm25["hot"]["latency"]

    lines = [
        "# EnterpriseRAG 检索性能基线报告",
        "",
        f"- 生成时间：{results['generated_at']}",
        f"- 用户 ID：{results['user_id']}",
        f"- 测试目标：`{results['target']}`",
        f"- 测试范围：{results['scope']}",
        f"- 查询数量：{config['query_count']}",
        f"- 每档请求数：{config['requests_per_concurrency']}",
        f"- 并发档位：{', '.join(map(str, config['concurrency_levels']))}",
        f"- Top-K：{config['top_k']}",
        "",
        "## 1. 预热",
        "",
        f"- 预热请求数：{config['warmup_requests']}",
        f"- 预热平均耗时：{results['warmup']['mean_ms']:.3f} ms",
        "",
        "## 2. BM25 缓存",
        "",
        "| 阶段 | 平均耗时 | P50 | P95 | P99 |",
        "|---|---:|---:|---:|---:|",
        (
            f"| 冷缓存（索引构建） | {cold['latency_ms']:.3f} ms "
            "| — | — | — |"
        ),
        (
            f"| 热缓存 | {hot['mean_ms']:.3f} ms "
            f"| {hot['p50_ms']:.3f} ms "
            f"| {hot['p95_ms']:.3f} ms "
            f"| {hot['p99_ms']:.3f} ms |"
        ),
        "",
        "## 3. 并发检索测试",
        "",
        "| 并发 | 成功/完成 | 失败 | P50 | P95 | P99 | QPS | CPU均值 | 内存峰值 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for item in results["load_tests"]:
        latency = item["latency"]
        resources = item["resources"]
        lines.append(
            f"| {item['concurrency']} "
            f"| {item['succeeded']}/{item['completed']} "
            f"| {item['failed']} "
            f"| {latency['p50_ms']:.3f} ms "
            f"| {latency['p95_ms']:.3f} ms "
            f"| {latency['p99_ms']:.3f} ms "
            f"| {item['qps']:.3f} "
            f"| {resources['cpu_avg_percent']:.2f}% "
            f"| {resources['memory_peak_mb']:.2f} MB |"
        )

    lines.extend([
        "",
        "## 4. 测试说明",
        "",
        "- 并发测试前完成模型预热，BM25 索引保持热缓存状态。",
        "- 每个请求独立创建和关闭 SQLAlchemy Session。",
        "- QPS 按完成请求数除以该档总耗时计算。",
        "- CPU 和 RSS 内存来自运行基准测试的 Python 进程。",
        "- 本报告用于同一机器、同一数据集、同一配置下的版本前后对比。",
        "",
    ])
    return "\n".join(lines)


def save_reports(results: dict, output_dir: str | Path) -> tuple[Path, Path, Path]:
    """Write timestamped JSON, CSV, and Markdown reports."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_utc")
    stem = f"performance_baseline_{timestamp}"

    json_path = directory / f"{stem}.json"
    csv_path = directory / f"{stem}.csv"
    markdown_path = directory / f"{stem}.md"

    json_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    markdown_path.write_text(
        render_markdown_report(results),
        encoding="utf-8",
    )

    fieldnames = [
        "row_type", "concurrency", "requested", "completed", "succeeded",
        "failed", "wall_time_ms", "qps", "successful_qps", "error_rate",
        "mean_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms",
        "cpu_avg_percent", "cpu_peak_percent", "memory_start_mb",
        "memory_peak_mb", "memory_end_mb", "cache_phase", "latency_ms",
    ]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()

        cold = results["bm25_cache"]["cold"]
        writer.writerow({
            "row_type": "bm25_cache",
            "cache_phase": "cold",
            "latency_ms": cold["latency_ms"],
        })

        hot = results["bm25_cache"]["hot"]["latency"]
        writer.writerow({
            "row_type": "bm25_cache",
            "cache_phase": "hot",
            "mean_ms": hot["mean_ms"],
            "p50_ms": hot["p50_ms"],
            "p95_ms": hot["p95_ms"],
            "p99_ms": hot["p99_ms"],
            "max_ms": hot["max_ms"],
        })

        for item in results["load_tests"]:
            latency = item["latency"]
            resources = item["resources"]
            writer.writerow({
                "row_type": "load_test",
                "concurrency": item["concurrency"],
                "requested": item["requested"],
                "completed": item["completed"],
                "succeeded": item["succeeded"],
                "failed": item["failed"],
                "wall_time_ms": item["wall_time_ms"],
                "qps": item["qps"],
                "successful_qps": item["successful_qps"],
                "error_rate": item["error_rate"],
                "mean_ms": latency["mean_ms"],
                "p50_ms": latency["p50_ms"],
                "p95_ms": latency["p95_ms"],
                "p99_ms": latency["p99_ms"],
                "max_ms": latency["max_ms"],
                "cpu_avg_percent": resources["cpu_avg_percent"],
                "cpu_peak_percent": resources["cpu_peak_percent"],
                "memory_start_mb": resources["memory_start_mb"],
                "memory_peak_mb": resources["memory_peak_mb"],
                "memory_end_mb": resources["memory_end_mb"],
            })

    return json_path, csv_path, markdown_path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s", force=True
    )
    parser = argparse.ArgumentParser(
        description="EnterpriseRAG service-level retrieval performance baseline"
    )
    parser.add_argument("--user-id", type=int, required=True)
    parser.add_argument(
        "--query",
        action="append",
        required=True,
        help="检索问题；可重复传入多条，建议使用真实知识库问题",
    )
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 5, 10, 20])
    parser.add_argument("--requests", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--bm25-hot-repeats", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-similarity", type=float, default=0.0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "performance_results",
    )
    args = parser.parse_args()

    results = run_benchmark(
        user_id=args.user_id,
        queries=args.query,
        concurrency_levels=args.concurrency,
        requests_per_level=args.requests,
        warmup_requests=args.warmup,
        bm25_hot_repeats=args.bm25_hot_repeats,
        top_k=args.top_k,
        min_similarity=args.min_similarity,
    )
    paths = save_reports(results, args.output_dir)

    print(f"完成请求：{sum(item['completed'] for item in results['load_tests'])}")
    for item in results["load_tests"]:
        latency = item["latency"]
        print(
            f"并发 {item['concurrency']:>2}: "
            f"P50={latency['p50_ms']:.2f}ms "
            f"P95={latency['p95_ms']:.2f}ms "
            f"P99={latency['p99_ms']:.2f}ms "
            f"QPS={item['qps']:.2f} "
            f"失败={item['failed']}"
        )
    print("报告文件：")
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
