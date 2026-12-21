import concurrent.futures
import gc
import json
import logging
import os
import statistics
import tempfile
import time

from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy.orm import sessionmaker

from backend.evaluation import scale_benchmark as sb


CHUNKS = 128
CONCURRENCY_LEVELS = [1, 5, 10, 20]
STRATEGIES = [
    "dense",
    "bm25",
    "hybrid",
    "hybrid_reranker",
]
REPEAT = 1
TOP_K = 5
SEED = 20261216

QUERY = "企业知识库中的文档检索与数据管理"

OUTPUT = Path(
    "backend/evaluation/performance_results"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

logging.getLogger("httpx").setLevel(logging.WARNING)


def percentile(values, p):
    ordered = sorted(values)
    position = (len(ordered) - 1) * p / 100
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    weight = position - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def run_request(
    session_factory,
    strategy,
    user_id,
    embedding_client,
    vector_store,
    services,
):
    db = session_factory()
    start = time.perf_counter()

    try:
        result = sb._run_one(
            strategy=strategy,
            query=QUERY,
            user_id=user_id,
            candidate_k=sb.candidate_k_for(TOP_K),
            top_k=TOP_K,
            min_similarity=0.0,
            db=db,
            embedding_client=embedding_client,
            vector_store=vector_store,
            services=services,
        )

        if result["status"] != "success":
            raise RuntimeError("Retrieval returned failed status")

        return {
            "status": "success",
            "elapsed_ms": (time.perf_counter() - start) * 1000,
            "result_count": result["result_count"],
            "candidate_count": result["candidate_count"],
            "reranker_input_count": result["reranker_input_count"],
        }

    except Exception as exc:
        return {
            "status": "failed",
            "elapsed_ms": (time.perf_counter() - start) * 1000,
            "error_type": type(exc).__name__,
        }

    finally:
        db.close()


def measure_level(
    session_factory,
    strategy,
    concurrency,
    user_id,
    embedding_client,
    vector_store,
    services,
):
    samples = []

    start = time.perf_counter()

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=concurrency
    ) as executor:

        for _ in range(REPEAT):
            futures = [
                executor.submit(
                    run_request,
                    session_factory,
                    strategy,
                    user_id,
                    embedding_client,
                    vector_store,
                    services,
                )
                for _ in range(concurrency)
            ]

            samples.extend(
                future.result()
                for future in futures
            )

    elapsed = time.perf_counter() - start

    latencies = [
        item["elapsed_ms"]
        for item in samples
    ]

    successful = sum(
        item["status"] == "success"
        for item in samples
    )

    failures = [
        item.get("error_type", "UnknownError")
        for item in samples
        if item["status"] == "failed"
    ]

    return {
        "strategy": strategy,
        "concurrency": concurrency,
        "requests": len(samples),
        "successful": successful,
        "failed": len(failures),
        "mean_ms": round(statistics.mean(latencies), 3),
        "p50_ms": round(percentile(latencies, 50), 3),
        "p95_ms": round(percentile(latencies, 95), 3),
        "p99_ms": round(percentile(latencies, 99), 3),
        "throughput_rps": round(
            len(samples) / elapsed, 3
        ),
        "errors": failures[:10],
        "result_counts": [
            item["result_count"]
            for item in samples
            if item["status"] == "success"
        ],
    }


def main():
    print("=== REAL GPU CONCURRENCY BENCHMARK ===", flush=True)

    services = sb._production_services()

    engine = None
    seed_db = None
    vector_store = None

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mode": "real_components_threadpool",
        "chunks": CHUNKS,
        "concurrency_levels": CONCURRENCY_LEVELS,
        "strategies": STRATEGIES,
        "repeat": REPEAT,
        "external_llm_calls": 0,
        "results": [],
    }

    with tempfile.TemporaryDirectory(
        prefix="enterpriserag_gpu_concurrency_"
    ) as workspace_name:

        workspace = Path(workspace_name)

        try:
            engine, seed_db, user_id, documents, chunks = (
                sb._create_isolated_database(
                    workspace,
                    services,
                    CHUNKS,
                    SEED,
                )
            )

            session_factory = sessionmaker(
                bind=engine,
                autoflush=False,
                autocommit=False,
                expire_on_commit=False,
            )

            embedding_client = services[
                "get_embedding_client"
            ]()

            vector_store = services[
                "ChromaVectorStore"
            ](
                persist_directory=str(workspace / "chroma"),
                collection_name="gpu_concurrency_128",
            )

            index_ms = sb._index_vectors(
                chunks,
                user_id,
                embedding_client,
                vector_store,
                16,
            )

            report["index_build_ms"] = round(index_ms, 3)
            report["vector_count"] = vector_store.count()

            assert vector_store.count() == CHUNKS

            print(
                f"Index ready: {CHUNKS}/{CHUNKS}",
                flush=True,
            )

            services["invalidate_bm25_cache"](user_id)

            # Warmup before performance measurement.
            for strategy in STRATEGIES:
                warmup_result = run_request(
                    session_factory,
                    strategy,
                    user_id,
                    embedding_client,
                    vector_store,
                    services,
                )

                if warmup_result["status"] != "success":
                    raise RuntimeError(
                        f"Warmup failed: {strategy}: "
                        f"{warmup_result.get('error_type')}"
                    )

            for strategy in STRATEGIES:
                print(
                    f"\n=== STRATEGY: {strategy} ===",
                    flush=True,
                )

                for concurrency in CONCURRENCY_LEVELS:
                    result = measure_level(
                        session_factory,
                        strategy,
                        concurrency,
                        user_id,
                        embedding_client,
                        vector_store,
                        services,
                    )

                    report["results"].append(result)

                    print(
                        f"C={concurrency} "
                        f"P95={result['p95_ms']}ms "
                        f"RPS={result['throughput_rps']} "
                        f"Failed={result['failed']}",
                        flush=True,
                    )

        finally:
            try:
                services["invalidate_bm25_cache"](user_id)
                services["clear_bm25_cache"]()
            except Exception:
                pass

            if seed_db is not None:
                seed_db.close()

            if engine is not None:
                engine.dispose()

            # Benchmark-only Chroma instance.
            if vector_store is not None:
                client = getattr(vector_store, "client", None)
                system = getattr(client, "_system", None)

                if system is not None:
                    stop = getattr(system, "stop", None)
                    if callable(stop):
                        try:
                            stop()
                        except Exception as exc:
                            print(
                                "[Cleanup] Chroma shutdown:",
                                type(exc).__name__,
                                flush=True,
                            )

                vector_store.collection = None
                vector_store.client = None

                del system, client
                vector_store = None

            gc.collect()

    path = OUTPUT / "gpu_concurrency_128.json"

    path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nReport:", path)

    total_failures = sum(
        result["failed"]
        for result in report["results"]
    )

    print("Total failures:", total_failures)

    if total_failures:
        raise RuntimeError(
            "GPU concurrency benchmark has failures"
        )

    print("REAL GPU CONCURRENCY BENCHMARK PASS")


if __name__ == "__main__":
    main()
