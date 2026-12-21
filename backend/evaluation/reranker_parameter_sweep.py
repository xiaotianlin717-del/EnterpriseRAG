import gc
import json
import statistics
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from backend.evaluation import scale_benchmark as sb

OUTPUT = Path(
    "backend/evaluation/performance_results/"
    "reranker_parameter_sweep.json"
)

QUERY = "企业知识库中的文档检索与数据管理"
TOP_K = 5
CHUNKS = 128
REPEAT = 2

# Baseline candidate count follows production benchmark rules.
BASELINE_K = sb.candidate_k_for(TOP_K)

CONFIGS = [
    ("baseline", 8, 256, BASELINE_K),
    ("short_128", 8, 128, BASELINE_K),
    ("short_192", 8, 192, BASELINE_K),
    ("batch_4", 4, 256, BASELINE_K),
    ("batch_16", 16, 256, BASELINE_K),
    ("candidate_10", 8, 256, 10),
    ("candidate_15", 8, 256, 15),
]

def run_once(db, user_id, embedding, store, services, candidate_k):
    return sb._run_one(
        strategy="hybrid_reranker",
        query=QUERY,
        user_id=user_id,
        candidate_k=candidate_k,
        top_k=TOP_K,
        min_similarity=0.0,
        db=db,
        embedding_client=embedding,
        vector_store=store,
        services=services,
    )

def main():
    print("=== RERANKER PARAMETER SWEEP ===", flush=True)

    services = sb._production_services()

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mode": "isolated_parameter_sweep",
        "chunks": CHUNKS,
        "repeat": REPEAT,
        "baseline_candidate_k": BASELINE_K,
        "external_llm_calls": 0,
        "results": [],
    }

    engine = None
    db = None
    store = None
    reranker = None
    user_id = None
    original_batch = None
    original_length = None

    try:
        with tempfile.TemporaryDirectory(
            prefix="enterpriserag_parameter_sweep_"
        ) as workspace_name:

            workspace = Path(workspace_name)

            try:
                engine, db, user_id, documents, chunks = (
                    sb._create_isolated_database(
                        workspace, services, CHUNKS, 20261216
                    )
                )

                embedding = services["get_embedding_client"]()

                store = services["ChromaVectorStore"](
                    persist_directory=str(workspace / "chroma"),
                    collection_name="parameter_sweep_128",
                )

                sb._index_vectors(
                    chunks, user_id, embedding, store, 16
                )

                if store.count() != CHUNKS:
                    raise RuntimeError("Vector count mismatch")

                services["invalidate_bm25_cache"](user_id)

                reranker = services["get_reranker_client"]()
                original_batch = reranker.batch_size
                original_length = reranker.max_length

                baseline_ids = None

                for name, batch_size, max_length, candidate_k in CONFIGS:
                    reranker.batch_size = batch_size
                    reranker.max_length = max_length

                    print(
                        f"\n{name}: batch={batch_size}, "
                        f"length={max_length}, k={candidate_k}",
                        flush=True,
                    )

                    samples = []
                    ids = None
                    error_type = None

                    try:
                        # Warmup is excluded from measurements.
                        warmup = run_once(
                            db, user_id, embedding, store,
                            services, candidate_k
                        )

                        if warmup["status"] != "success":
                            raise RuntimeError("Warmup failed")

                        for _ in range(REPEAT):
                            start = time.perf_counter()

                            result = run_once(
                                db, user_id, embedding, store,
                                services, candidate_k
                            )

                            elapsed = (
                                time.perf_counter() - start
                            ) * 1000

                            if result["status"] != "success":
                                raise RuntimeError("Retrieval failed")

                            samples.append(elapsed)
                            ids = result["retrieved_chunk_ids"]

                    except Exception as exc:
                        error_type = type(exc).__name__

                    if name == "baseline" and ids is not None:
                        baseline_ids = ids

                    overlap = (
                        len(set(ids) & set(baseline_ids)) / TOP_K
                        if ids is not None and baseline_ids is not None
                        else None
                    )

                    item = {
                        "name": name,
                        "batch_size": batch_size,
                        "max_length": max_length,
                        "candidate_k": candidate_k,
                        "successful": len(samples),
                        "failed": error_type is not None,
                        "mean_ms": (
                            round(statistics.mean(samples), 3)
                            if samples else None
                        ),
                        "top5_overlap_with_baseline": overlap,
                        "error_type": error_type,
                    }

                    report["results"].append(item)

                    print(
                        f"mean={item['mean_ms']}ms "
                        f"overlap={overlap} "
                        f"error={error_type}",
                        flush=True,
                    )

            finally:
                if reranker is not None:
                    reranker.batch_size = original_batch
                    reranker.max_length = original_length

                if user_id is not None:
                    try:
                        services["invalidate_bm25_cache"](user_id)
                        services["clear_bm25_cache"]()
                    except Exception:
                        pass

                if db is not None:
                    db.close()

                if engine is not None:
                    engine.dispose()

                if store is not None:
                    client = getattr(store, "client", None)
                    system = getattr(client, "_system", None)

                    if system is not None:
                        stop = getattr(system, "stop", None)
                        if callable(stop):
                            stop()

                    store.collection = None
                    store.client = None
                    store = None

                gc.collect()

    finally:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        print("\nReport:", OUTPUT, flush=True)

    failures = [r for r in report["results"] if r["failed"]]
    if failures:
        raise RuntimeError("Parameter sweep has failed configurations")

    print("RERANKER PARAMETER SWEEP PASS")

if __name__ == "__main__":
    main()
