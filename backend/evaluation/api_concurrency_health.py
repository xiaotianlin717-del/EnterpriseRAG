import asyncio
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

from backend.app.main import app


OUTPUT = Path(
    "backend/evaluation/performance_results"
)
OUTPUT.mkdir(parents=True, exist_ok=True)


async def benchmark(client, concurrency, repetitions=5):

    latencies = []
    status_codes = []

    async def request():
        start = time.perf_counter()

        try:
            response = await client.get("/health")
            status = response.status_code
        except Exception:
            status = 0

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        return elapsed, status

    # Warmup
    await request()

    start = time.perf_counter()

    for _ in range(repetitions):
        batch = await asyncio.gather(
            *(request() for _ in range(concurrency))
        )

        for latency, status in batch:
            latencies.append(latency)
            status_codes.append(status)

    total_seconds = time.perf_counter() - start

    ordered = sorted(latencies)

    def percentile(p):
        index = min(
            len(ordered) - 1,
            max(0, int(
                (len(ordered) - 1) * p
            )),
        )
        return ordered[index]

    return {
        "concurrency": concurrency,
        "requests": len(latencies),
        "successful": sum(
            status == 200
            for status in status_codes
        ),
        "failed": sum(
            status != 200
            for status in status_codes
        ),
        "mean_ms": round(
            statistics.mean(latencies), 3
        ),
        "p95_ms": round(percentile(0.95), 3),
        "p99_ms": round(percentile(0.99), 3),
        "throughput_rps": round(
            len(latencies) / total_seconds, 2
        ),
    }


async def main():

    transport = httpx.ASGITransport(
        app=app,
        raise_app_exceptions=False,
    )

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://testserver",
        timeout=30,
    ) as client:

        results = []

        for concurrency in [1, 5, 10, 20]:

            result = await benchmark(
                client,
                concurrency,
            )

            results.append(result)

            print(
                f"Concurrency={concurrency} "
                f"Mean={result['mean_ms']}ms "
                f"P95={result['p95_ms']}ms "
                f"RPS={result['throughput_rps']} "
                f"Failed={result['failed']}",
                flush=True,
            )

    report = {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "endpoint": "/health",
        "method": "GET",
        "mode": "in_process_asgi",
        "results": results,
    }

    path = OUTPUT / "api_concurrency_health.json"

    path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nReport:", path)

    assert all(
        result["failed"] == 0
        for result in results
    )

    print("API CONCURRENCY HEALTH PASS")


if __name__ == "__main__":
    asyncio.run(main())
