import asyncio
import importlib
import json
import logging
import os
import statistics
import time

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx

# 强制本次测试使用生产认证配置
os.environ["APP_ENV"] = "production"
os.environ["DEV_AUTH_BYPASS"] = "false"

from backend.app.main import app
from backend.app.api.dependencies import get_current_active_user
from backend.app.db.session import get_db

chat_module = importlib.import_module(
    "backend.app.api.v1.chat"
)

logging.getLogger("httpx").setLevel(logging.WARNING)

OUTPUT = Path(
    "backend/evaluation/performance_results"
)
OUTPUT.mkdir(parents=True, exist_ok=True)

TEST_USER_ID = 8000099

def fake_db():
    yield object()

def fake_user():
    return SimpleNamespace(
        id=TEST_USER_ID,
        is_active=True,
    )

def fake_retrieve_chunks(
    db,
    user_id,
    query,
    top_k=5,
    min_similarity=0.0,
):
    if user_id != TEST_USER_ID:
        raise AssertionError("User isolation failure")

    if not query.strip():
        raise AssertionError("Empty query")

    # 模拟同步检索计算，观察线程池调度
    time.sleep(0.01)

    return []

def percentile(values, p):
    ordered = sorted(values)
    index = round((len(ordered) - 1) * p)
    return ordered[index]

async def run_level(client, concurrency, repeat=5):
    latencies = []
    errors = []
    successful = 0

    async def request_one():
        start = time.perf_counter()

        try:
            response = await client.post(
                "/api/v1/chat/retrieve",
                json={
                    "query": "企业知识库检索",
                    "top_k": 5,
                    "min_similarity": 0.0,
                },
            )

            body = response.json()

            valid = (
                response.status_code == 200
                and body.get("count") == 0
                and body.get("results") == []
            )

            return (
                (time.perf_counter() - start) * 1000,
                valid,
                response.status_code,
            )

        except Exception as exc:
            return (
                (time.perf_counter() - start) * 1000,
                False,
                type(exc).__name__,
            )

    await request_one()

    start = time.perf_counter()

    for _ in range(repeat):
        batch = await asyncio.gather(
            *(request_one() for _ in range(concurrency))
        )

        for latency, success, status in batch:
            latencies.append(latency)

            if success:
                successful += 1
            else:
                errors.append(str(status))

    elapsed = time.perf_counter() - start

    return {
        "concurrency": concurrency,
        "requests": len(latencies),
        "successful": successful,
        "failed": len(errors),
        "mean_ms": round(statistics.mean(latencies), 3),
        "p95_ms": round(percentile(latencies, 0.95), 3),
        "p99_ms": round(percentile(latencies, 0.99), 3),
        "throughput_rps": round(
            len(latencies) / elapsed, 2
        ),
        "errors": errors[:10],
    }

async def main():
    # 使用测试专属依赖，保留本地数据库和凭据
    original_overrides = dict(app.dependency_overrides)

    app.dependency_overrides[get_db] = fake_db
    app.dependency_overrides[
        get_current_active_user
    ] = fake_user

    try:
        with patch.object(
            chat_module,
            "retrieve_chunks",
            side_effect=fake_retrieve_chunks,
        ):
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
                    result = await run_level(
                        client, concurrency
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
            "endpoint": "/api/v1/chat/retrieve",
            "mode": "in_process_asgi_mocked_retrieval",
            "note": "Real FastAPI route; retrieval mocked; no external AI calls",
            "results": results,
        }

        path = OUTPUT / "api_concurrency_retrieve_mock.json"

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

        print("RETRIEVAL API CONCURRENCY PASS")

    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(
            original_overrides
        )

asyncio.run(main())
