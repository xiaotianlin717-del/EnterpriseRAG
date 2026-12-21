import sys
import json
import csv
import sqlite3
import statistics
import time
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
from backend.app.reranker.client import get_reranker_client

DB = ROOT / "data" / "enterprise_rag.db"
OUT = ROOT / "backend" / "evaluation" / "performance_results"
OUT.mkdir(parents=True, exist_ok=True)

USER_ID = 1
QUERY = "fastapi sqlalchemy chromadb"

conn = sqlite3.connect(DB)
rows = conn.execute("""
    SELECT dc.content
    FROM document_chunks dc
    JOIN documents d ON d.id = dc.document_id
    WHERE d.user_id = ?
    ORDER BY dc.document_id, dc.chunk_index
""", (USER_ID,)).fetchall()
conn.close()

documents = [
    row[0] for row in rows
    if isinstance(row[0], str) and row[0].strip()
]

if not documents:
    raise RuntimeError("数据库中没有找到可用文档 Chunk")

print("文档数量:", len(documents))
print("总字符数:", sum(map(len, documents)))
print("PyTorch:", torch.__version__)

client = get_reranker_client()

configs = [
    (8, 4),
    (4, 4),
    (12, 4),
    (8, 8),
]

results = []
baseline_order = None

for threads, batch in configs:
    print(f"\n测试配置: threads={threads}, batch={batch}")

    torch.set_num_threads(threads)
    client.batch_size = batch
    client.max_length = 256

    # 预热
    client.compute_scores(QUERY, documents)

    samples = []
    scores = []

    # 两次正式测试
    for _ in range(2):
        start = time.perf_counter()
        current_scores = client.compute_scores(
            QUERY, documents
        )
        elapsed = (time.perf_counter() - start) * 1000

        samples.append(elapsed)
        scores = current_scores

    ranking = [
        i for i, _ in sorted(
            enumerate(scores),
            key=lambda x: x[1],
            reverse=True
        )
    ]

    if baseline_order is None:
        baseline_order = ranking

    result = {
        "threads": threads,
        "batch_size": batch,
        "max_length": 256,
        "mean_ms": round(statistics.mean(samples), 2),
        "median_ms": round(statistics.median(samples), 2),
        "min_ms": round(min(samples), 2),
        "max_ms": round(max(samples), 2),
        "ranking_same": ranking == baseline_order,
        "ranking": ranking,
    }

    results.append(result)
    print(json.dumps(result, ensure_ascii=False))

timestamp = datetime.now(timezone.utc).strftime(
    "%Y%m%d_%H%M%S"
)

payload = {
    "query": QUERY,
    "user_id": USER_ID,
    "document_count": len(documents),
    "results": results,
}

json_path = OUT / f"reranker_tuning_{timestamp}.json"
csv_path = OUT / f"reranker_tuning_{timestamp}.csv"

json_path.write_text(
    json.dumps(payload, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "threads", "batch_size", "max_length",
            "mean_ms", "median_ms", "min_ms",
            "max_ms", "ranking_same"
        ]
    )
    writer.writeheader()
    for item in results:
        writer.writerow({
            k: item[k] for k in writer.fieldnames
        })

print("\n实验完成")
print("JSON:", json_path)
print("CSV:", csv_path)
