import sys
import json
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.db.session import engine
from backend.app.db.models import Document, DocumentChunk
from backend.evaluation.dataset import (
    DEFAULT_DATASET_PATH,
    load_dataset,
)

dataset = DEFAULT_DATASET_PATH

# 修复中文问题，使用 Unicode 转义保证写入准确
query_map = {
    "req-001": "requirements.txt \u4e2d\u58f0\u660e\u7684 Web API \u6846\u67b6\u662f\u4ec0\u4e48\uff1f",
    "req-002": "\u4f9d\u8d56\u6e05\u5355\u4e2d\u4f7f\u7528\u7684\u5411\u91cf\u6570\u636e\u5e93\u5ba2\u6237\u7aef\u662f\u4ec0\u4e48\uff1f",
    "req-003": "\u9879\u76ee\u7684 BM25 \u5173\u952e\u8bcd\u68c0\u7d22\u4f9d\u8d56\u662f\u4ec0\u4e48\uff1f",
    "req-004": "\u4f9d\u8d56\u6e05\u5355\u4e2d\u58f0\u660e\u4e86\u54ea\u79cd ONNX \u63a8\u7406\u8fd0\u884c\u65f6\uff1f",
    "req-005": "\u9879\u76ee\u4f9d\u8d56\u4e2d\u6709\u54ea\u4e9b\u6587\u672c\u5411\u91cf\u6a21\u578b\u76f8\u5173\u5de5\u5177\u5305\uff1f",
    "req-006": "requirements.txt \u4e2d PyTorch \u7684\u7248\u672c\u662f\u591a\u5c11\uff1f",
    "req-007": "\u5f53\u524d\u77e5\u8bc6\u5e93\u6587\u6863\u4e2d\u8bb0\u5f55\u7684 GPU \u578b\u53f7\u662f\u4ec0\u4e48\uff1f",
}

records = [
    json.loads(line)
    for line in dataset.read_text(encoding="utf-8-sig").splitlines()
    if line.strip()
]

if len(records) != 7:
    raise RuntimeError(f"Unexpected record count: {len(records)}")

ids = {item["query_id"] for item in records}

if ids != set(query_map):
    raise RuntimeError("Dataset query IDs mismatch")

for item in records:
    item["query"] = query_map[item["query_id"]]

    if "?" in item["query"]:
        raise RuntimeError("Query still contains corrupted characters")

# 先读取真实数据库，只执行 SELECT
with Session(engine) as db:
    rows = db.execute(
        select(DocumentChunk, Document)
        .join(Document, DocumentChunk.document_id == Document.id)
        .where(Document.user_id == 1)
        .order_by(Document.id, DocumentChunk.chunk_index)
    ).all()

chunk_map = {
    str(chunk.id): (chunk, document)
    for chunk, document in rows
}

for record in records:
    for chunk_id in record["relevant_chunks"]:
        if chunk_id not in chunk_map:
            raise RuntimeError(f"Missing Chunk ID: {chunk_id}")

# 写入临时文件并验证 Schema
temp = dataset.with_name("golden_dataset_repaired.jsonl")

temp.write_text(
    "\n".join(
        json.dumps(item, ensure_ascii=False)
        for item in records
    ) + "\n",
    encoding="utf-8",
)

validated = load_dataset(temp)

if len(validated) != 7:
    raise RuntimeError("Dataset validation failed")

# 备份原始文件
backup = dataset.with_name(
    "golden_dataset_" +
    datetime.now().strftime("%Y%m%d_%H%M%S") +
    ".jsonl.bak"
)

backup.write_bytes(dataset.read_bytes())

temp.replace(dataset)

# 重新生成审核文件
output = []

for record in records:
    output.extend([
        "=" * 70,
        f"Query ID: {record['query_id']}",
        f"Query: {record['query']}",
        f"Type: {record['query_type']}",
        f"Answerable: {record['answerable']}",
        f"Status: {record['annotation_status']}",
        "",
        "RELEVANT CHUNKS:",
    ])

    for chunk_id, grade in record["relevant_chunks"].items():
        chunk, document = chunk_map[chunk_id]

        output.extend([
            f"Chunk ID: {chunk_id}",
            f"Grade: {grade}",
            f"Document: {document.original_filename}",
            chunk.content,
            "",
        ])

    if record["query_type"] == "no_answer":
        output.append("FULL KNOWLEDGE BASE:")

        for chunk, document in rows:
            output.extend([
                f"Chunk ID: {chunk.id}",
                f"Document: {document.original_filename}",
                chunk.content,
                "",
            ])

review = ROOT / "backend/evaluation/results/annotation_review_user_1.txt"
review.parent.mkdir(parents=True, exist_ok=True)

review.write_text(
    "\n".join(output),
    encoding="utf-8",
)

print("\n========== REPAIR SUCCESS ==========")
print("Records:", len(validated))
print("Chunks:", len(chunk_map))
print("Backup:", backup)
print("Dataset:", dataset)
print("Review:", review)

for item in records:
    print(item["query_id"], item["query"])

print("\nUTF-8:", "PASS")
print("SCHEMA:", "PASS")
print("CHUNK REFERENCES:", "PASS")