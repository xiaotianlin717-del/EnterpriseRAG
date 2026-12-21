import gc
import json
import sqlite3
import time
import statistics
from pathlib import Path
from datetime import datetime

import torch
import openvino as ov
from transformers import AutoTokenizer
from optimum.intel import OVModelForSequenceClassification

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "data" / "enterprise_rag.db"
OUT = ROOT / "backend" / "evaluation" / "performance_results"
OV_DIR = ROOT / "models" / "openvino" / "bge-reranker-v2-m3-fp32"

OUT.mkdir(parents=True, exist_ok=True)
OV_DIR.mkdir(parents=True, exist_ok=True)

USER_ID = 1
QUERY = "fastapi sqlalchemy chromadb"
BASELINE_RANKING = [0, 3, 1, 4, 2]
BASELINE_MS = 3959.94

# 1. 自动定位本地模型
cache_roots = [
    Path.home() / ".cache" / "huggingface" / "hub",
    ROOT / "models" / "hf_cache" / "hub",
]

model_paths = []
for cache in cache_roots:
    folder = cache / "models--BAAI--bge-reranker-v2-m3" / "snapshots"
    if folder.exists():
        model_paths.extend(
            p for p in folder.iterdir()
            if p.is_dir() and (p / "config.json").exists()
        )

if not model_paths:
    raise RuntimeError("没有找到本地 BGE Reranker 模型")

MODEL_PATH = max(model_paths, key=lambda p: p.stat().st_mtime)

print("模型路径:", MODEL_PATH)
print("OpenVINO:", ov.__version__)
print("设备:", ov.Core().available_devices)

# 2. 读取测试数据
conn = sqlite3.connect(DB)
rows = conn.execute("""
    SELECT dc.content
    FROM document_chunks dc
    JOIN documents d ON d.id = dc.document_id
    WHERE d.user_id = ?
    ORDER BY d.id, dc.chunk_index
""", (USER_ID,)).fetchall()
conn.close()

documents = [
    row[0] for row in rows
    if isinstance(row[0], str) and row[0].strip()
]

if not documents:
    raise RuntimeError("没有可用测试文档")

print("测试文档数量:", len(documents))

# 3. 首次导出 OpenVINO 模型
if not list(OV_DIR.glob("*.xml")):
    print("\n开始导出 OpenVINO 模型...")

    export_model = OVModelForSequenceClassification.from_pretrained(
        str(MODEL_PATH),
        export=True,
        compile=False,
        device="CPU",
    )

    export_model.save_pretrained(str(OV_DIR))

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_PATH),
        local_files_only=True,
    )
    tokenizer.save_pretrained(str(OV_DIR))

    del export_model
    gc.collect()

    print("模型导出完成:", OV_DIR)
else:
    print("发现已有 OpenVINO IR，复用现有模型")

# 4. 准备 Tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    str(OV_DIR),
    local_files_only=True,
)

inputs = tokenizer(
    [QUERY] * len(documents),
    documents,
    padding=True,
    truncation=True,
    max_length=256,
    return_tensors="pt",
)

# 5. 分别测试 CPU 和 GPU
results = []

for device in ["CPU", "GPU"]:
    print(f"\n========== {device} TEST ==========")

    try:
        model = OVModelForSequenceClassification.from_pretrained(
            str(OV_DIR),
            device=device,
            compile=False,
        )

        model.compile()

        def inference():
            with torch.inference_mode():
                output = model(**inputs)
                return output.logits.detach().cpu().reshape(-1).tolist()

        # 预热
        inference()

        samples = []
        scores = []

        # 正式测试 5 次
        for i in range(5):
            start = time.perf_counter()
            scores = inference()
            elapsed = (time.perf_counter() - start) * 1000
            samples.append(elapsed)

            print(f"Run {i+1}: {elapsed:.2f} ms")

        ranking = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True,
        )

        mean_ms = statistics.mean(samples)

        result = {
            "device": device,
            "mean_ms": round(mean_ms, 2),
            "median_ms": round(statistics.median(samples), 2),
            "min_ms": round(min(samples), 2),
            "max_ms": round(max(samples), 2),
            "ranking": ranking,
            "ranking_same": ranking == BASELINE_RANKING,
            "speedup_vs_torch": round(BASELINE_MS / mean_ms, 2),
        }

        results.append(result)
        print(json.dumps(result, ensure_ascii=False))

        del model
        gc.collect()

    except Exception as exc:
        print(f"{device} 测试失败: {exc}")
        results.append({
            "device": device,
            "error": str(exc),
        })

# 6. 保存结果
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

report = {
    "model": "BAAI/bge-reranker-v2-m3",
    "precision": "FP32",
    "document_count": len(documents),
    "baseline_ms": BASELINE_MS,
    "results": results,
}

report_path = OUT / f"openvino_benchmark_{timestamp}.json"

report_path.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print("\n========== TEST FINISHED ==========")
print("报告:", report_path)
