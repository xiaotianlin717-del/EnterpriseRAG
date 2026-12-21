import gc
import json
import time
from pathlib import Path
from datetime import datetime

import numpy as np
import openvino as ov
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]

FP32 = ROOT / "models/openvino/bge-reranker-v2-m3-fp32"
INT8 = ROOT / "models/openvino/bge-reranker-v2-m3-int8"

OUT = ROOT / "backend/evaluation/performance_results"

DB = ROOT / "data/enterprise_rag.db"

import sqlite3

conn = sqlite3.connect(DB)

rows = conn.execute("""
    SELECT dc.id, dc.content
    FROM document_chunks dc
    JOIN documents d ON dc.document_id = d.id
    WHERE d.user_id = 1
      AND TRIM(dc.content) <> ''
    ORDER BY dc.id
""").fetchall()

conn.close()

if not rows:
    raise RuntimeError("没有可用的测试 Chunk")

chunk_ids = [row[0] for row in rows]
documents = [row[1] for row in rows]

queries = [
    "fastapi sqlalchemy chromadb",
    "Python 项目依赖和安装配置",
    "企业知识库系统的技术组件",
]

tokenizer = AutoTokenizer.from_pretrained(
    str(FP32),
    local_files_only=True,
    fix_mistral_regex=False,
)


core = ov.Core()

print("OpenVINO:", ov.__version__)
print("Devices:", core.available_devices)
print("Chunk 数量:", len(documents))
print("Query 数量:", len(queries))

def rank(scores):
    return np.argsort(-np.asarray(scores)).tolist()

def rank_vector(scores):
    order = rank(scores)
    result = np.empty(len(order))
    result[order] = np.arange(len(order))
    return result

def benchmark(model_dir, device):
    print(f"\n开始测试: {model_dir.name} / {device}")

    model = core.read_model(
        str(model_dir / "openvino_model.xml")
    )

    compiled = core.compile_model(model, device)

    del model
    gc.collect()

    input_names = {
        item.get_any_name()
        for item in compiled.inputs
    }

    output = compiled.output(0)

    all_scores = {}
    latencies = []

    for query in queries:

        encoded = tokenizer(
            [query] * len(documents),
            documents,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="np",
        )

        inputs = {
            name: encoded[name]
            for name in input_names
        }

        def inference():
            result = compiled(inputs)
            return np.asarray(
                result[output]
            ).reshape(-1)

        # 预热
        for _ in range(2):
            inference()

        samples = []

        for i in range(5):
            start = time.perf_counter()

            scores = inference()

            elapsed = (
                time.perf_counter() - start
            ) * 1000

            samples.append(elapsed)
            latencies.append(elapsed)

        all_scores[query] = scores.tolist()

        print(
            f"Query: {query} | "
            f"Mean: {np.mean(samples):.2f} ms"
        )

    result = {
        "device": device,
        "mean_ms": float(np.mean(latencies)),
        "p50_ms": float(np.percentile(latencies, 50)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "scores": all_scores,
    }

    del compiled
    gc.collect()

    return result


results = {}

for device in ["CPU", "GPU"]:

    if device not in core.available_devices:
        continue

    fp32 = benchmark(FP32, device)
    int8 = benchmark(INT8, device)

    comparisons = []

    for query in queries:

        a = np.asarray(fp32["scores"][query])
        b = np.asarray(int8["scores"][query])

        rank_a = rank(a)
        rank_b = rank(b)

        ra = rank_vector(a)
        rb = rank_vector(b)

        correlation = float(
            np.corrcoef(ra, rb)[0, 1]
        )

        comparisons.append({
            "query": query,
            "fp32_ranking": rank_a,
            "int8_ranking": rank_b,
            "ranking_same": rank_a == rank_b,
            "top1_same": rank_a[0] == rank_b[0],
            "spearman": correlation,
            "score_mae": float(
                np.mean(np.abs(a - b))
            ),
        })

    speedup = (
        fp32["mean_ms"] / int8["mean_ms"]
    )

    results[device] = {
        "fp32_mean_ms": fp32["mean_ms"],
        "int8_mean_ms": int8["mean_ms"],
        "fp32_p50_ms": fp32["p50_ms"],
        "int8_p50_ms": int8["p50_ms"],
        "speedup": speedup,
        "average_spearman": float(
            np.mean([
                x["spearman"]
                for x in comparisons
            ])
        ),
        "ranking_consistency": sum(
            x["ranking_same"]
            for x in comparisons
        ) / len(comparisons),
        "top1_consistency": sum(
            x["top1_same"]
            for x in comparisons
        ) / len(comparisons),
        "comparisons": comparisons,
    }

    print("\n========== DEVICE RESULT ==========")
    print(json.dumps(
        results[device],
        ensure_ascii=False,
        indent=2,
    ))

report = {
    "experiment": "FP32_vs_INT8",
    "model": "BAAI/bge-reranker-v2-m3",
    "chunk_count": len(documents),
    "query_count": len(queries),
    "repeats": 5,
    "warmup": 2,
    "results": results,
    "completed_at": datetime.now().isoformat(),
}

OUT.mkdir(parents=True, exist_ok=True)

path = OUT / (
    "fp32_int8_comparison_"
    + datetime.now().strftime("%Y%m%d_%H%M%S")
    + ".json"
)

path.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print("\n========== EXPERIMENT FINISHED ==========")
print("报告:", path)

