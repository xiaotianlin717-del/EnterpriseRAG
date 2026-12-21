import os
os.environ["HF_HUB_OFFLINE"] = "1"

import json
import time
import statistics
from pathlib import Path

import numpy as np
import openvino as ov
import openvino.properties.hint as hints

from backend.app.embedding.client import EmbeddingClient

MODEL = "models/openvino/bge-m3-dense-fp32/openvino_model.xml"
OUT = Path("backend/evaluation/performance_results")
OUT.mkdir(parents=True, exist_ok=True)

core = ov.Core()

client = EmbeddingClient(
    device="cpu",
    batch_size=4,
    max_length=512,
)

tokenizer = client.model.tokenizer

TEXTS = [
    "企业知识库语义检索与向量数据库。",
    "FastAPI SQLAlchemy BGE-M3 ChromaDB。" * 4,
    "企业知识库系统结合向量检索和关键词检索。" * 12,
    "OpenVINO GPU 加速文本向量化与知识库搜索。" * 20,
]

results = []

for mode, config in [
    ("GPU_DEFAULT", {}),
    ("GPU_FP32", {hints.inference_precision: ov.Type.f32}),
]:
    print("\n===", mode, "===", flush=True)

    try:
        compiled = core.compile_model(
            MODEL, "GPU", config
        )

        actual_precision = str(
            compiled.get_property(hints.inference_precision)
        )

        print("Precision:", actual_precision, flush=True)

        for max_length in [32, 128, 256]:

            client.max_length = max_length

            tokens = tokenizer(
                TEXTS,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="np",
            )

            reference = np.asarray(
                client.embed_texts(TEXTS),
                dtype=np.float32,
            )

            inputs = {
                compiled.inputs[0]: tokens["input_ids"],
                compiled.inputs[1]: tokens["attention_mask"],
            }

            output = compiled(inputs)

            vectors = np.asarray(
                output[compiled.output(0)],
                dtype=np.float32,
            )

            norms = (
                np.linalg.norm(reference, axis=1)
                * np.linalg.norm(vectors, axis=1)
            )

            cosine = np.sum(
                reference * vectors, axis=1
            ) / np.maximum(norms, 1e-12)

            min_cosine = float(np.min(cosine))

            for batch_size in [1, 4]:

                batch_inputs = {
                    compiled.inputs[0]:
                        tokens["input_ids"][:batch_size],
                    compiled.inputs[1]:
                        tokens["attention_mask"][:batch_size],
                }

                for _ in range(2):
                    compiled(batch_inputs)

                timings = []

                for _ in range(5):
                    start = time.perf_counter()
                    compiled(batch_inputs)
                    timings.append(
                        (time.perf_counter() - start) * 1000
                    )

                item = {
                    "mode": mode,
                    "actual_precision": actual_precision,
                    "max_length": max_length,
                    "actual_tokens": int(
                        tokens["input_ids"].shape[1]
                    ),
                    "batch_size": batch_size,
                    "mean_ms": round(
                        statistics.mean(timings), 3
                    ),
                    "p95_ms": round(
                        float(np.percentile(timings, 95)), 3
                    ),
                    "minimum_cosine": min_cosine,
                    "maximum_absolute_error": float(
                        np.max(np.abs(reference - vectors))
                    ),
                    "parity_pass": min_cosine >= 0.9999,
                }

                results.append(item)
                print(item, flush=True)

    except Exception as exc:
        results.append({
            "mode": mode,
            "error": str(exc),
        })
        print("ERROR:", exc, flush=True)

path = OUT / "openvino_embedding_gpu_fp32_audit.json"

path.write_text(
    json.dumps(results, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

print("\nGPU FP32 AUDIT FINISHED")
print("Report:", path)
