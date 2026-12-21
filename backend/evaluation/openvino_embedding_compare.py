import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import json
import time
import statistics
from datetime import datetime
from pathlib import Path

import numpy as np
import openvino as ov

from backend.app.embedding.client import EmbeddingClient


MODEL = Path("models/openvino/bge-m3-dense-fp32/openvino_model.xml")
OUT = Path("backend/evaluation/performance_results")
OUT.mkdir(parents=True, exist_ok=True)

assert MODEL.is_file(), f"Model missing: {MODEL}"

print("Loading reference model...", flush=True)

client = EmbeddingClient(
    device="cpu",
    batch_size=4,
    max_length=512,
)

tokenizer = client.model.tokenizer

core = ov.Core()
print("Available devices:", core.available_devices, flush=True)

report = {
    "model": "BAAI/bge-m3",
    "precision": "FP32",
    "model_path": str(MODEL),
    "results": [],
    "errors": [],
}

devices = ["CPU", "GPU"]

for device in devices:

    if device not in core.available_devices:
        continue

    print(f"\n=== DEVICE: {device} ===", flush=True)

    try:
        start = time.perf_counter()

        compiled = core.compile_model(
            str(MODEL),
            device,
        )

        compile_ms = (time.perf_counter() - start) * 1000

        print("Compile:", round(compile_ms, 2), "ms")

        for max_length in [32, 128, 256]:

            texts = [
                (
                    "企业知识库使用 BGE-M3 进行语义检索，"
                    "并通过 ChromaDB 存储向量。"
                ) * (i + 1)
                for i in range(4)
            ]

            encoded = tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="np",
            )

            inputs = {
                compiled.inputs[0]: encoded["input_ids"],
                compiled.inputs[1]: encoded["attention_mask"],
            }

            print(
                f"Testing {device}, max_length={max_length}",
                flush=True,
            )

            # 每个长度均验证 PyTorch 数值一致性
            client.max_length = max_length

            reference = np.asarray(
                client.embed_texts(texts),
                dtype=np.float32,
            )

            output = compiled(inputs)

            vectors = np.asarray(
                output[compiled.output(0)],
                dtype=np.float32,
            )

            numerator = np.sum(reference * vectors, axis=1)
            denominator = (
                np.linalg.norm(reference, axis=1)
                * np.linalg.norm(vectors, axis=1)
            )

            cosines = numerator / np.maximum(
                denominator,
                1e-12,
            )

            min_cosine = float(np.min(cosines))

            if vectors.shape != (4, 1024):
                raise RuntimeError(
                    f"Invalid output shape: {vectors.shape}"
                )

            if min_cosine < 0.9999:
                raise RuntimeError(
                    f"Vector parity failed: {min_cosine}"
                )

            for batch_size in [1, 4]:

                sample_inputs = {
                    compiled.inputs[0]:
                        encoded["input_ids"][:batch_size],
                    compiled.inputs[1]:
                        encoded["attention_mask"][:batch_size],
                }

                for _ in range(2):
                    compiled(sample_inputs)

                timings = []

                for _ in range(5):
                    start = time.perf_counter()
                    compiled(sample_inputs)
                    timings.append(
                        (time.perf_counter() - start) * 1000
                    )

                item = {
                    "device": device,
                    "max_length": max_length,
                    "batch_size": batch_size,
                    "actual_tokens": int(
                        encoded["input_ids"].shape[1]
                    ),
                    "compile_ms": round(compile_ms, 3),
                    "mean_ms": round(
                        statistics.mean(timings), 3
                    ),
                    "p95_ms": round(
                        float(np.percentile(timings, 95)), 3
                    ),
                    "min_cosine": min_cosine,
                    "max_abs_error": float(
                        np.max(np.abs(reference - vectors))
                    ),
                }

                report["results"].append(item)
                print(item, flush=True)

    except Exception as exc:
        error = {
            "device": device,
            "type": type(exc).__name__,
            "message": str(exc),
        }
        report["errors"].append(error)
        print("DEVICE ERROR:", error, flush=True)

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

path = OUT / f"openvino_embedding_compare_{stamp}.json"

path.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print("\n=== COMPARISON FINISHED ===")
print("Successful measurements:", len(report["results"]))
print("Device errors:", len(report["errors"]))
print("Report:", path)
