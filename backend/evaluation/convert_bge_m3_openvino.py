import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import json
import time
from pathlib import Path

import numpy as np
import openvino as ov
import torch
import torch.nn.functional as F

from backend.app.embedding.client import EmbeddingClient


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "models/openvino/bge-m3-dense-fp32"
OUTPUT.mkdir(parents=True, exist_ok=True)

TEXTS = [
    "FastAPI SQLAlchemy 用户认证 API 路由",
    "ChromaDB 向量检索 embedding cosine similarity",
    "BGE-M3 中文文本向量化与语义检索",
]

MAX_LENGTH = 128


class DenseEncoder(torch.nn.Module):

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=False,
        )

        cls_embedding = outputs[0][:, 0, :]

        return F.normalize(
            cls_embedding,
            p=2,
            dim=-1,
        )


print("=== LOAD PYTORCH MODEL ===", flush=True)

client = EmbeddingClient(
    device="cpu",
    batch_size=4,
    max_length=MAX_LENGTH,
)

tokenizer = client.model.tokenizer
encoder = client.model.model.model

wrapper = DenseEncoder(encoder).eval()

encoded = tokenizer(
    TEXTS,
    padding=True,
    truncation=True,
    max_length=MAX_LENGTH,
    return_tensors="pt",
)

input_ids = encoded["input_ids"]
attention_mask = encoded["attention_mask"]

print("=== VERIFY PYTORCH OUTPUT ===", flush=True)

reference = np.asarray(
    client.embed_texts(TEXTS),
    dtype=np.float32,
)

with torch.inference_mode():
    torch_output = wrapper(
        input_ids,
        attention_mask,
    ).numpy()

cosine = np.sum(reference * torch_output, axis=1) / (
    np.linalg.norm(reference, axis=1)
    * np.linalg.norm(torch_output, axis=1)
)

print("Reference shape:", reference.shape)
print("Wrapper minimum cosine:", float(np.min(cosine)))

if reference.shape != (len(TEXTS), 1024):
    raise RuntimeError("Unexpected embedding dimension")

if np.min(cosine) < 0.99999:
    raise RuntimeError("PyTorch pooling parity check failed")

print("=== CONVERT TO OPENVINO ===", flush=True)

start = time.perf_counter()

example_ids = input_ids[:1].clone()
example_mask = attention_mask[:1].clone()

ov_model = ov.convert_model(
    wrapper,
    example_input=(example_ids, example_mask),
    dynamo=False,
)

ov_model.reshape({
    ov_model.inputs[0]: ov.PartialShape([-1, -1]),
    ov_model.inputs[1]: ov.PartialShape([-1, -1]),
})

xml_path = OUTPUT / "openvino_model.xml"

ov.save_model(
    ov_model,
    str(xml_path),
    compress_to_fp16=False,
)

conversion_ms = (time.perf_counter() - start) * 1000

print("Conversion:", round(conversion_ms, 2), "ms")
print("Model:", xml_path)

print("=== VERIFY OPENVINO CPU ===", flush=True)

core = ov.Core()
compiled = core.compile_model(ov_model, "CPU")

inputs = {
    compiled.inputs[0]: input_ids.numpy(),
    compiled.inputs[1]: attention_mask.numpy(),
}

result = compiled(inputs)
vectors = np.asarray(
    result[compiled.output(0)],
    dtype=np.float32,
)

similarity = np.sum(reference * vectors, axis=1) / (
    np.linalg.norm(reference, axis=1)
    * np.linalg.norm(vectors, axis=1)
)

max_error = float(
    np.max(np.abs(reference - vectors))
)

min_cosine = float(np.min(similarity))

print("OpenVINO shape:", vectors.shape)
print("Minimum cosine:", min_cosine)
print("Maximum absolute error:", max_error)

report = {
    "model": "BAAI/bge-m3",
    "backend": "openvino",
    "precision": "fp32",
    "device": "CPU",
    "dimension": 1024,
    "conversion_ms": round(conversion_ms, 3),
    "minimum_cosine_similarity": min_cosine,
    "maximum_absolute_error": max_error,
    "model_path": str(xml_path),
}

report_path = OUTPUT / "conversion_report.json"

report_path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

if min_cosine < 0.9999:
    raise RuntimeError("OpenVINO parity check failed")

print("\nOPENVINO EMBEDDING CONVERSION SUCCESS")
print("Report:", report_path)
