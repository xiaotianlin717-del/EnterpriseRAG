"""Original PyTorch vs OpenVINO reranker parity (Task 8.4)."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification

ROOT = Path(__file__).resolve().parents[2]
from backend.app.core.hf_tokenizer import load_local_tokenizer
from backend.app.reranker.openvino_backend import OpenVINOReranker

MODEL_ID = "BAAI/bge-reranker-v2-m3"
QUERY = "企业知识库如何做混合检索？"
PASSAGES = [
    "系统采用 BM25 与向量检索的混合策略，并使用 RRF 进行结果融合。",
    "用户登录后可以上传文档，系统会自动解析并切分为语义块。",
    "OpenVINO 将 BGE-M3 与 BGE-Reranker 部署在 Intel GPU 上以降低延迟。",
    "答案生成后附带来源引用，可追溯到实际检索到的文档块。",
]
MAX_LEN = 128


def torch_logits() -> list[float]:
    tok = load_local_tokenizer(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID, local_files_only=True,
    ).eval()
    enc = tok(
        [[QUERY, p] for p in PASSAGES],
        padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt",
    )
    with torch.no_grad():
        out = model(**enc).logits.view(-1)
    return [float(x) for x in out]


def ov_logits() -> list[float]:
    rr = OpenVINOReranker(str(ROOT / "models/openvino/bge-reranker-v2-m3-fp32"), "GPU", "f32")
    pairs = [[QUERY, p] for p in PASSAGES]
    return [float(x) for x in rr.compute_score(pairs, batch_size=8, max_length=MAX_LEN, normalize=False)]


def main() -> None:
    pt = torch_logits()
    ov = ov_logits()
    diffs = [abs(a - b) for a, b in zip(pt, ov)]
    result = {
        "model": MODEL_ID,
        "max_length": MAX_LEN,
        "torch_logits": [round(x, 5) for x in pt],
        "openvino_logits": [round(x, 5) for x in ov],
        "max_abs_diff": round(max(diffs), 6),
        "mean_abs_diff": round(sum(diffs) / len(diffs), 6),
        "rank_torch": _rank(pt),
        "rank_openvino": _rank(ov),
        "rank_match": _rank(pt) == _rank(ov),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


def _rank(vals: list[float]) -> list[int]:
    order = sorted(range(len(vals)), key=lambda i: vals[i], reverse=True)
    rank = [0] * len(vals)
    for pos, i in enumerate(order):
        rank[i] = pos
    return rank


if __name__ == "__main__":
    main()
