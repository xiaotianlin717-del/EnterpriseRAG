"""Diagnose the INT8 reranker collapse (Task 8.4 follow-up)."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parents[2]
from backend.app.reranker.openvino_backend import OpenVINOReranker

QUERY = "企业知识库如何做混合检索？"
PASSAGES = [
    "系统采用 BM25 与向量检索的混合策略，并使用 RRF 进行结果融合。",
    "用户登录后可以上传文档，系统会自动解析并切分为语义块。",
    "OpenVINO 将 BGE-M3 与 BGE-Reranker 部署在 Intel GPU 上以降低延迟。",
    "答案生成后附带来源引用，可追溯到实际检索到的文档块。",
]


def raw_logits(rr):
    pairs = [[QUERY, p] for p in PASSAGES]
    return rr.compute_score(pairs, batch_size=8, max_length=128, normalize=False)


def main():
    out = {}
    fp32 = OpenVINOReranker(str(ROOT / "models/openvino/bge-reranker-v2-m3-fp32"), "GPU", "f32")
    out["fp32_logits"] = [round(float(x), 5) for x in raw_logits(fp32)]

    for hint in ("f32", None):
        try:
            int8 = OpenVINOReranker(str(ROOT / "models/openvino/bge-reranker-v2-m3-int8"), "GPU", hint)
            out[f"int8_logits_hint_{hint}"] = [round(float(x), 5) for x in raw_logits(int8)]
        except Exception as exc:
            out[f"int8_logits_hint_{hint}"] = f"{type(exc).__name__}: {exc}"

    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
