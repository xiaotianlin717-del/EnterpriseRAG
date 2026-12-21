"""Task 8.4 model & tokenizer deep audit.

Verifies the real runtime environment and exercises the BGE-M3 tokenizer and
BGE-Reranker OpenVINO backend across the required input categories, batches and
precision variants. All numbers are produced from the actual local models under
``models/openvino``.

Run:
    .\.venv-openvino\Scripts\python.exe -m backend.evaluation.task8_4_audit \
        --out backend/evaluation/performance_results/task8_4
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parents[2]
RERANKER_DIR = ROOT / "models/openvino/bge-reranker-v2-m3-fp32"
RERANKER_INT8_DIR = ROOT / "models/openvino/bge-reranker-v2-m3-int8"

# Input battery across the required categories.
CASES: dict[str, str] = {
    "chinese": "企业知识库检索增强生成系统如何保证答案的可追溯性？",
    "english": "How does the retrieval augmented generation pipeline cite its sources?",
    "mixed": "OpenVINO 在 Intel Iris Xe GPU 上的 fp32 推理性能如何?",
    "special_chars": "价格￥1,299.00 → 折扣 15% ©2026 #RAG@test\t(line-break)…★",
    "long_text": ("检索增强生成" * 400),
    "empty": "   ",
}

# A realistic query/passage pair for reranker scoring.
AUDIT_QUERY = "企业知识库如何做混合检索？"
AUDIT_PASSAGES = [
    "系统采用 BM25 与向量检索的混合策略，并使用 RRF 进行结果融合。",
    "用户登录后可以上传文档，系统会自动解析并切分为语义块。",
    "OpenVINO 将 BGE-M3 与 BGE-Reranker 部署在 Intel GPU 上以降低延迟。",
    "答案生成后附带来源引用，可追溯到实际检索到的文档块。",
]


def env_versions() -> dict[str, Any]:
    import importlib.metadata as md

    names = [
        "transformers", "tokenizers", "peft", "openvino", "optimum",
        "optimum-intel", "torch", "numpy", "FlagEmbedding", "sentencepiece",
    ]
    versions: dict[str, Any] = {}
    for name in names:
        try:
            versions[name] = md.version(name)
        except md.PackageNotFoundError:
            versions[name] = None
    return versions


def tokenizer_audit(tok) -> dict[str, Any]:
    properties = {
        "class": type(tok).__name__,
        "vocab_size": tok.vocab_size,
        "model_max_length": tok.model_max_length,
        "special_tokens": {
            "bos": tok.bos_token, "eos": tok.eos_token, "pad": tok.pad_token,
            "cls": tok.cls_token, "sep": tok.sep_token, "unk": tok.unk_token,
            "mask": tok.mask_token,
        },
    }
    results: list[dict[str, Any]] = []
    for name, text in CASES.items():
        started = time.perf_counter()
        enc = tok(
            text,
            add_special_tokens=True,
            truncation=True,
            max_length=8192,
            return_tensors=None,
        )
        ids = enc["input_ids"]
        decode_ok = None
        if name != "empty":
            decoded = tok.decode(ids, skip_special_tokens=True)
            decode_ok = decoded.strip() != ""
        results.append({
            "case": name,
            "input_chars": len(text),
            "token_count": len(ids),
            "truncated": len(ids) >= 8192,
            "roundtrip_nonempty": decode_ok,
            "tokenize_ms": round((time.perf_counter() - started) * 1000, 3),
        })

    # Long-text truncation behavior at a small budget.
    long_text = CASES["long_text"]
    trunc = tok(long_text, truncation=True, max_length=128)["input_ids"]
    results.append({
        "case": "long_text_trunc_128",
        "input_chars": len(long_text),
        "token_count": len(trunc),
        "truncated": len(trunc) == 128,
    })
    return {"properties": properties, "cases": results}


def openvino_device_info() -> dict[str, Any]:
    import openvino as ov

    core = ov.Core()
    info: dict[str, Any] = {}
    try:
        info["full_device_name"] = core.get_property("GPU", "FULL_DEVICE_NAME")
        raw = core.get_property("GPU", "DEVICE_LUID")
        info["device_luid"] = bytes(raw).hex() if isinstance(raw, (bytes, bytearray)) else str(raw)
        info["total_mem_bytes"] = int(core.get_property("GPU", "GPU_DEVICE_TOTAL_MEM_SIZE"))
    except Exception as exc:  # pragma: no cover - host dependent
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def reranker_audit() -> dict[str, Any]:
    from backend.app.reranker.openvino_backend import OpenVINOReranker

    out: dict[str, Any] = {}
    load_start = time.perf_counter()
    reranker = OpenVINOReranker(
        model_path=str(RERANKER_DIR), device="GPU", precision_hint="f32",
    )
    out["load_ms"] = round((time.perf_counter() - load_start) * 1000, 3)

    device_props = {}
    for prop in ("EXECUTION_DEVICES", "INFERENCE_PRECISION_HINT"):
        try:
            device_props[prop] = str(reranker.compiled_model.get_property(prop))
        except Exception:
            pass
    out["execution_device"] = device_props.get("EXECUTION_DEVICES", "unknown")
    out["precision_property"] = device_props.get("INFERENCE_PRECISION_HINT", "unknown")

    pairs = [[AUDIT_QUERY, p] for p in AUDIT_PASSAGES]

    # Single-item latency.
    single_start = time.perf_counter()
    single_scores = reranker.compute_score(pairs, batch_size=1, max_length=128)
    out["single_ms"] = round((time.perf_counter() - single_start) * 1000, 3)

    # Batch battery.
    batch_results = []
    for bs in (1, 4, 8, 16):
        started = time.perf_counter()
        scores = reranker.compute_score(pairs, batch_size=bs, max_length=128)
        elapsed = round((time.perf_counter() - started) * 1000, 3)
        batch_results.append({
            "batch_size": bs,
            "elapsed_ms": elapsed,
            "scores": [round(float(s), 6) for s in scores],
            "monotonic_match": _rank(scores) == _rank(single_scores),
        })
    out["batch_results"] = batch_results
    out["reference_scores"] = [round(float(s), 6) for s in single_scores]
    return out


def _rank(values) -> list[int]:
    order = sorted(range(len(values)), key=lambda i: values[i], reverse=True)
    rank = [0] * len(values)
    for position, index in enumerate(order):
        rank[index] = position
    return rank


def int8_parity() -> dict[str, Any] | None:
    if not (RERANKER_INT8_DIR / "openvino_model.xml").exists():
        return None
    from backend.app.reranker.openvino_backend import OpenVINOReranker

    pairs = [[AUDIT_QUERY, p] for p in AUDIT_PASSAGES]
    fp32 = OpenVINOReranker(str(RERANKER_DIR), "GPU", "f32").compute_score(pairs, 8, 128)
    try:
        int8 = OpenVINOReranker(str(RERANKER_INT8_DIR), "GPU", "f32").compute_score(pairs, 8, 128)
    except Exception as exc:  # pragma: no cover
        return {"error": f"{type(exc).__name__}: {exc}"}
    diffs = [abs(float(a) - float(b)) for a, b in zip(fp32, int8)]
    return {
        "fp32_scores": [round(float(s), 6) for s in fp32],
        "int8_scores": [round(float(s), 6) for s in int8],
        "max_abs_diff": round(max(diffs), 6),
        "mean_abs_diff": round(sum(diffs) / len(diffs), 6),
        "rank_match": _rank(fp32) == _rank(int8),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "backend/evaluation/performance_results/task8_4")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "versions": env_versions(),
        "openvino_device": openvino_device_info(),
    }

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(RERANKER_DIR), local_files_only=True)
    report["tokenizer"] = tokenizer_audit(tok)
    report["reranker"] = reranker_audit()
    report["int8_parity"] = int8_parity()

    target = args.out / "task8_4_audit.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
