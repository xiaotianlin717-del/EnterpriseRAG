"""Golden dataset builder for EnterpriseRAG (Task 8.5).

Reads the self-contained corpus under ``golden_dataset/corpus``, splits each
document with the production text splitter, and grounds every annotated query
to the real chunk identifiers that contain its answer anchor(s). The resulting
``golden_dataset.jsonl`` is therefore consistent with the actual chunking.

Run:
    python -m backend.evaluation.golden_dataset.build_dataset
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from backend.app.services.text_splitter import RecursiveCharacterTextSplitter

ROOT = Path(__file__).resolve().parent
CORPUS_DIR = ROOT / "corpus"
DATASET_PATH = ROOT / "golden_dataset.jsonl"
META_PATH = ROOT / "dataset_meta.json"

DATASET_VERSION = "1.0.0"
CHUNK_SIZE = 200
CHUNK_OVERLAP = 40

# ---------------------------------------------------------------------------
# Query specifications. ``anchors`` locate the relevant chunk(s) in the corpus.
# The first anchor carries grade 3, remaining anchors carry grade 2.
# ``rewritten_query`` is an offline, deterministic rewrite used by strategy F/G.
# ---------------------------------------------------------------------------
SPECS: list[dict[str, Any]] = [
    # --- factual ---
    {"id": "Q001", "q": "EnterpriseRAG 后端使用什么 Web 框架？", "a": "FastAPI", "anchors": ["FastAPI"], "cat": "factual", "diff": "easy"},
    {"id": "Q002", "q": "BM25 检索的 k1 和 b 参数分别是多少？", "a": "k1=1.5，b=0.75", "anchors": ["k1=1.5"], "cat": "factual", "diff": "easy"},
    {"id": "Q003", "q": "RRF 融合的常数 k 是多少？", "a": "60", "anchors": ["k=60"], "cat": "factual", "diff": "medium"},
    {"id": "Q004", "q": "BGE-M3 输出的向量维度是多少？", "a": "1024 维", "anchors": ["1024 维"], "cat": "factual", "diff": "easy"},
    {"id": "Q005", "q": "公司规定的工作时间是几点到几点？", "a": "9:00-18:00", "anchors": ["9:00-18:00"], "cat": "factual", "diff": "easy"},
    {"id": "Q006", "q": "员工每年有多少天带薪年假？", "a": "10 天", "anchors": ["10 天带薪年假"], "cat": "factual", "diff": "easy"},
    {"id": "Q007", "q": "差旅报销中一线城市住宿标准是多少？", "a": "每晚不超过 600 元", "anchors": ["每晚 600 元"], "cat": "factual", "diff": "medium"},
    {"id": "Q008", "q": "登录令牌 JWT 的有效期是多久？", "a": "2 小时", "anchors": ["JWT 的有效期为 2 小时"], "cat": "factual", "diff": "easy"},
    {"id": "Q009", "q": "系统账号密码最少多少位？", "a": "至少 12 位", "anchors": ["12 位"], "cat": "factual", "diff": "easy"},
    {"id": "Q010", "q": "后端和前端默认监听端口分别是多少？", "a": "后端 8000，前端 5173", "anchors": ["8000 端口", "5173 端口"], "cat": "factual", "diff": "medium"},
    {"id": "Q011", "q": "单个上传文件最大是多少？", "a": "20MB", "anchors": ["20MB"], "cat": "factual", "diff": "easy"},
    {"id": "Q012", "q": "每个用户最多可以创建几个知识库？", "a": "10 个", "anchors": ["10 个知识库"], "cat": "factual", "diff": "easy"},
    # --- semantic ---
    {"id": "Q013", "q": "忘记打卡迟到会有什么处罚？", "a": "30 分钟内记迟到，超过 30 分钟记旷工半天，单月超 3 次取消全勤奖", "anchors": ["30 分钟以内"], "cat": "semantic", "diff": "medium", "rw": "上班迟到 30 分钟以内 迟到 超过 30 分钟 旷工半天 全勤奖"},
    {"id": "Q014", "q": "出差住酒店能报销多少住宿费？", "a": "一线城市不超过每晚 600 元", "anchors": ["每晚 600 元"], "cat": "semantic", "diff": "medium", "rw": "差旅费用 住宿标准 一线城市 每晚 600 元"},
    {"id": "Q015", "q": "怎么防止账号被盗用？", "a": "密码至少 12 位并每 90 天更换、禁止在公共 Wi-Fi 处理客户数据", "anchors": ["每 90 天更换"], "cat": "semantic", "diff": "medium", "rw": "账号密码 12 位 90 天更换 公共 Wi-Fi 客户敏感数据"},
    {"id": "Q016", "q": "系统如何保证回答能追溯到原文？", "a": "答案附带来源引用，展示引用文档名称与文本块", "anchors": ["来源引用"], "cat": "semantic", "diff": "medium", "rw": "答案 来源引用 引用文档 名称 文本块 核对原文"},
    # --- multi_keyword ---
    {"id": "Q017", "q": "OpenVINO Reranker 精度 fp32 运行在什么设备？", "a": "BGE-Reranker-v2-m3 通过 OpenVINO 部署到 Intel Iris Xe 集成显卡，fp32", "anchors": ["OpenVINO", "fp32"], "cat": "multi_keyword", "diff": "hard", "rw": "BGE-Reranker-v2-m3 OpenVINO Intel Iris Xe GPU fp32"},
    {"id": "Q018", "q": "ChromaDB 存储的 BGE-M3 向量维度是多少？", "a": "BGE-M3 输出 1024 维向量，由 ChromaDB 持久化存储", "anchors": ["ChromaDB", "1024 维"], "cat": "multi_keyword", "diff": "medium", "rw": "BGE-M3 ChromaDB 向量 1024 维"},
    {"id": "Q019", "q": "报销超过 5000 元需要谁审批？", "a": "超过 5000 元还需部门总监审批", "anchors": ["超过 5000 元"], "cat": "multi_keyword", "diff": "medium", "rw": "报销 5000 元 审批 部门总监"},
    # --- long_document ---
    {"id": "Q020", "q": "混合检索候选集大小如何确定，精排用什么模型，默认返回多少条结果？", "a": "候选集取 top_k 的 3 倍且最小 10；精排用 BGE-Reranker-v2-m3；默认 top_k=5", "anchors": ["3 倍", "BGE-Reranker-v2-m3", "top_k=5"], "cat": "long_document", "diff": "hard"},
    {"id": "Q021", "q": "请完整说明信息安全规范中口令、Wi-Fi、数据分级和日志的要求", "a": "口令至少 12 位每 90 天更换；禁止公共 Wi-Fi 处理客户数据；数据分四级密级；日志脱敏后保留至少 6 个月", "anchors": ["12 位", "公共 Wi-Fi", "四个密级", "6 个月"], "cat": "long_document", "diff": "hard"},
    # --- multi_document ---
    {"id": "Q022", "q": "系统支持哪些文件格式，上传文件在安全上有什么要求？", "a": "支持 PDF/DOCX/TXT/MD；上传文件须经过病毒扫描后才能进入解析流程", "anchors": {"DOC06": ["PDF、DOCX、TXT"], "DOC04": ["病毒扫描"]}, "cat": "multi_document", "diff": "hard"},
    {"id": "Q023", "q": "后端默认端口是多少，同时登录令牌有效期是多久？", "a": "后端默认 8000 端口；JWT 有效期 2 小时", "anchors": {"DOC05": ["8000 端口"], "DOC04": ["JWT 的有效期为 2 小时"]}, "cat": "multi_document", "diff": "hard"},
    {"id": "Q024", "q": "请假需要提前多久申请，报销需要多少天内提交？", "a": "请假至少提前 1 个工作日在 OA 提交；报销须在费用发生后 15 个工作日内提交", "anchors": {"DOC02": ["提前 1 个工作日"], "DOC03": ["15 个工作日内"]}, "cat": "multi_document", "diff": "hard"},
    # --- ambiguous ---
    {"id": "Q025", "q": "怎么报销？", "a": "费用发生后 15 个工作日内提交并上传电子发票；≤5000 元部门经理审批，超过 5000 元还需部门总监审批", "anchors": ["15 个工作日内", "超过 5000 元"], "cat": "ambiguous", "diff": "hard", "rw": "费用报销 流程 15 个工作日 电子发票 审批"},
    {"id": "Q026", "q": "迟到怎么办？", "a": "迟到 30 分钟内记迟到，超过 30 分钟按旷工半天处理，单月迟到超过 3 次取消全勤奖", "anchors": ["30 分钟以内", "超过 3 次"], "cat": "ambiguous", "diff": "medium", "rw": "迟到 30 分钟内 超过 30 分钟 旷工 全勤奖"},
    # --- no_answer ---
    {"id": "Q027", "q": "公司年会的抽奖规则是什么？", "a": "未在知识库中找到依据", "anchors": [], "cat": "no_answer", "diff": "easy"},
    {"id": "Q028", "q": "2026 年公司股票期权计划的具体条款是什么？", "a": "未在知识库中找到依据", "anchors": [], "cat": "no_answer", "diff": "medium"},
    # --- multi_turn ---
    {"id": "Q029", "q": "那超过 5000 元需要谁审批？", "a": "部门总监审批", "anchors": ["超过 5000 元"], "cat": "multi_turn", "diff": "medium",
     "history": [{"role": "user", "content": "报销需要多少天内提交？"}, {"role": "assistant", "content": "费用发生后 15 个工作日内提交。"}],
     "rw": "报销 超过 5000 元 部门总监 审批"},
    {"id": "Q030", "q": "JWT 令牌有效期呢？", "a": "2 小时", "anchors": ["JWT 的有效期为 2 小时"], "cat": "multi_turn", "diff": "easy",
     "history": [{"role": "user", "content": "密码有什么要求？"}, {"role": "assistant", "content": "密码至少 12 位且每 90 天更换。"}]},
]

TEST_IDS = {"Q004", "Q008", "Q012", "Q015", "Q018", "Q021", "Q023", "Q026", "Q028", "Q030"}


def load_corpus() -> dict[str, dict[str, str]]:
    docs: dict[str, dict[str, str]] = {}
    for path in sorted(CORPUS_DIR.glob("*.md")):
        doc_id = path.stem.split("_", 1)[0]
        docs[doc_id] = {"title": path.stem.split("_", 1)[1] if "_" in path.stem else path.stem,
                        "text": path.read_text(encoding="utf-8"), "file": path.name}
    return docs


def build_chunks(docs: dict[str, dict[str, str]]) -> list[dict[str, Any]]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks: list[dict[str, Any]] = []
    for doc_id, info in docs.items():
        parts = splitter.split_text(info["text"])
        for idx, part in enumerate(parts):
            chunks.append({
                "chunk_id": f"{doc_id}#c{idx}",
                "doc_id": doc_id,
                "chunk_index": idx,
                "content": part,
            })
    return chunks


def _find_chunks(chunks: list[dict[str, Any]], anchor: str) -> list[str]:
    exact = [c["chunk_id"] for c in chunks if anchor in c["content"]]
    if exact:
        return exact
    # Boundary fallback: pick the chunk sharing the longest character run.
    best_id, best_len = None, 0
    for c in chunks:
        common = 0
        for size in range(len(anchor), 0, -1):
            if any(anchor[i:i + size] in c["content"] for i in range(0, len(anchor) - size + 1)):
                common = size
                break
        if common > best_len:
            best_len, best_id = common, c["chunk_id"]
    if best_id and best_len >= max(4, len(anchor) // 2):
        return [best_id]
    return []


def _resolve_anchors(spec: dict[str, Any], chunks: list[dict[str, Any]]) -> dict[str, int]:
    anchors = spec["anchors"]
    grades: dict[str, int] = {}
    if isinstance(anchors, dict):
        flat: list[str] = []
        for doc_anchors in anchors.values():
            flat.extend(doc_anchors)
    else:
        flat = list(anchors)
    for idx, anchor in enumerate(flat):
        grade = 3 if idx == 0 else 2
        for chunk_id in _find_chunks(chunks, anchor):
            grades[chunk_id] = max(grades.get(chunk_id, 0), grade)
    return grades


def main() -> None:
    docs = load_corpus()
    chunks = build_chunks(docs)
    by_id = {c["chunk_id"]: c for c in chunks}

    records: list[dict[str, Any]] = []
    missing_anchor: list[tuple[str, str]] = []

    for spec in SPECS:
        anchors = spec["anchors"]
        if isinstance(anchors, dict):
            flat_anchors = [a for v in anchors.values() for a in v]
        else:
            flat_anchors = list(anchors)
        # Verify anchors resolved.
        for anchor in flat_anchors:
            if not _find_chunks(chunks, anchor):
                missing_anchor.append((spec["id"], anchor))

        grades = _resolve_anchors(spec, chunks)
        relevant_chunk_ids = sorted(grades, key=lambda cid: (-grades[cid], cid))
        relevant_doc_ids = sorted({by_id[cid]["doc_id"] for cid in relevant_chunk_ids})
        answerable = bool(relevant_chunk_ids) if spec["cat"] != "no_answer" else False
        max_grade = max(grades.values()) if grades else 0

        record: dict[str, Any] = {
            "query_id": spec["id"],
            "query": spec["q"],
            "expected_answer": spec["a"],
            "relevant_doc_ids": relevant_doc_ids,
            "relevant_chunk_ids": relevant_chunk_ids,
            "relevant_chunk_grades": grades,
            "relevance_grade": max_grade,
            "category": spec["cat"],
            "difficulty": spec["diff"],
            "source": "golden_dataset/corpus",
            "answerable": answerable,
            "history": spec.get("history", []),
            "rewritten_query": spec.get("rw"),
            "split": "test" if spec["id"] in TEST_IDS else "dev",
        }
        records.append(record)

    if missing_anchor:
        raise SystemExit(f"Unresolved anchors: {missing_anchor}")

    with DATASET_PATH.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    cat_counts = Counter(r["category"] for r in records)
    split_counts = Counter(r["split"] for r in records)
    doc_chunk_counts = Counter(c["doc_id"] for c in chunks)
    meta = {
        "dataset_version": DATASET_VERSION,
        "chunking": {"chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP,
                     "splitter": "RecursiveCharacterTextSplitter"},
        "documents": list(docs.keys()),
        "chunk_count": len(chunks),
        "chunks_per_doc": dict(sorted(doc_chunk_counts.items())),
        "query_count": len(records),
        "category_counts": dict(sorted(cat_counts.items())),
        "split_counts": dict(sorted(split_counts.items())),
        "answerable_count": sum(1 for r in records if r["answerable"]),
        "generated_by": "golden_dataset/build_dataset.py",
    }
    META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
