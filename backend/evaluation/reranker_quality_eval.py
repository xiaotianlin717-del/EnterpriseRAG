import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

from backend.app.reranker.client import get_reranker_client

OUTPUT = Path(
    "backend/evaluation/performance_results/"
    "reranker_quality_128_vs_256.json"
)

FILLER = "这里介绍企业系统的基本操作和常见注意事项。" * 30

CASES = [
    {
        "query": "什么是 RAG 混合检索？",
        "docs": [
            ("混合检索结合向量相似度与 BM25 关键词检索，并通过 RRF 融合排序。", 2),
            ("RAG 使用外部知识辅助大语言模型生成回答。", 1),
            ("数据库事务保证数据操作的一致性。", 0),
            ("GPU 可以加速神经网络推理。", 0),
            ("BM25 根据词频等因素计算文档相关性。", 1),
            ("前端页面通过路由切换不同视图。", 0),
        ],
    },
    {
        "query": "如何提高企业知识库的检索准确率？",
        "docs": [
            ("使用高质量分块、混合检索和 Reranker 精排，可以提升相关文档排名。", 2),
            ("调整文档切分策略有助于保留语义上下文。", 1),
            ("修改网站主题颜色可以提升视觉体验。", 0),
            ("给服务器增加散热风扇能够降低设备温度。", 0),
            ("构建带相关性标注的评估集，可以优化检索参数。", 1),
            ("定期更新办公软件界面图标。", 0),
        ],
    },
    {
        "query": "什么是向量数据库？",
        "docs": [
            ("向量数据库存储高维向量，支持近似最近邻搜索和相似度检索。", 2),
            ("Embedding 模型可以把文本转换成数字向量。", 1),
            ("关系型数据库使用 SQL 查询结构化数据。", 1),
            ("浏览器通过 HTTP 请求获取网页内容。", 0),
            ("图像压缩可以减少文件体积。", 0),
            ("企业可以通过权限系统管理员工账户。", 0),
        ],
    },
    {
        "query": "企业知识库怎样实现文档访问权限隔离？",
        "docs": [
            (FILLER + "知识库应按照用户和租户身份过滤检索结果，实现文档级访问权限隔离。", 2),
            ("检索服务应在查询阶段应用用户身份和文档访问权限过滤条件。", 2),
            ("多租户系统可以使用租户 ID 组织业务数据。", 1),
            ("文档可以转换为 PDF 格式进行归档。", 0),
            ("GPU 显存容量影响模型推理负载。", 0),
            ("前端可以通过 CSS 控制按钮的样式。", 0),
        ],
    },
]

def metrics(ranked_grades, all_grades, k=5):
    selected = ranked_grades[:k]

    relevant_total = sum(g > 0 for g in all_grades)
    relevant_found = sum(g > 0 for g in selected)

    recall = relevant_found / relevant_total if relevant_total else 0.0

    mrr = 0.0
    for position, grade in enumerate(selected, 1):
        if grade > 0:
            mrr = 1.0 / position
            break

    def dcg(grades):
        return sum(
            (2 ** grade - 1) / math.log2(index + 2)
            for index, grade in enumerate(grades)
        )

    ideal = dcg(sorted(all_grades, reverse=True)[:k])
    ndcg = dcg(selected) / ideal if ideal else 0.0

    return {
        "recall_at_5": recall,
        "mrr_at_5": mrr,
        "ndcg_at_5": ndcg,
    }

def evaluate(reranker, max_length):
    reranker.batch_size = 8
    reranker.max_length = max_length

    rows = []

    for case in CASES:
        documents = [text for text, _ in case["docs"]]
        grades = [grade for _, grade in case["docs"]]

        start = time.perf_counter()
        scores = reranker.compute_scores(case["query"], documents)
        elapsed_ms = (time.perf_counter() - start) * 1000

        if len(scores) != len(documents):
            raise RuntimeError("Reranker score count mismatch")

        if any(not math.isfinite(float(s)) for s in scores):
            raise RuntimeError("Invalid reranker score")

        order = sorted(
            range(len(documents)),
            key=lambda i: (-float(scores[i]), i),
        )

        ranked_grades = [grades[i] for i in order]

        rows.append({
            "query": case["query"],
            "ranked_indices": order,
            "latency_ms": round(elapsed_ms, 3),
            **metrics(ranked_grades, grades),
        })

    return rows

def summarize(rows):
    return {
        key: round(
            sum(row[key] for row in rows) / len(rows), 4
        )
        for key in (
            "recall_at_5",
            "mrr_at_5",
            "ndcg_at_5",
            "latency_ms",
        )
    }

def main():
    print("=== RERANKER LABELED QUALITY EVALUATION ===")

    reranker = get_reranker_client()

    original_batch = reranker.batch_size
    original_length = reranker.max_length

    try:
        # Warm up both configurations before measurement.
        for length in (256, 128):
            reranker.max_length = length
            reranker.batch_size = 8
            reranker.compute_scores(
                CASES[0]["query"],
                [CASES[0]["docs"][0][0]],
            )

        baseline = evaluate(reranker, 256)
        optimized = evaluate(reranker, 128)

    finally:
        reranker.batch_size = original_batch
        reranker.max_length = original_length

    result = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mode": "labeled_synthetic_reranker_quality",
        "case_count": len(CASES),
        "external_llm_calls": 0,
        "baseline_256": {
            "summary": summarize(baseline),
            "queries": baseline,
        },
        "optimized_128": {
            "summary": summarize(optimized),
            "queries": optimized,
        },
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nLength=256:", result["baseline_256"]["summary"])
    print("Length=128:", result["optimized_128"]["summary"])
    print("\nReport:", OUTPUT)
    print("RERANKER QUALITY EVALUATION COMPLETE")

if __name__ == "__main__":
    main()
