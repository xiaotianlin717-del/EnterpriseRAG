
from time import perf_counter
from math import isfinite

from backend.app.core.logger import get_logger

from backend.app.reranker.client import (
    get_reranker_client,
    RerankerClientError,
)


logger = get_logger("services.rerank")


class RerankServiceError(Exception):
    """重排序服务异常"""
    pass


def rerank_chunks(
    query: str,
    chunks: list[dict],
    top_k: int = 5,
) -> list[dict]:
    """
    使用 BGE-Reranker 对 RRF 候选结果进行精排。

    流程：
    1. 校验查询参数
    2. 校验候选文本块
    3. 获取 Reranker 单例
    4. 计算 Query-Document 相关性分数
    5. 按相关性降序排序
    6. 返回最终 Top-K

    Args:
        query: 用户查询内容
        chunks: RRF 融合后的候选文本块
        top_k: 最终返回数量

    Returns:
        精排后的文本块列表
    """

    total_start = perf_counter()

    # ==========================================
    # 1. 参数校验
    # ==========================================

    if not isinstance(query, str) or not query.strip():
        raise ValueError("query 不能为空")

    if top_k <= 0:
        raise ValueError("top_k 必须大于 0")

    if not chunks:
        return []

    if not isinstance(chunks, list):
        raise ValueError("chunks 必须为列表")

    # ==========================================
    # 2. 候选文本校验
    # ==========================================

    for index, item in enumerate(chunks):

        if not isinstance(item, dict):
            raise RerankServiceError(
                f"第 {index} 个候选文本块格式异常"
            )

        content = item.get("content")

        if not isinstance(content, str) or not content.strip():
            raise RerankServiceError(
                f"第 {index} 个候选文本块内容为空"
            )

    logger.info(
        "[Reranker] Started | query_length=%d | candidates=%d | top_k=%d",
        len(query),
        len(chunks),
        top_k,
    )

    try:

        # ==========================================
        # 3. 获取 Reranker 单例
        # ==========================================

        stage_start = perf_counter()

        reranker = get_reranker_client()

        logger.info(
            "[Reranker] Client initialized | elapsed_ms=%.2f",
            (perf_counter() - stage_start) * 1000,
        )

        # ==========================================
        # 4. 提取候选文本
        # ==========================================

        documents = [
            item["content"]
            for item in chunks
        ]

        # ==========================================
        # 5. 计算相关性分数
        # ==========================================

        stage_start = perf_counter()

        scores = reranker.compute_scores(
            query=query,
            documents=documents,
        )

        elapsed_ms = (
            perf_counter() - stage_start
        ) * 1000

        logger.info(
            "[Reranker] Scoring completed | "
            "candidates=%d | elapsed_ms=%.2f",
            len(documents),
            elapsed_ms,
        )

        # ==========================================
        # 6. 返回结果数量校验
        # ==========================================

        if len(scores) != len(chunks):
            raise RerankServiceError(
                f"Reranker 分数数量异常："
                f"chunks={len(chunks)}, scores={len(scores)}"
            )

        # ==========================================
        # 7. 分数有效性校验
        # ==========================================

        normalized_scores = []

        for score in scores:

            score = float(score)

            if not isfinite(score):
                raise RerankServiceError(
                    "Reranker 返回了无效分数"
                )

            normalized_scores.append(score)

        # ==========================================
        # 8. 按相关性降序排序
        # ==========================================

        ranked = sorted(
            zip(chunks, normalized_scores),
            key=lambda item: item[1],
            reverse=True,
        )

        # ==========================================
        # 9. 提取最终 Top-K
        # ==========================================

        results = []

        for chunk, score in ranked[:top_k]:

            result = dict(chunk)

            # 保存精排分数，供内部调试
            result["_rerank_score"] = score

            results.append(result)

        # ==========================================
        # 10. 记录统计信息
        # ==========================================

        total_elapsed = (
            perf_counter() - total_start
        ) * 1000

        logger.info(
            "[Reranker] Completed | "
            "input=%d | "
            "output=%d | "
            "top_score=%.4f | "
            "total_ms=%.2f",
            len(chunks),
            len(results),
            results[0]["_rerank_score"] if results else 0.0,
            total_elapsed,
        )

        return results

    except RerankerClientError as exc:

        logger.exception(
            "[Reranker] Model inference failed"
        )

        raise RerankServiceError(
            f"Reranker 精排失败: {exc}"
        ) from exc

    except RerankServiceError:
        raise

    except Exception as exc:

        logger.exception(
            "[Reranker] Service execution failed"
        )

        raise RerankServiceError(
            f"重排序服务异常: {exc}"
        ) from exc
