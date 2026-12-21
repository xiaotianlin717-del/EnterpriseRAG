
from math import isfinite
from time import perf_counter

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.logger import get_logger
from backend.app.db.models import Document

from backend.app.services.document_ingestion import (
    get_embedding_client,
    get_vector_store,
)

from backend.app.services.bm25_retrieval import (
    retrieve_bm25_chunks,
)

from backend.app.services.rerank_service import (
    rerank_chunks,
)


logger = get_logger("services.retrieval")


class RetrievalError(Exception):
    """RAG 检索异常"""
    pass


# ==========================================
# 1. 检索参数
# ==========================================

RRF_K = 60

RETRIEVAL_MULTIPLIER = 3

MIN_CANDIDATE_K = 10


# ==========================================
# 2. RRF 混合检索融合
# ==========================================

def _rrf_fusion(
    dense_results: list[dict],
    bm25_results: list[dict],
    top_k: int,
) -> list[dict]:
    """
    使用 Reciprocal Rank Fusion 融合 Dense 和 BM25。

    RRF(d) = Σ 1 / (RRF_K + rank(d))

    同一 Chunk 在 Dense 与 BM25 中分别贡献一次分数；
    同一通道内的重复 Chunk 只贡献一次。结果按分数降序排列，
    同分时保留首次出现的顺序。
    """

    if (
        isinstance(top_k, bool)
        or not isinstance(top_k, int)
        or top_k <= 0
    ):
        raise RetrievalError("top_k 必须为正整数")

    fused: dict[str, dict] = {}
    seen: dict[str, set[str]] = {
        "dense": set(),
        "bm25": set(),
    }

    def add_result(
        item: dict,
        rank: int,
        source: str,
    ) -> None:
        if not isinstance(item, dict):
            raise RetrievalError(
                f"{source} 返回了无效检索结果项"
            )

        raw_chunk_id = item.get("chunk_id")
        if raw_chunk_id is None:
            raise RetrievalError(
                f"{source} 返回了无效 chunk_id"
            )

        chunk_id = str(raw_chunk_id).strip()
        if not chunk_id:
            raise RetrievalError(
                f"{source} 返回了无效 chunk_id"
            )

        # 同一检索通道内，同一 Chunk 只累计一次。
        if chunk_id in seen[source]:
            return
        seen[source].add(chunk_id)

        required_fields = (
            "document_id",
            "filename",
            "chunk_index",
            "content",
        )
        for field in required_fields:
            if field not in item:
                raise RetrievalError(
                    f"{source} 检索结果缺少字段: {field}"
                )

        content = item["content"]
        if not isinstance(content, str) or not content.strip():
            raise RetrievalError(
                f"{source} 返回了空文本块: {chunk_id}"
            )

        if chunk_id not in fused:
            fused[chunk_id] = {
                "chunk_id": chunk_id,
                "document_id": item["document_id"],
                "filename": item["filename"],
                "chunk_index": item["chunk_index"],
                "content": content,
                "distance": 1.0,
                "similarity": 0.0,
                "_rrf_score": 0.0,
            }

        result = fused[chunk_id]
        result["_rrf_score"] += 1.0 / (RRF_K + rank)

        # Dense 通道提供的向量距离与相似度作为最终元数据。
        if source == "dense":
            try:
                distance = float(item["distance"])
                similarity = float(item["similarity"])
            except (KeyError, TypeError, ValueError) as exc:
                raise RetrievalError(
                    f"Dense 检索结果缺少有效 distance/similarity: {chunk_id}"
                ) from exc

            if not isfinite(distance) or not isfinite(similarity):
                raise RetrievalError(
                    f"Dense 返回了无效相似度: {chunk_id}"
                )

            result["distance"] = distance
            result["similarity"] = similarity

    for rank, item in enumerate(dense_results or [], start=1):
        add_result(item=item, rank=rank, source="dense")

    for rank, item in enumerate(bm25_results or [], start=1):
        add_result(item=item, rank=rank, source="bm25")

    ranked_results = sorted(
        fused.values(),
        key=lambda item: item["_rrf_score"],
        reverse=True,
    )

    results: list[dict] = []
    for item in ranked_results[:top_k]:
        result = dict(item)
        result.pop("_rrf_score", None)
        results.append(result)

    return results


# ==========================================
# 3. RAG 混合检索主流程
# ==========================================

def retrieve_chunks(
    db: Session,
    user_id: int,
    query: str,
    top_k: int = 5,
    min_similarity: float = 0.0,
) -> list[dict]:
    """
    企业级混合检索 + Reranker 精排。

    完整流程：

    1. BGE-M3 Query Embedding
    2. ChromaDB Dense 向量检索
    3. BM25 关键词检索
    4. RRF 混合结果融合
    5. BGE-Reranker 精细排序
    6. 返回最终 Top-K

    Args:
        db: SQLAlchemy 数据库 Session
        user_id: 当前用户 ID
        query: 用户查询
        top_k: 最终返回数量
        min_similarity: Dense 最低相似度阈值

    Returns:
        精排后的文本块列表
    """

    total_start = perf_counter()

    # ==========================================
    # 1. 参数校验
    # ==========================================

    if not isinstance(query, str) or not query.strip():
        raise ValueError("查询内容不能为空")

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k 必须为正整数")

    if not isinstance(user_id, int) or isinstance(user_id, bool):
        raise ValueError("user_id 必须为整数")

    try:
        min_similarity = float(min_similarity)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "min_similarity 必须为有效数字"
        ) from exc

    if not isfinite(min_similarity):
        raise ValueError(
            "min_similarity 必须为有限数字"
        )

    query = query.strip()

    # ==========================================
    # 2. 检索候选数量
    # ==========================================

    candidate_k = max(
        top_k * RETRIEVAL_MULTIPLIER,
        MIN_CANDIDATE_K,
    )

    logger.info(
        "[RAG] Retrieval started | "
        "user_id=%s | "
        "top_k=%s | "
        "candidate_k=%s | "
        "query_length=%s",
        user_id,
        top_k,
        candidate_k,
        len(query),
    )

    try:

        # ==========================================
        # 3. Dense 向量检索
        # ==========================================

        dense_results = []

        stage_start = perf_counter()

        vector_store = get_vector_store()

        vector_count = vector_store.count()

        logger.info(
            "[RAG] VectorStore initialized | "
            "elapsed_ms=%.2f | count=%s",
            (perf_counter() - stage_start) * 1000,
            vector_count,
        )

        if vector_count > 0:

            # --------------------------------------
            # 3.1 Query Embedding
            # --------------------------------------

            stage_start = perf_counter()

            embedding_client = get_embedding_client()

            query_embeddings = embedding_client.embed_texts(
                [query]
            )

            if not query_embeddings:
                raise RetrievalError(
                    "Query Embedding 返回空结果"
                )

            query_vector = query_embeddings[0]

            logger.info(
                "[RAG] Query embedding completed | "
                "elapsed_ms=%.2f",
                (perf_counter() - stage_start) * 1000,
            )

            # --------------------------------------
            # 3.2 ChromaDB Dense Search
            # --------------------------------------

            stage_start = perf_counter()

            matches = vector_store.search(
                query_embedding=query_vector,
                top_k=candidate_k,
                user_id=user_id,
            )

            matches = matches or []

            logger.info(
                "[RAG] Chroma search completed | "
                "elapsed_ms=%.2f | matches=%s",
                (perf_counter() - stage_start) * 1000,
                len(matches),
            )

            # --------------------------------------
            # 3.3 文档 ID 映射
            # --------------------------------------

            stage_start = perf_counter()

            document_ids = set()

            for item in matches:

                metadata = item.get("metadata") or {}

                try:
                    document_id = int(
                        metadata["document_id"]
                    )
                    document_ids.add(document_id)

                except (KeyError, TypeError, ValueError):
                    logger.warning(
                        "[RAG] Invalid document metadata, skipped"
                    )

            if document_ids:

                documents = db.scalars(
                    select(Document).where(
                        Document.id.in_(document_ids),
                        Document.user_id == user_id,
                    )
                ).all()

                document_map = {
                    document.id: document
                    for document in documents
                }

                # ----------------------------------
                # 3.4 构建 Dense 结果
                # ----------------------------------

                for item in matches:

                    metadata = item.get("metadata") or {}

                    try:

                        document_id = int(
                            metadata["document_id"]
                        )

                        chunk_index = int(
                            metadata["chunk_index"]
                        )

                        document = document_map.get(
                            document_id
                        )

                        if document is None:
                            continue

                        distance = float(
                            item["distance"]
                        )

                        if not isfinite(distance):
                            continue

                        # 适用于当前 ChromaDB
                        # Cosine Distance 配置
                        similarity = 1.0 - distance

                        if similarity < min_similarity:
                            continue

                        content = item["content"]

                        if (
                            not isinstance(content, str)
                            or not content.strip()
                        ):
                            continue

                        dense_results.append({

                            "chunk_id": str(
                                item["chunk_id"]
                            ),

                            "document_id": document_id,

                            "filename": document.original_filename,

                            "chunk_index": chunk_index,

                            "content": content,

                            "distance": distance,

                            "similarity": similarity,

                        })

                    except (
                        KeyError,
                        TypeError,
                        ValueError,
                    ):

                        logger.warning(
                            "[RAG] Invalid Dense result, skipped"
                        )

                        continue

            logger.info(
                "[RAG] Document mapping completed | "
                "elapsed_ms=%.2f | results=%s",
                (perf_counter() - stage_start) * 1000,
                len(dense_results),
            )

        else:

            logger.info(
                "[RAG] VectorStore is empty, "
                "skipping Dense retrieval"
            )

        # ==========================================
        # 4. BM25 关键词检索
        # ==========================================

        stage_start = perf_counter()

        bm25_results = retrieve_bm25_chunks(
            db=db,
            user_id=user_id,
            query=query,
            top_k=candidate_k,
        )

        bm25_results = bm25_results or []

        logger.info(
            "[RAG] BM25 completed | "
            "elapsed_ms=%.2f | results=%s",
            (perf_counter() - stage_start) * 1000,
            len(bm25_results),
        )

        # ==========================================
        # 5. RRF 混合融合
        # ==========================================

        stage_start = perf_counter()

        candidates = _rrf_fusion(
            dense_results=dense_results,
            bm25_results=bm25_results,
            top_k=candidate_k,
        )

        logger.info(
            "[RAG] RRF fusion completed | "
            "elapsed_ms=%.2f | "
            "dense=%s | "
            "bm25=%s | "
            "candidates=%s",
            (perf_counter() - stage_start) * 1000,
            len(dense_results),
            len(bm25_results),
            len(candidates),
        )

        # ==========================================
        # 6. 空结果处理
        # ==========================================

        if not candidates:

            logger.info(
                "[RAG] No candidates found | "
                "total_ms=%.2f",
                (perf_counter() - total_start) * 1000,
            )

            return []

        # ==========================================
        # 7. BGE-Reranker 精排
        # ==========================================

        stage_start = perf_counter()

        results = rerank_chunks(
            query=query,
            chunks=candidates,
            top_k=top_k,
        )

        logger.info(
            "[RAG] Reranker completed | "
            "elapsed_ms=%.2f | "
            "candidates=%s | "
            "results=%s",
            (perf_counter() - stage_start) * 1000,
            len(candidates),
            len(results),
        )

        # ==========================================
        # 8. 清理内部调试字段
        # ==========================================

        for item in results:

            item.pop(
                "_rerank_score",
                None,
            )

            item.pop(
                "_rrf_score",
                None,
            )

        # ==========================================
        # 9. 检索完成
        # ==========================================

        logger.info(
            "[RAG] Retrieval completed | "
            "user_id=%s | "
            "dense=%s | "
            "bm25=%s | "
            "final_results=%s | "
            "total_ms=%.2f",
            user_id,
            len(dense_results),
            len(bm25_results),
            len(results),
            (perf_counter() - total_start) * 1000,
        )

        return results

    except RetrievalError:
        raise

    except Exception as exc:

        logger.exception(
            "[RAG] Retrieval failed | user_id=%s",
            user_id,
        )

        raise RetrievalError(
            f"混合检索失败: {exc}"
        ) from exc
