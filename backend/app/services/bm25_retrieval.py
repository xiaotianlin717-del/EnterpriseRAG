
import re
import time
import threading

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import jieba

from rank_bm25 import BM25Okapi

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.logger import get_logger

from backend.app.db.models import (
    Document,
    DocumentChunk,
)


logger = get_logger("services.bm25_retrieval")


class BM25RetrievalError(Exception):
    """BM25 检索异常"""
    pass


# ==========================================
# 1. 缓存和算法配置
# ==========================================

CACHE_TTL_SECONDS = 600

MAX_CACHE_USERS = 128

BM25_K1 = 1.5

BM25_B = 0.75


# ==========================================
# 2. 分词配置
# ==========================================

TOKEN_PATTERN = re.compile(
    r"[a-z0-9_]+|[\u4e00-\u9fff]+"
)


# ==========================================
# 3. BM25 索引结构
# ==========================================

@dataclass
class BM25Index:
    """用户级 BM25 索引"""

    model: BM25Okapi | None

    rows: list[dict[str, Any]]

    created_at: float


# ==========================================
# 4. 用户级 LRU 缓存
# ==========================================

_bm25_cache: OrderedDict[int, BM25Index] = (
    OrderedDict()
)

_cache_lock = threading.RLock()


# ==========================================
# 5. 中文及英文混合分词
# ==========================================

def tokenize_text(text: str) -> list[str]:
    """
    中文和英文混合分词。

    处理流程：

    1. 文本统一转换为小写
    2. jieba 中文分词
    3. 英文、数字和下划线提取
    4. 过滤标点符号
    """

    if not isinstance(text, str) or not text.strip():
        return []

    words = jieba.lcut(
        text.lower(),
        HMM=True,
    )

    tokens = []

    for word in words:

        matched = TOKEN_PATTERN.findall(word)

        tokens.extend(matched)

    return tokens


# ==========================================
# 6. 缓存失效管理
# ==========================================

def invalidate_bm25_cache(
    user_id: int,
) -> None:
    """
    清除指定用户的 BM25 索引缓存。

    在以下场景调用：

    1. 上传新文档并完成解析
    2. 重新处理文档
    3. 删除文档
    4. 修改文档文本块
    """

    user_id = int(user_id)

    with _cache_lock:

        removed = _bm25_cache.pop(
            user_id,
            None,
        )

        if removed is not None:

            logger.info(
                "[BM25] Cache invalidated | user_id=%s",
                user_id,
            )


def clear_bm25_cache() -> None:
    """
    清空所有用户的 BM25 缓存。
    """

    with _cache_lock:

        count = len(_bm25_cache)

        _bm25_cache.clear()

        logger.info(
            "[BM25] All cache cleared | users=%d",
            count,
        )


def get_bm25_cache_stats() -> dict:
    """
    获取 BM25 缓存统计信息。
    """

    with _cache_lock:

        now = time.monotonic()

        users = list(_bm25_cache.keys())

        cache_details = []

        for user_id, index in _bm25_cache.items():

            age = now - index.created_at

            cache_details.append({

                "user_id": user_id,

                "chunk_count": len(index.rows),

                "age_seconds": round(age, 2),

                "remaining_ttl": round(
                    max(
                        CACHE_TTL_SECONDS - age,
                        0,
                    ),
                    2,
                ),

            })

        return {

            "cached_users": len(_bm25_cache),

            "max_cached_users": MAX_CACHE_USERS,

            "cache_ttl_seconds": CACHE_TTL_SECONDS,

            "users": users,

            "details": cache_details,

        }


# ==========================================
# 7. 构建用户级 BM25 索引
# ==========================================

def _build_user_index(
    db: Session,
    user_id: int,
) -> BM25Index:
    """
    从 SQL 数据库读取指定用户的全部文本块。

    构建过程：

    1. 查询用户文档
    2. 获取文档文本块
    3. 执行中文分词
    4. 构建 BM25 语料库
    5. 初始化 BM25Okapi
    """

    start_time = time.perf_counter()

    statement = (

        select(
            DocumentChunk,
            Document,
        )

        .join(
            Document,
            Document.id == DocumentChunk.document_id,
        )

        .where(
            Document.user_id == user_id
        )

        .order_by(
            DocumentChunk.id
        )

    )

    rows = db.execute(statement).all()

    corpus: list[list[str]] = []

    valid_rows: list[dict[str, Any]] = []

    # ======================================
    # 文本块分词
    # ======================================

    for chunk, document in rows:

        content = chunk.content

        if not isinstance(content, str):
            continue

        if not content.strip():
            continue

        tokens = tokenize_text(content)

        if not tokens:
            continue

        corpus.append(tokens)

        valid_rows.append({

            "chunk_id": str(chunk.id),

            "document_id": document.id,

            "filename": document.original_filename,

            "chunk_index": chunk.chunk_index,

            "content": content,

            # 保存 Token，避免重复分词
            "_tokens": tokens,

            # 预计算集合，加快关键词匹配
            "_token_set": frozenset(tokens),

        })

    # ======================================
    # 空语料处理
    # ======================================

    if not corpus:

        elapsed = (
            time.perf_counter() - start_time
        )

        logger.info(
            "[BM25] Empty corpus | "
            "user_id=%s | elapsed=%.3fs",
            user_id,
            elapsed,
        )

        return BM25Index(

            model=None,

            rows=[],

            created_at=time.monotonic(),

        )

    # ======================================
    # 构建 BM25 模型
    # ======================================

    bm25 = BM25Okapi(

        corpus,

        k1=BM25_K1,

        b=BM25_B,

    )

    elapsed = (
        time.perf_counter() - start_time
    )

    logger.info(
        "[BM25] Index built | "
        "user_id=%s | "
        "chunks=%d | "
        "vocabulary=%d | "
        "elapsed=%.3fs",
        user_id,
        len(valid_rows),
        len(bm25.idf),
        elapsed,
    )

    return BM25Index(

        model=bm25,

        rows=valid_rows,

        created_at=time.monotonic(),

    )


# ==========================================
# 8. 获取用户级 BM25 索引
# ==========================================

def _get_user_index(
    db: Session,
    user_id: int,
) -> tuple[BM25Index, bool]:
    """
    获取用户 BM25 索引。

    返回：

        BM25Index:
            用户索引

        bool:
            是否命中缓存

    缓存策略：

    1. 优先查询内存缓存
    2. 检查 TTL
    3. 更新 LRU 访问顺序
    4. 缓存失效时重新构建
    5. 超出容量时淘汰最久未使用的用户
    """

    user_id = int(user_id)

    with _cache_lock:

        # ==================================
        # 检查缓存
        # ==================================

        cached = _bm25_cache.get(user_id)

        if cached is not None:

            elapsed = (
                time.monotonic()
                - cached.created_at
            )

            # 缓存命中
            if elapsed < CACHE_TTL_SECONDS:

                _bm25_cache.move_to_end(
                    user_id
                )

                logger.debug(
                    "[BM25] Cache HIT | user_id=%s",
                    user_id,
                )

                return cached, True

            # 缓存过期
            _bm25_cache.pop(
                user_id,
                None,
            )

            logger.info(
                "[BM25] Cache expired | user_id=%s",
                user_id,
            )

        # ==================================
        # 构建索引
        # ==================================

        start_time = time.perf_counter()

        index = _build_user_index(
            db=db,
            user_id=user_id,
        )

        elapsed = (
            time.perf_counter() - start_time
        )

        # ==================================
        # LRU 淘汰
        # ==================================

        while len(_bm25_cache) >= MAX_CACHE_USERS:

            removed_user, _ = (
                _bm25_cache.popitem(
                    last=False
                )
            )

            logger.info(
                "[BM25] LRU eviction | user_id=%s",
                removed_user,
            )

        # ==================================
        # 写入缓存
        # ==================================

        _bm25_cache[user_id] = index

        logger.info(
            "[BM25] Cache MISS | "
            "user_id=%s | "
            "chunks=%d | "
            "elapsed=%.3fs",
            user_id,
            len(index.rows),
            elapsed,
        )

        return index, False


# ==========================================
# 9. BM25 关键词检索
# ==========================================

def retrieve_bm25_chunks(
    db: Session,
    user_id: int,
    query: str,
    top_k: int = 5,
) -> list[dict]:
    """
    使用用户级 BM25 缓存进行关键词检索。

    首次请求：

        SQL 查询
            ↓
        中文分词
            ↓
        构建 BM25 索引
            ↓
        写入缓存

    后续请求：

        读取缓存
            ↓
        Query 分词
            ↓
        BM25 相关性评分
            ↓
        Top-K 排序
    """

    # ==========================================
    # 1. 参数校验
    # ==========================================

    if not isinstance(query, str) or not query.strip():

        raise ValueError(
            "查询内容不能为空"
        )

    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k <= 0
    ):

        raise ValueError(
            "top_k 必须为正整数"
        )

    if isinstance(user_id, bool):

        raise ValueError(
            "user_id 必须为有效用户 ID"
        )

    try:

        user_id = int(user_id)

    except (TypeError, ValueError) as exc:

        raise ValueError(
            "user_id 必须为整数"
        ) from exc

    if user_id <= 0:

        raise ValueError(
            "user_id 必须大于 0"
        )

    query = query.strip()

    start_time = time.perf_counter()

    try:

        # ======================================
        # 2. Query 分词
        # ======================================

        query_tokens = tokenize_text(
            query
        )

        if not query_tokens:

            logger.info(
                "[BM25] Query has no valid tokens | "
                "user_id=%s",
                user_id,
            )

            return []

        # ======================================
        # 3. 获取用户索引
        # ======================================

        index, cache_hit = _get_user_index(

            db=db,

            user_id=user_id,

        )

        if index.model is None or not index.rows:

            logger.info(
                "[BM25] Empty user index | user_id=%s",
                user_id,
            )

            return []

        # ======================================
        # 4. BM25 相关性评分
        # ======================================

        scores = index.model.get_scores(
            query_tokens
        )

        if len(scores) != len(index.rows):

            raise BM25RetrievalError(
                "BM25 分数数量与文本块数量不一致"
            )

        # ======================================
        # 5. 关键词匹配过滤
        # ======================================

        query_term_set = set(
            query_tokens
        )

        matched_indices = [

            i

            for i, row in enumerate(index.rows)

            if query_term_set.intersection(
                row["_token_set"]
            )

        ]

        if not matched_indices:

            logger.info(
                "[BM25] No keyword matches | "
                "user_id=%s | "
                "cache=%s",
                user_id,
                "HIT" if cache_hit else "MISS",
            )

            return []

        # ======================================
        # 6. 分数排序
        # ======================================

        ranked_indices = sorted(

            matched_indices,

            key=lambda i: float(scores[i]),

            reverse=True,

        )

        # ======================================
        # 7. 提取 Top-K
        # ======================================

        results = []

        for i in ranked_indices[:top_k]:

            row = index.rows[i]

            score = float(
                scores[i]
            )

            results.append({

                "chunk_id": row["chunk_id"],

                "document_id": row["document_id"],

                "filename": row["filename"],

                "chunk_index": row["chunk_index"],

                "content": row["content"],

                "bm25_score": round(
                    score,
                    6,
                ),

            })

        # ======================================
        # 8. 性能统计
        # ======================================

        elapsed = (
            time.perf_counter() - start_time
        )

        logger.info(
            "[BM25] Retrieval completed | "
            "user_id=%s | "
            "cache=%s | "
            "corpus=%d | "
            "matched=%d | "
            "returned=%d | "
            "elapsed=%.4fs",
            user_id,
            "HIT" if cache_hit else "MISS",
            len(index.rows),
            len(matched_indices),
            len(results),
            elapsed,
        )

        return results

    except BM25RetrievalError:

        raise

    except Exception as exc:

        logger.exception(
            "[BM25] Retrieval failed | user_id=%s",
            user_id,
        )

        raise BM25RetrievalError(
            f"BM25 检索失败：{exc}"
        ) from exc
