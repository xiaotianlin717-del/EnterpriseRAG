
from functools import lru_cache
from pathlib import Path

from sqlalchemy.orm import Session

from backend.app.db.models import Document
from backend.app.db.crud.document_chunk import replace_document_chunks

from backend.app.services.document_parser import (
    DocumentParser,
    DocumentParseError,
)

from backend.app.services.text_splitter import (
    RecursiveCharacterTextSplitter,
)

from backend.app.services.bm25_retrieval import (
    invalidate_bm25_cache,
)

from backend.app.embedding.client import EmbeddingClient
from backend.app.vectorstore.chroma import ChromaVectorStore


class DocumentIngestionError(Exception):
    """文档自动入库异常"""
    pass


# ==========================================
# 全局客户端
# ==========================================

@lru_cache(maxsize=1)
def get_embedding_client():
    """获取全局 Embedding 客户端"""
    return EmbeddingClient()


@lru_cache(maxsize=1)
def get_vector_store():
    """获取全局 ChromaDB 客户端"""
    return ChromaVectorStore()


# ==========================================
# 文档自动入库
# ==========================================

def process_document(
    db: Session,
    document: Document,
) -> dict:
    """
    完成文档解析、切分、向量化和向量入库。

    流程：
    1. 获取原始文件
    2. 解析文档
    3. 文本切分
    4. 保存 SQL 文本块
    5. 加载 Embedding
    6. 文本向量化
    7. 写入 ChromaDB
    8. 刷新 BM25 缓存
    """

    # ======================================
    # 1. 获取原始文件
    # ======================================

    file_path = Path(document.storage_path)

    if not file_path.exists():
        raise DocumentIngestionError(
            "原始文档文件不存在"
        )

    # ======================================
    # 2. 文档解析
    # ======================================

    try:
        text = DocumentParser.parse(file_path)

    except DocumentParseError as exc:
        raise DocumentIngestionError(
            f"文档解析失败：{exc}"
        ) from exc

    # ======================================
    # 3. 初始化文本切分器
    # ======================================

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
    )

    # ======================================
    # 4. 文本切分
    # ======================================

    chunks = splitter.split_text(text)

    if not chunks:
        raise DocumentIngestionError(
            "文档没有可用的文本内容"
        )

    try:

        # ==================================
        # 5. 保存文本块到 SQL 数据库
        # ==================================

        saved_chunks = replace_document_chunks(
            db=db,
            document_id=document.id,
            chunks=chunks,
        )

        # ==================================
        # 6. 加载 Embedding 模型
        # ==================================

        embedding_client = get_embedding_client()

        # ==================================
        # 7. 文本向量化
        # ==================================

        embeddings = embedding_client.embed_texts(
            [
                chunk.content
                for chunk in saved_chunks
            ]
        )

        # ==================================
        # 8. 写入 ChromaDB
        # ==================================

        vector_store = get_vector_store()

        vector_count = vector_store.upsert_chunks(
            chunks=saved_chunks,
            embeddings=embeddings,
            user_id=document.user_id,
        )

        # ==================================
        # 9. 刷新 BM25 缓存
        # ==================================

        invalidate_bm25_cache(
            document.user_id
        )

    except Exception as exc:

        db.rollback()

        raise DocumentIngestionError(
            f"文档向量入库失败：{exc}"
        ) from exc

    # ======================================
    # 10. 返回处理结果
    # ======================================

    return {
        "document_id": document.id,
        "filename": document.original_filename,
        "total_characters": len(text),
        "chunk_count": len(saved_chunks),
        "vector_count": vector_count,
        "vector_dimension": 1024,
        "chunk_size": 800,
        "chunk_overlap": 150,
        "status": "completed",
    }
