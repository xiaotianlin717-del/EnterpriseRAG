
from sqlalchemy import select, func, delete
from sqlalchemy.orm import Session

from backend.app.db.models import (
    Document,
    DocumentChunk,
)

from backend.app.services.bm25_retrieval import (
    invalidate_bm25_cache,
)


def _get_document_user_id(
    db: Session,
    document_id: int,
) -> int | None:
    """根据文档 ID 获取所属用户 ID"""

    return db.scalar(
        select(Document.user_id).where(
            Document.id == document_id
        )
    )


def create_document_chunks(
    db: Session,
    document_id: int,
    chunks: list[str],
):
    """批量创建文本块"""

    valid_chunks = [
        chunk for chunk in chunks
        if chunk.strip()
    ]

    if not valid_chunks:
        return []

    user_id = _get_document_user_id(
        db,
        document_id,
    )

    records = [
        DocumentChunk(
            document_id=document_id,
            chunk_index=index,
            content=content,
            char_count=len(content),
        )
        for index, content in enumerate(valid_chunks)
    ]

    try:
        db.add_all(records)
        db.commit()

        if user_id is not None:
            invalidate_bm25_cache(user_id)

        for record in records:
            db.refresh(record)

        return records

    except Exception:
        db.rollback()
        raise


def replace_document_chunks(
    db: Session,
    document_id: int,
    chunks: list[str],
):
    """原子性替换指定文档的全部文本块"""

    valid_chunks = [
        chunk for chunk in chunks
        if chunk.strip()
    ]

    if not valid_chunks:
        raise ValueError("文本切分结果为空")

    user_id = _get_document_user_id(
        db,
        document_id,
    )

    records = [
        DocumentChunk(
            document_id=document_id,
            chunk_index=index,
            content=content,
            char_count=len(content),
        )
        for index, content in enumerate(valid_chunks)
    ]

    try:
        db.execute(
            delete(DocumentChunk).where(
                DocumentChunk.document_id == document_id
            )
        )

        db.add_all(records)
        db.commit()

        if user_id is not None:
            invalidate_bm25_cache(user_id)

        return records

    except Exception:
        db.rollback()
        raise


def get_document_chunks(
    db: Session,
    document_id: int,
    skip: int = 0,
    limit: int = 100,
):
    """获取指定文档的文本块"""

    statement = (
        select(DocumentChunk)
        .where(
            DocumentChunk.document_id == document_id
        )
        .order_by(
            DocumentChunk.chunk_index
        )
        .offset(skip)
        .limit(limit)
    )

    return list(
        db.scalars(statement).all()
    )


def delete_document_chunks(
    db: Session,
    document_id: int,
):
    """删除指定文档的所有文本块"""

    user_id = _get_document_user_id(
        db,
        document_id,
    )

    try:
        result = db.execute(
            delete(DocumentChunk).where(
                DocumentChunk.document_id == document_id
            )
        )

        db.commit()

        if user_id is not None:
            invalidate_bm25_cache(user_id)

        return result.rowcount

    except Exception:
        db.rollback()
        raise


def count_document_chunks(
    db: Session,
    document_id: int,
):
    """统计文本块数量"""

    return db.scalar(
        select(func.count())
        .select_from(DocumentChunk)
        .where(
            DocumentChunk.document_id == document_id
        )
    ) or 0
