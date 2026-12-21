
from sqlalchemy import select, func
from sqlalchemy.orm import Session

from backend.app.db.models import Document

from backend.app.services.bm25_retrieval import (
    invalidate_bm25_cache,
)


def create_document(
    db: Session,
    user_id: int,
    original_filename: str,
    stored_filename: str,
    storage_path: str,
    file_extension: str,
    content_type: str | None,
    file_size: int,
):
    """创建文档记录"""

    document = Document(
        user_id=user_id,
        original_filename=original_filename,
        stored_filename=stored_filename,
        storage_path=storage_path,
        file_extension=file_extension,
        content_type=content_type,
        file_size=file_size,
    )

    db.add(document)
    db.commit()
    db.refresh(document)

    return document


def get_document_by_id(
    db: Session,
    document_id: int,
    user_id: int,
):
    """根据文档 ID 和用户 ID 查询文档"""

    return db.scalar(
        select(Document).where(
            Document.id == document_id,
            Document.user_id == user_id,
        )
    )


def get_documents_by_user(
    db: Session,
    user_id: int,
    skip: int = 0,
    limit: int = 20,
):
    """查询指定用户的文档"""

    statement = (
        select(Document)
        .where(Document.user_id == user_id)
        .order_by(Document.created_at.desc())
        .offset(skip)
        .limit(limit)
    )

    return list(db.scalars(statement).all())


def delete_document(
    db: Session,
    document: Document,
):
    """删除文档并在事务提交后刷新所属用户的 BM25 缓存。"""

    user_id = document.user_id

    try:
        db.delete(document)
        db.commit()
    except Exception:
        db.rollback()
        raise

    # 在数据库提交成功后立即失效，确保所有调用入口行为一致。
    invalidate_bm25_cache(user_id)

    return True


def count_documents_by_user(
    db: Session,
    user_id: int,
):
    """统计指定用户的文档数量"""

    return db.scalar(
        select(func.count())
        .select_from(Document)
        .where(Document.user_id == user_id)
    ) or 0
