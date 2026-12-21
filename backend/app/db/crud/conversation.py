from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from backend.app.db.models import Conversation, Message


def create_conversation(
    db: Session,
    user_id: int,
    title: str = "新建会话",
) -> Conversation:
    """创建会话。由调用方统一提交事务。"""
    conversation = Conversation(
        user_id=user_id,
        title=title.strip() or "新建会话",
    )
    db.add(conversation)
    db.flush()
    db.refresh(conversation)
    return conversation


def get_conversation_by_id(
    db: Session,
    conversation_id: int,
    user_id: int,
) -> Conversation | None:
    """按会话 ID 和用户 ID 查询，确保用户数据隔离。"""
    statement = select(Conversation).where(
        Conversation.id == conversation_id,
        Conversation.user_id == user_id,
    )
    return db.scalar(statement)


def get_conversations_by_user(
    db: Session,
    user_id: int,
    skip: int = 0,
    limit: int = 20,
) -> list[Conversation]:
    """分页查询用户会话，最近更新的会话排在前面。"""
    statement = (
        select(Conversation)
        .where(Conversation.user_id == user_id)
        .order_by(
            Conversation.updated_at.desc(),
            Conversation.id.desc(),
        )
        .offset(skip)
        .limit(limit)
    )
    return list(db.scalars(statement).all())


def count_conversations_by_user(
    db: Session,
    user_id: int,
) -> int:
    """统计用户会话数量。"""
    statement = (
        select(func.count())
        .select_from(Conversation)
        .where(Conversation.user_id == user_id)
    )
    return int(db.scalar(statement) or 0)


def update_conversation(
    db: Session,
    conversation: Conversation,
    update_data: dict,
) -> Conversation:
    """更新会话允许修改的字段。"""
    title = update_data.get("title")
    if title is not None:
        conversation.title = title.strip()

    db.add(conversation)
    db.flush()
    db.refresh(conversation)
    return conversation


def delete_conversation(
    db: Session,
    conversation: Conversation,
) -> None:
    """先删除消息，再删除会话，兼容 SQLite 外键配置。"""
    db.execute(
        delete(Message).where(
            Message.conversation_id == conversation.id
        )
    )
    db.delete(conversation)
    db.flush()
