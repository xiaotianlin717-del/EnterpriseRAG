from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.db.models import Message


def create_message(
    db: Session,
    conversation_id: int,
    role: str,
    content: str,
    sources: list[dict] | None = None,
    model: str | None = None,
    token_usage: dict | None = None,
) -> Message:
    """创建消息。由调用方统一提交事务。"""
    if role not in {"user", "assistant"}:
        raise ValueError("消息角色必须为 user 或 assistant")

    message = Message(
        conversation_id=conversation_id,
        role=role,
        content=content,
        sources=sources or [],
        model=model,
        token_usage=token_usage,
    )
    db.add(message)
    db.flush()
    db.refresh(message)
    return message


def get_messages_by_conversation(
    db: Session,
    conversation_id: int,
    skip: int = 0,
    limit: int = 100,
) -> list[Message]:
    """按时间正序分页查询会话消息。"""
    statement = (
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at.asc(), Message.id.asc())
        .offset(skip)
        .limit(limit)
    )
    return list(db.scalars(statement).all())


def get_recent_messages(
    db: Session,
    conversation_id: int,
    limit: int = 20,
) -> list[Message]:
    """获取最近消息，并按时间正序返回给大模型。"""
    if limit <= 0:
        return []

    statement = (
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at.desc(), Message.id.desc())
        .limit(limit)
    )
    messages = list(db.scalars(statement).all())
    messages.reverse()
    return messages


def count_messages_by_conversation(
    db: Session,
    conversation_id: int,
) -> int:
    """统计会话消息数量。"""
    statement = (
        select(func.count())
        .select_from(Message)
        .where(Message.conversation_id == conversation_id)
    )
    return int(db.scalar(statement) or 0)
