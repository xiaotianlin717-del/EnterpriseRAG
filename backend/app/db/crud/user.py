from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.db.models import User


def get_user_by_id(db: Session, user_id: int):
    """根据 ID 查询用户"""
    return db.scalar(
        select(User).where(User.id == user_id)
    )


def get_user_by_email(db: Session, email: str):
    """根据邮箱查询用户"""
    return db.scalar(
        select(User).where(User.email == email)
    )


def get_user_by_username(db: Session, username: str):
    """根据用户名查询用户"""
    return db.scalar(
        select(User).where(User.username == username)
    )


def create_user(
    db: Session,
    username: str,
    email: str,
    hashed_password: str
):
    """创建用户"""

    user = User(
        username=username,
        email=email,
        hashed_password=hashed_password
    )

    db.add(user)
    db.commit()
    db.refresh(user)

    return user


def update_user(db: Session, user: User, update_data: dict):
    """更新用户信息"""

    allowed_fields = {
        "username",
        "email",
        "hashed_password",
        "is_active"
    }

    for key, value in update_data.items():
        if key in allowed_fields:
            setattr(user, key, value)

    db.commit()
    db.refresh(user)

    return user


def delete_user(db: Session, user: User):
    """删除用户"""

    db.delete(user)
    db.commit()

    return True