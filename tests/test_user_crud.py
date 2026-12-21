import pytest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.db.base import Base
from backend.app.db.models import User
from backend.app.db.crud.user import (
    get_user_by_id,
    get_user_by_email,
    get_user_by_username,
    create_user,
    update_user,
    delete_user,
)


@pytest.fixture
def db():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(bind=engine)

    TestingSession = sessionmaker(
        bind=engine,
        autoflush=False,
        autocommit=False,
    )

    session = TestingSession()

    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def test_create_user(db):
    user = create_user(
        db,
        "test_user",
        "test@example.com",
        "hashed_password"
    )

    assert user.id is not None
    assert user.username == "test_user"


def test_get_user(db):
    user = create_user(
        db, "test_user", "test@example.com", "hashed_password"
    )

    assert get_user_by_id(db, user.id).email == "test@example.com"
    assert get_user_by_email(db, "test@example.com") is not None
    assert get_user_by_username(db, "test_user") is not None


def test_update_user(db):
    user = create_user(
        db, "test_user", "test@example.com", "hashed_password"
    )

    updated = update_user(
        db,
        user,
        {"username": "updated_user"}
    )

    assert updated.username == "updated_user"


def test_delete_user(db):
    user = create_user(
        db, "test_user", "test@example.com", "hashed_password"
    )

    delete_user(db, user)

    assert get_user_by_id(db, user.id) is None