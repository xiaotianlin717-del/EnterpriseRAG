
import pytest

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.main import app
from backend.app.db.base import Base
from backend.app.db.session import get_db
from backend.app.core.rate_limit import reset_rate_limit_state

import backend.app.db.models

from backend.app.services.bm25_retrieval import (
    clear_bm25_cache,
)


# ==========================================
# SQLite 测试数据库
# ==========================================

test_engine = create_engine(
    "sqlite://",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)

TestingSessionLocal = sessionmaker(
    bind=test_engine,
    autoflush=False,
    autocommit=False,
)


# ==========================================
# BM25 缓存隔离
# ==========================================

@pytest.fixture(autouse=True)
def isolate_bm25_cache():
    """
    每个测试执行前后清空 BM25 缓存，
    保证测试数据相互独立。
    """

    clear_bm25_cache()

    yield

    clear_bm25_cache()


# ==========================================
# 数据库 Session Fixture
# ==========================================

@pytest.fixture
def db_session():

    Base.metadata.create_all(bind=test_engine)

    connection = test_engine.connect()
    transaction = connection.begin()

    db = TestingSessionLocal(bind=connection)

    try:
        yield db

    finally:
        db.close()

        transaction.rollback()

        connection.close()

        Base.metadata.drop_all(bind=test_engine)


# ==========================================
# FastAPI TestClient Fixture
# ==========================================

@pytest.fixture
def client(db_session):

    original_overrides = app.dependency_overrides.copy()

    def override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as test_client:

        try:
            yield test_client

        finally:
            app.dependency_overrides = original_overrides


# ==========================================
# 限流状态隔离
# ==========================================
@pytest.fixture(autouse=True)
def reset_rate_limits():
    """每个测试执行前后清空限流计数。"""

    reset_rate_limit_state()

    yield

    reset_rate_limit_state()
