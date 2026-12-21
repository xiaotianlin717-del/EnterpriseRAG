from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker


# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# SQLite 数据库文件
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

DATABASE_URL = f"sqlite:///{(DATA_DIR / 'enterprise_rag.db').as_posix()}"


# 创建数据库引擎
engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
    echo=False,
)


# 创建数据库 Session 工厂
SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
)


# 数据库依赖注入
def get_db():
    db = SessionLocal()

    try:
        yield db
    finally:
        db.close()