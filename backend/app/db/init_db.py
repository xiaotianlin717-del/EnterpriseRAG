from sqlalchemy import inspect

from backend.app.db.base import Base
from backend.app.db.session import engine
from backend.app.db.models import User


def init_db():
    """初始化数据库表"""

    # 创建所有已注册的模型对应的数据表
    Base.metadata.create_all(bind=engine)

    print("数据库表创建成功！")

    # 查看当前数据库中的所有表
    inspector = inspect(engine)
    tables = inspector.get_table_names()

    print("当前数据库表：")
    for table in tables:
        print(f"- {table}")


if __name__ == "__main__":
    init_db()