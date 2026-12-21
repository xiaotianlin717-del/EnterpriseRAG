from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """
    SQLAlchemy ORM 模型基类。

    后续所有数据库模型都继承 Base。
    """

    pass