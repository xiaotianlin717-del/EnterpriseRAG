from sqlalchemy import inspect


def test_database_connection(db_session):
    assert db_session.execute(
        __import__("sqlalchemy").text("SELECT 1")
    ).scalar_one() == 1


def test_database_tables_created(db_session):
    tables = set(
        inspect(db_session.get_bind()).get_table_names()
    )

    assert "documents" in tables
    assert "document_chunks" in tables


def test_database_uses_sqlite(db_session):
    assert db_session.get_bind().dialect.name == "sqlite"
