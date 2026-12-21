"""Task 5 tests for BM25 cache lifecycle, isolation and invalidation."""

from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from time import sleep
from types import SimpleNamespace

import pytest

from backend.app.services import bm25_retrieval as bm25


@pytest.fixture(autouse=True)
def clean_bm25_cache():
    bm25.clear_bm25_cache()
    yield
    bm25.clear_bm25_cache()


def make_index(created_at=None, rows=None):
    if created_at is None:
        created_at = bm25.time.monotonic()
    if rows is None:
        rows = [{"chunk_id": "chunk-1"}]
    return bm25.BM25Index(
        model=object(),
        rows=rows,
        created_at=created_at,
    )


def install_fake_builder(monkeypatch, callback=None):
    calls = []

    def build(db, user_id):
        calls.append(user_id)
        if callback is not None:
            return callback(db, user_id)
        return make_index()

    monkeypatch.setattr(bm25, "_build_user_index", build)
    return calls


def test_cold_request_builds_and_caches_index(monkeypatch):
    calls = install_fake_builder(monkeypatch)
    index, cache_hit = bm25._get_user_index(object(), 11)
    assert cache_hit is False
    assert index is bm25._bm25_cache[11]
    assert calls == [11]


def test_warm_request_reuses_cached_index(monkeypatch):
    calls = install_fake_builder(monkeypatch)
    first, first_hit = bm25._get_user_index(object(), 11)
    second, second_hit = bm25._get_user_index(object(), 11)
    assert first_hit is False
    assert second_hit is True
    assert second is first
    assert calls == [11]


def test_cache_is_isolated_by_user_id(monkeypatch):
    calls = install_fake_builder(monkeypatch)
    user_11, _ = bm25._get_user_index(object(), 11)
    user_22, _ = bm25._get_user_index(object(), 22)
    assert user_11 is not user_22
    assert set(bm25._bm25_cache) == {11, 22}
    assert calls == [11, 22]


def test_ttl_expiration_rebuilds_index(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(bm25.time, "monotonic", lambda: clock[0])
    calls = install_fake_builder(monkeypatch)
    first, first_hit = bm25._get_user_index(object(), 11)
    clock[0] += bm25.CACHE_TTL_SECONDS + 0.01
    second, second_hit = bm25._get_user_index(object(), 11)
    assert first_hit is False
    assert second_hit is False
    assert second is not first
    assert calls == [11, 11]


def test_cache_hit_does_not_extend_absolute_ttl(monkeypatch):
    clock = [50.0]
    monkeypatch.setattr(bm25.time, "monotonic", lambda: clock[0])
    calls = install_fake_builder(monkeypatch)
    original, _ = bm25._get_user_index(object(), 7)
    clock[0] += bm25.CACHE_TTL_SECONDS * 0.8
    cached, hit = bm25._get_user_index(object(), 7)
    assert hit is True
    assert cached is original
    clock[0] += bm25.CACHE_TTL_SECONDS * 0.21
    refreshed, hit_after_expiry = bm25._get_user_index(object(), 7)
    assert hit_after_expiry is False
    assert refreshed is not original
    assert calls == [7, 7]


def test_lru_eviction_removes_least_recently_used_user(monkeypatch):
    monkeypatch.setattr(bm25, "MAX_CACHE_USERS", 2)
    install_fake_builder(monkeypatch)
    bm25._get_user_index(object(), 1)
    bm25._get_user_index(object(), 2)
    bm25._get_user_index(object(), 1)
    bm25._get_user_index(object(), 3)
    assert list(bm25._bm25_cache.keys()) == [1, 3]
    assert 2 not in bm25._bm25_cache


def test_invalidate_removes_only_target_user(monkeypatch):
    install_fake_builder(monkeypatch)
    bm25._get_user_index(object(), 1)
    bm25._get_user_index(object(), 2)
    bm25.invalidate_bm25_cache(1)
    assert list(bm25._bm25_cache.keys()) == [2]


def test_invalidate_missing_user_is_safe():
    bm25.invalidate_bm25_cache(404)
    assert len(bm25._bm25_cache) == 0


def test_clear_cache_removes_all_users(monkeypatch):
    install_fake_builder(monkeypatch)
    bm25._get_user_index(object(), 1)
    bm25._get_user_index(object(), 2)
    bm25.clear_bm25_cache()
    assert len(bm25._bm25_cache) == 0


def test_cache_stats_report_users_and_ttl(monkeypatch):
    clock = [200.0]
    monkeypatch.setattr(bm25.time, "monotonic", lambda: clock[0])
    install_fake_builder(monkeypatch)
    bm25._get_user_index(object(), 9)
    stats = bm25.get_bm25_cache_stats()
    assert stats["cached_users"] == 1
    assert stats["max_cached_users"] == bm25.MAX_CACHE_USERS
    assert stats["cache_ttl_seconds"] == bm25.CACHE_TTL_SECONDS
    assert stats["users"] == [9]
    assert stats["details"][0]["chunk_count"] == 1
    assert stats["details"][0]["remaining_ttl"] == bm25.CACHE_TTL_SECONDS


def test_empty_index_is_cached(monkeypatch):
    empty_index = bm25.BM25Index(
        model=None,
        rows=[],
        created_at=bm25.time.monotonic(),
    )
    calls = install_fake_builder(
        monkeypatch,
        callback=lambda db, user_id: empty_index,
    )
    first, first_hit = bm25._get_user_index(object(), 5)
    second, second_hit = bm25._get_user_index(object(), 5)
    assert first is empty_index
    assert second is empty_index
    assert first_hit is False
    assert second_hit is True
    assert calls == [5]


def test_failed_index_build_is_not_cached(monkeypatch):
    calls = []

    def fail_build(db, user_id):
        calls.append(user_id)
        raise RuntimeError("simulated index build failure")

    monkeypatch.setattr(bm25, "_build_user_index", fail_build)
    with pytest.raises(RuntimeError, match="simulated"):
        bm25._get_user_index(object(), 5)
    assert 5 not in bm25._bm25_cache
    assert calls == [5]


def test_concurrent_same_user_cold_requests_build_once(monkeypatch):
    calls = []
    calls_lock = Lock()

    def slow_build(db, user_id):
        with calls_lock:
            calls.append(user_id)
        sleep(0.04)
        return make_index()

    monkeypatch.setattr(bm25, "_build_user_index", slow_build)
    with ThreadPoolExecutor(max_workers=8) as executor:
        outcomes = list(
            executor.map(
                lambda _: bm25._get_user_index(object(), 88),
                range(8),
            )
        )

    indexes = [item[0] for item in outcomes]
    cache_hits = [item[1] for item in outcomes]
    assert len(calls) == 1
    assert all(index is indexes[0] for index in indexes)
    assert cache_hits.count(False) == 1
    assert cache_hits.count(True) == 7


def test_concurrent_users_keep_separate_cache_entries(monkeypatch):
    install_fake_builder(monkeypatch)
    user_ids = [101, 202, 303, 404]
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(
            executor.map(
                lambda user_id: bm25._get_user_index(object(), user_id),
                user_ids,
            )
        )
    assert set(bm25._bm25_cache) == set(user_ids)


def test_create_document_chunks_invalidates_user_cache(monkeypatch):
    from backend.app.db.crud import document_chunk as chunk_crud

    invalidated = []
    monkeypatch.setattr(chunk_crud, "_get_document_user_id", lambda db, document_id: 31)
    monkeypatch.setattr(chunk_crud, "invalidate_bm25_cache", invalidated.append)

    class FakeDB:
        def __init__(self):
            self.committed = False
            self.refreshed = []

        def add_all(self, records):
            self.records = records

        def commit(self):
            self.committed = True

        def refresh(self, record):
            self.refreshed.append(record)

        def rollback(self):
            raise AssertionError("rollback should not be called")

    db = FakeDB()
    records = chunk_crud.create_document_chunks(
        db, document_id=9, chunks=["first chunk", "", "second chunk"]
    )
    assert len(records) == 2
    assert db.committed is True
    assert len(db.refreshed) == 2
    assert invalidated == [31]


def test_replace_document_chunks_invalidates_user_cache(monkeypatch):
    from backend.app.db.crud import document_chunk as chunk_crud

    invalidated = []
    monkeypatch.setattr(chunk_crud, "_get_document_user_id", lambda db, document_id: 32)
    monkeypatch.setattr(chunk_crud, "invalidate_bm25_cache", invalidated.append)

    class FakeDB:
        def execute(self, statement):
            self.statement = statement

        def add_all(self, records):
            self.records = records

        def commit(self):
            self.committed = True

        def rollback(self):
            raise AssertionError("rollback should not be called")

    db = FakeDB()
    records = chunk_crud.replace_document_chunks(
        db, document_id=10, chunks=["replacement one", "replacement two"]
    )
    assert len(records) == 2
    assert db.committed is True
    assert invalidated == [32]


def test_delete_document_chunks_invalidates_user_cache(monkeypatch):
    from backend.app.db.crud import document_chunk as chunk_crud

    invalidated = []
    monkeypatch.setattr(chunk_crud, "_get_document_user_id", lambda db, document_id: 33)
    monkeypatch.setattr(chunk_crud, "invalidate_bm25_cache", invalidated.append)

    class FakeResult:
        rowcount = 4

    class FakeDB:
        def execute(self, statement):
            return FakeResult()

        def commit(self):
            self.committed = True

        def rollback(self):
            raise AssertionError("rollback should not be called")

    db = FakeDB()
    deleted_count = chunk_crud.delete_document_chunks(db, document_id=11)
    assert deleted_count == 4
    assert db.committed is True
    assert invalidated == [33]


def test_chunk_crud_does_not_invalidate_when_commit_fails(monkeypatch):
    from backend.app.db.crud import document_chunk as chunk_crud

    invalidated = []
    monkeypatch.setattr(chunk_crud, "_get_document_user_id", lambda db, document_id: 34)
    monkeypatch.setattr(chunk_crud, "invalidate_bm25_cache", invalidated.append)

    class FakeDB:
        def add_all(self, records):
            pass

        def commit(self):
            raise RuntimeError("commit failed")

        def rollback(self):
            self.rolled_back = True

    db = FakeDB()
    with pytest.raises(RuntimeError, match="commit failed"):
        chunk_crud.create_document_chunks(db, document_id=12, chunks=["content"])
    assert db.rolled_back is True
    assert invalidated == []


def test_document_delete_crud_invalidates_after_commit(monkeypatch):
    from backend.app.db.crud import document as document_crud

    events = []
    monkeypatch.setattr(
        document_crud,
        "invalidate_bm25_cache",
        lambda user_id: events.append(("invalidate", user_id)),
    )

    class FakeDB:
        def delete(self, document):
            events.append(("delete", document.id))

        def commit(self):
            events.append(("commit", None))

        def rollback(self):
            events.append(("rollback", None))

    document = SimpleNamespace(id=77, user_id=45)
    result = document_crud.delete_document(FakeDB(), document)
    assert result is True
    assert events == [
        ("delete", 77),
        ("commit", None),
        ("invalidate", 45),
    ]


def test_document_delete_does_not_invalidate_when_commit_fails(monkeypatch):
    from backend.app.db.crud import document as document_crud

    invalidated = []
    monkeypatch.setattr(document_crud, "invalidate_bm25_cache", invalidated.append)

    class FakeDB:
        def delete(self, document):
            pass

        def commit(self):
            raise RuntimeError("commit failed")

        def rollback(self):
            self.rolled_back = True

    db = FakeDB()
    document = SimpleNamespace(id=78, user_id=46)
    with pytest.raises(RuntimeError, match="commit failed"):
        document_crud.delete_document(db, document)
    assert db.rolled_back is True
    assert invalidated == []


def test_document_ingestion_invalidates_cache_after_processing(monkeypatch, tmp_path):
    from backend.app.services import document_ingestion as ingestion

    source_file = tmp_path / "source.txt"
    source_file.write_text("document body", encoding="utf-8")
    saved_chunks = [SimpleNamespace(content="document body")]
    invalidated = []

    class FakeSplitter:
        def __init__(self, **kwargs):
            pass

        def split_text(self, text):
            return ["document body"]

    class FakeEmbedding:
        def embed_texts(self, texts):
            assert texts == ["document body"]
            return [[0.1, 0.2]]

    class FakeVectorStore:
        def upsert_chunks(self, chunks, embeddings, user_id):
            assert chunks == saved_chunks
            assert embeddings == [[0.1, 0.2]]
            assert user_id == 47
            return 1

    monkeypatch.setattr(
        ingestion.DocumentParser,
        "parse",
        staticmethod(lambda path: "document body"),
    )
    monkeypatch.setattr(ingestion, "RecursiveCharacterTextSplitter", FakeSplitter)
    monkeypatch.setattr(
        ingestion, "replace_document_chunks", lambda **kwargs: saved_chunks
    )
    monkeypatch.setattr(ingestion, "get_embedding_client", lambda: FakeEmbedding())
    monkeypatch.setattr(ingestion, "get_vector_store", lambda: FakeVectorStore())
    monkeypatch.setattr(ingestion, "invalidate_bm25_cache", invalidated.append)

    document = SimpleNamespace(
        id=90,
        user_id=47,
        storage_path=str(source_file),
        original_filename="source.txt",
    )
    result = ingestion.process_document(object(), document)
    assert result["chunk_count"] == 1
    assert result["vector_count"] == 1
    assert invalidated == [47]
