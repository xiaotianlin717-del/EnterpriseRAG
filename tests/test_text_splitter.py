
import pytest

from backend.app.services.text_splitter import (
    RecursiveCharacterTextSplitter,
)


def test_short_text():
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
    )

    text = "EnterpriseRAG 是企业级知识库系统。"

    chunks = splitter.split_text(text)

    assert len(chunks) == 1
    assert chunks[0] == text


def test_long_text():
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
    )

    text = "人工智能技术的发展推动了企业知识库建设。" * 200

    chunks = splitter.split_text(text)

    assert len(chunks) > 1

    for chunk in chunks:
        assert len(chunk) <= 800


def test_chunk_overlap():
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
    )

    text = "A" * 2000

    chunks = splitter.split_text(text)

    assert len(chunks) > 1

    assert chunks[0][-150:] == chunks[1][:150]


def test_empty_text():
    splitter = RecursiveCharacterTextSplitter()

    assert splitter.split_text("") == []


def test_whitespace_text():
    splitter = RecursiveCharacterTextSplitter()

    assert splitter.split_text("   \n   ") == []


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        RecursiveCharacterTextSplitter(
            chunk_size=0,
        )


def test_invalid_overlap():
    with pytest.raises(ValueError):
        RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=800,
        )


def test_chinese_separators():
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=100,
        chunk_overlap=20,
    )

    text = "第一段内容。" * 30

    chunks = splitter.split_text(text)

    assert len(chunks) > 1

    for chunk in chunks:
        assert len(chunk) <= 100
