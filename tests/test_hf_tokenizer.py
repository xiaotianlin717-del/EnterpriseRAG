"""Tests for the shared HF tokenizer loader and Mistral-regex warning suppression."""
from __future__ import annotations

import logging
from pathlib import Path

import pytest

from backend.app.core import hf_tokenizer

RERANKER_DIR = Path(__file__).resolve().parents[1] / "models/openvino/bge-reranker-v2-m3-fp32"


def test_suppress_restores_logger_level():
    logger = logging.getLogger(hf_tokenizer._LOGGER_NAME)
    original = logger.level
    with hf_tokenizer._suppress_mistral_regex_warning():
        assert logger.level >= logging.ERROR
    assert logger.level == original


def test_load_local_tokenizer_roundtrip_when_available():
    if not (RERANKER_DIR / "tokenizer.json").exists():
        pytest.skip("reranker tokenizer not present")
    tok = hf_tokenizer.load_local_tokenizer(str(RERANKER_DIR))
    ids = tok("企业知识库检索增强", add_special_tokens=True)["input_ids"]
    assert ids[0] == tok.bos_token_id
    assert ids[-1] == tok.eos_token_id
    assert tok.decode(ids, skip_special_tokens=True).strip() != ""


def test_load_does_not_emit_mistral_warning_when_available(caplog):
    if not (RERANKER_DIR / "tokenizer.json").exists():
        pytest.skip("reranker tokenizer not present")
    with caplog.at_level(logging.WARNING):
        hf_tokenizer.load_local_tokenizer(str(RERANKER_DIR))
    assert "incorrect regex pattern" not in caplog.text
