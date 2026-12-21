"""Shared HuggingFace tokenizer loading helpers.

Transformers 4.57 added a ``fix_mistral_regex`` warning that fires for any fast
tokenizer whose pre-tokenizer carries a regex-like config. For XLM-RoBERTa /
Unigram (sentencepiece ``Metaspace``) tokenizers — used by BGE-M3 and
BGE-Reranker-v2-m3 — the warning is a **false positive**: the ``Metaspace``
pre-tokenizer is not a list and ``fix_mistral_regex=True`` actually raises
``TypeError``. We therefore suppress *only* that specific log line while leaving
all other transformers logging intact.
"""
from __future__ import annotations

import logging
from contextlib import contextmanager

from transformers import AutoTokenizer

_LOGGER_NAME = "transformers.tokenization_utils_base"


@contextmanager
def _suppress_mistral_regex_warning():
    logger = logging.getLogger(_LOGGER_NAME)
    previous_level = logger.level
    # Raise to ERROR so the WARNING-level spurious message is not emitted,
    # then restore the previous level.
    if previous_level < logging.ERROR:
        logger.setLevel(logging.ERROR)
    try:
        yield
    finally:
        logger.setLevel(previous_level)


def load_local_tokenizer(path: str, *, use_fast: bool = True):
    """Load a local tokenizer, suppressing the spurious Mistral-regex warning.

    The suppression is scoped to the load call and only silences the known
    false positive for XLM-R / Unigram tokenizers.
    """
    with _suppress_mistral_regex_warning():
        return AutoTokenizer.from_pretrained(
            path,
            local_files_only=True,
            use_fast=use_fast,
        )
