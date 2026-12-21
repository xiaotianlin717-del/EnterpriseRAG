import asyncio
import json

from backend.app.services.query_rewrite import (
    build_rewrite_messages,
    clean_rewrite_output,
    rewrite_query,
    should_rewrite_query,
    _normalize_history,
)
from backend.app.llm.client import LLMResponse


HISTORY = [
    {"role": "user", "content": "我们正在设计一个企业知识库 RAG 系统。"},
    {"role": "assistant", "content": "系统采用 BGE-M3、BM25、RRF 和 BGE-Reranker。"},
]


class FakeLLM:
    model = "test-model"

    def __init__(self, content=None, error=None, delay=0):
        self.content = content
        self.error = error
        self.delay = delay
        self.calls = []

    async def chat(self, messages, temperature=0.2):
        self.calls.append({
            "messages": messages,
            "temperature": temperature,
        })
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return LLMResponse(
            content=self.content or "",
            model=self.model,
            prompt_tokens=10,
            completion_tokens=10,
            total_tokens=20,
        )


def run(coroutine):
    return asyncio.run(coroutine)


def test_should_not_rewrite_without_history():
    assert should_rewrite_query("什么是 RAG？", []) is False


def test_should_not_rewrite_self_contained_question():
    assert should_rewrite_query(
        "BGE-M3 的向量维度是多少？",
        HISTORY,
    ) is False


def test_should_rewrite_pronoun_question():
    assert should_rewrite_query("它有什么作用？", HISTORY) is True


def test_should_rewrite_ellipsis_follow_up():
    assert should_rewrite_query("还有哪些优化方法？", HISTORY) is True


def test_build_messages_contains_history_and_current_question():
    messages = build_rewrite_messages("它有什么作用？", HISTORY)

    assert messages[0]["role"] == "system"
    assert "只生成检索查询" in messages[0]["content"]

    payload_text = messages[1]["content"]
    assert "企业知识库 RAG 系统" in payload_text
    assert "它有什么作用？" in payload_text


def test_clean_rewrite_output_from_json():
    raw = json.dumps(
        {"rewritten_query": "企业知识库 RAG 系统采用 BGE-M3 的作用是什么？"},
        ensure_ascii=False,
    )
    cleaned = clean_rewrite_output(raw, "BGE-M3 它有什么作用？")
    assert cleaned == "企业知识库 RAG 系统采用 BGE-M3 的作用是什么？"


def test_clean_rewrite_output_from_markdown_fence():
    raw = '```json\n{"rewritten_query": "RAG 系统中的 BGE-M3 有什么作用？"}\n```'
    cleaned = clean_rewrite_output(raw, "BGE-M3 它有什么作用？")
    assert cleaned == "RAG 系统中的 BGE-M3 有什么作用？"


def test_clean_rewrite_output_preserves_technical_identifier():
    raw = '{"rewritten_query": "企业知识库系统中的模型有什么作用？"}'
    assert clean_rewrite_output(raw, "BGE-M3 它有什么作用？") is None


def test_clean_rewrite_output_rejects_empty_or_oversized_output():
    assert clean_rewrite_output("", "它有什么作用？") is None
    oversized = '{"rewritten_query": "' + ("检索" * 1100) + '"}'
    assert clean_rewrite_output(oversized, "它有什么作用？") is None


def test_rewrite_query_success():
    fake_llm = FakeLLM(
        content='{"rewritten_query": "企业知识库 RAG 系统采用 BGE-M3 的作用是什么？"}'
    )

    result = run(rewrite_query(
        llm=fake_llm,
        query="BGE-M3 它有什么作用？",
        history=HISTORY,
    ))

    assert result.was_rewritten is True
    assert result.rewritten_query == "企业知识库 RAG 系统采用 BGE-M3 的作用是什么？"
    assert result.reason == "rewritten"
    assert len(fake_llm.calls) == 1
    assert fake_llm.calls[0]["temperature"] == 0.0


def test_rewrite_query_skips_llm_for_first_turn():
    fake_llm = FakeLLM(content='{"rewritten_query": "不应调用"}')

    result = run(rewrite_query(
        llm=fake_llm,
        query="什么是 RAG？",
        history=[],
    ))

    assert result.was_rewritten is False
    assert result.rewritten_query == "什么是 RAG？"
    assert result.reason == "no_history"
    assert fake_llm.calls == []


def test_rewrite_query_skips_llm_for_standalone_question():
    fake_llm = FakeLLM(content='{"rewritten_query": "不应调用"}')

    result = run(rewrite_query(
        llm=fake_llm,
        query="BGE-M3 的向量维度是多少？",
        history=HISTORY,
    ))

    assert result.was_rewritten is False
    assert result.reason == "standalone_query"
    assert fake_llm.calls == []


def test_rewrite_query_falls_back_on_llm_error():
    fake_llm = FakeLLM(error=RuntimeError("provider unavailable"))

    result = run(rewrite_query(
        llm=fake_llm,
        query="它有什么作用？",
        history=HISTORY,
    ))

    assert result.was_rewritten is False
    assert result.rewritten_query == "它有什么作用？"
    assert result.reason == "llm_error"


def test_rewrite_query_falls_back_on_invalid_output():
    fake_llm = FakeLLM(content='{"unexpected": "field"}')

    result = run(rewrite_query(
        llm=fake_llm,
        query="它有什么作用？",
        history=HISTORY,
    ))

    assert result.was_rewritten is False
    assert result.rewritten_query == "它有什么作用？"
    assert result.reason == "invalid_output"


def test_rewrite_query_falls_back_when_model_returns_original():
    fake_llm = FakeLLM(
        content='{"rewritten_query": "它有什么作用？"}'
    )

    result = run(rewrite_query(
        llm=fake_llm,
        query="它有什么作用？",
        history=HISTORY,
    ))

    assert result.was_rewritten is False
    assert result.reason == "unchanged"


def test_rewrite_query_timeout_fallback():
    fake_llm = FakeLLM(
        content='{"rewritten_query": "企业知识库系统有什么作用？"}',
        delay=0.1,
    )

    import backend.app.services.query_rewrite as module
    original_timeout = module.REWRITE_TIMEOUT_SECONDS
    module.REWRITE_TIMEOUT_SECONDS = 0.001
    try:
        result = run(rewrite_query(
            llm=fake_llm,
            query="它有什么作用？",
            history=HISTORY,
        ))
    finally:
        module.REWRITE_TIMEOUT_SECONDS = original_timeout

    assert result.was_rewritten is False
    assert result.rewritten_query == "它有什么作用？"
    assert result.reason == "timeout"
def test_should_rewrite_omitted_subject_followups():
    assert should_rewrite_query("性能怎么样？", HISTORY) is True
    assert should_rewrite_query("适合企业吗？", HISTORY) is True
    assert should_rewrite_query("有哪些替代方案？", HISTORY) is True
    assert should_rewrite_query("还有呢？", HISTORY) is True


def test_normalize_history_respects_total_character_budget():
    history = [
        {"role": "user", "content": "甲" * 5000},
        {"role": "assistant", "content": "乙" * 5000},
        {"role": "user", "content": "丙" * 5000},
    ]
    normalized = _normalize_history(history)
    assert sum(len(item["content"]) for item in normalized) <= 8000
    assert normalized[-1]["content"].endswith("丙" * 100)
def test_rewrite_query_handles_invalid_history():
    fake_llm = FakeLLM(content='{"rewritten_query": "不应调用"}')
    result = run(rewrite_query(
        llm=fake_llm,
        query="它有什么作用？",
        history=None,
    ))
    assert result.rewritten_query == "它有什么作用？"
    assert result.reason == "no_history"
    assert fake_llm.calls == []
