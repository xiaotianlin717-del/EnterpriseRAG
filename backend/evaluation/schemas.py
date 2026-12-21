"""Validated data models for the EnterpriseRAG golden retrieval dataset."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


QueryType = Literal[
    "technical",
    "keyword",
    "semantic",
    "multi_turn",
    "cross_document",
    "no_answer",
]
AnnotationStatus = Literal["draft", "human_verified"]
RelevanceGrade = Annotated[int, Field(strict=True, ge=0, le=3)]


class HistoryTurn(BaseModel):
    """One previous conversation turn used to provide query context."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class GoldenQuery(BaseModel):
    """One query and its manually assessed relevant chunk identifiers.

    Relevance grades follow the project convention:
    0 = irrelevant, 1 = weakly relevant, 2 = relevant, 3 = highly relevant.
    A benchmark-ready record also carries human annotation provenance.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query_id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    query_type: QueryType
    relevant_chunks: dict[str, RelevanceGrade] = Field(default_factory=dict)

    # Context and rewrite are stored to make multi-turn experiments repeatable.
    history: list[HistoryTurn] = Field(default_factory=list)
    rewritten_query: str | None = None

    # no_answer records use an empty relevant set and answerable=False.
    answerable: bool | None = None

    # Provenance links labels back to real source documents and annotators.
    source_document_ids: list[str] = Field(default_factory=list)
    annotation_status: AnnotationStatus = "draft"
    annotator: str | None = None

    @field_validator("relevant_chunks")
    @classmethod
    def validate_relevant_chunks(
        cls,
        value: dict[str, RelevanceGrade],
    ) -> dict[str, RelevanceGrade]:
        """Require non-empty, trimmed chunk IDs."""
        normalized: dict[str, RelevanceGrade] = {}
        for chunk_id, grade in value.items():
            normalized_id = chunk_id.strip()
            if not normalized_id:
                raise ValueError("relevant_chunks 中的 chunk_id 不能为空")
            if normalized_id in normalized:
                raise ValueError(f"重复的 chunk_id: {normalized_id}")
            normalized[normalized_id] = grade
        return normalized

    @field_validator("source_document_ids")
    @classmethod
    def validate_source_document_ids(cls, value: list[str]) -> list[str]:
        normalized = [item.strip() for item in value]
        if any(not item for item in normalized):
            raise ValueError("source_document_ids 中的文档 ID 不能为空")
        if len(normalized) != len(set(normalized)):
            raise ValueError("source_document_ids 不能重复")
        return normalized

    @field_validator("rewritten_query", "annotator")
    @classmethod
    def validate_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        if not normalized:
            raise ValueError("字段值不能为空字符串")
        return normalized

    @model_validator(mode="after")
    def validate_query_semantics(self) -> "GoldenQuery":
        """Validate context, answerability, and annotation provenance."""
        has_relevant_chunk = any(grade > 0 for grade in self.relevant_chunks.values())

        if self.query_type == "multi_turn" and not self.history:
            raise ValueError("multi_turn 问题必须提供 history")

        if self.query_type == "cross_document" and len(self.source_document_ids) < 2:
            raise ValueError("cross_document 问题至少需要两个 source_document_ids")

        if self.query_type == "no_answer":
            if self.answerable is True:
                raise ValueError("no_answer 问题的 answerable 必须为 false 或留空")
            if has_relevant_chunk:
                raise ValueError("no_answer 问题不能标注正相关 chunk")

        if self.answerable is True and not has_relevant_chunk:
            raise ValueError("answerable=true 时至少需要一个相关 chunk（等级 1-3）")

        if self.answerable is False and has_relevant_chunk:
            raise ValueError("answerable=false 时 relevant_chunks 不能包含正相关等级")

        if self.annotation_status == "human_verified":
            if not self.annotator:
                raise ValueError("human_verified 数据必须填写 annotator")
            if not self.source_document_ids:
                raise ValueError("human_verified 数据必须填写 source_document_ids")

        return self
