"""JSONL loading, validation, and readiness checks for the golden dataset."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Iterable

from pydantic import ValidationError

from backend.evaluation.schemas import GoldenQuery, QueryType


DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parent / "datasets" / "golden_dataset.jsonl"
)

ALL_QUERY_TYPES: tuple[QueryType, ...] = (
    "technical",
    "keyword",
    "semantic",
    "multi_turn",
    "cross_document",
    "no_answer",
)


class DatasetValidationError(ValueError):
    """Raised when a JSONL dataset contains invalid or duplicate records."""


def validate_records(records: Iterable[GoldenQuery]) -> list[GoldenQuery]:
    """Validate unique query IDs and return records as a materialized list."""
    validated = list(records)
    seen: set[str] = set()
    for record in validated:
        if record.query_id in seen:
            raise DatasetValidationError(
                f"重复 query_id: {record.query_id}"
            )
        seen.add(record.query_id)
    return validated


def load_dataset(
    path: str | Path = DEFAULT_DATASET_PATH,
    *,
    require_human_verified: bool = False,
) -> list[GoldenQuery]:
    """Load and validate a UTF-8 JSONL dataset with line-numbered errors.

    Empty lines are ignored. Each non-empty line must contain one JSON object.
    """
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise DatasetValidationError(f"数据集文件不存在: {dataset_path}")

    records: list[GoldenQuery] = []
    seen_ids: set[str] = set()

    try:
        lines = dataset_path.read_text(encoding="utf-8-sig").splitlines()
    except OSError as exc:
        raise DatasetValidationError(
            f"读取数据集失败: {dataset_path}: {exc}"
        ) from exc

    for line_number, raw_line in enumerate(lines, start=1):
        if not raw_line.strip():
            continue

        try:
            payload = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise DatasetValidationError(
                f"第 {line_number} 行 JSON 格式错误: "
                f"第 {exc.colno} 列，{exc.msg}"
            ) from exc

        if not isinstance(payload, dict):
            raise DatasetValidationError(
                f"第 {line_number} 行必须是 JSON object"
            )

        try:
            record = GoldenQuery.model_validate(payload)
        except ValidationError as exc:
            details = "; ".join(
                f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
                for error in exc.errors()
            )
            raise DatasetValidationError(
                f"第 {line_number} 行数据校验失败: {details}"
            ) from exc

        if record.query_id in seen_ids:
            raise DatasetValidationError(
                f"第 {line_number} 行 query_id 重复: {record.query_id}"
            )
        seen_ids.add(record.query_id)

        if require_human_verified and record.annotation_status != "human_verified":
            raise DatasetValidationError(
                f"第 {line_number} 行尚未完成真实文档人工标注: {record.query_id}"
            )

        records.append(record)

    return records


def summarize_dataset(records: Iterable[GoldenQuery]) -> dict:
    """Return a compact summary suitable for CLI output and experiment metadata."""
    items = validate_records(records)
    type_counts = Counter(record.query_type for record in items)
    status_counts = Counter(record.annotation_status for record in items)

    return {
        "total_queries": len(items),
        "query_type_counts": {
            query_type: type_counts.get(query_type, 0)
            for query_type in ALL_QUERY_TYPES
        },
        "annotation_status_counts": {
            "draft": status_counts.get("draft", 0),
            "human_verified": status_counts.get("human_verified", 0),
        },
        "answerable_queries": sum(record.answerable is True for record in items),
        "unanswerable_queries": sum(
            record.answerable is False or record.query_type == "no_answer"
            for record in items
        ),
        "queries_with_rewrite": sum(
            bool(record.rewritten_query) for record in items
        ),
        "queries_with_history": sum(bool(record.history) for record in items),
    }


def assert_benchmark_ready(
    path: str | Path = DEFAULT_DATASET_PATH,
    *,
    min_queries: int = 30,
    required_query_types: tuple[QueryType, ...] = ALL_QUERY_TYPES,
) -> list[GoldenQuery]:
    """Require at least N real, human-verified queries and type coverage."""
    records = load_dataset(path)

    if len(records) < min_queries:
        raise DatasetValidationError(
            f"Golden Dataset 需要至少 {min_queries} 条问题，当前为 {len(records)} 条"
        )

    draft_ids = [
        record.query_id
        for record in records
        if record.annotation_status != "human_verified"
    ]
    if draft_ids:
        raise DatasetValidationError(
            "以下问题尚未完成真实文档人工标注: " + ", ".join(draft_ids)
        )

    present_types = {record.query_type for record in records}
    missing_types = sorted(set(required_query_types) - present_types)
    if missing_types:
        raise DatasetValidationError(
            "Golden Dataset 缺少问题类型: " + ", ".join(missing_types)
        )

    return records


def main() -> None:
    """Validate a dataset from the command line."""
    parser = argparse.ArgumentParser(description="Validate EnterpriseRAG Golden Dataset")
    parser.add_argument("--path", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--require-benchmark-ready", action="store_true")
    parser.add_argument("--min-queries", type=int, default=30)
    args = parser.parse_args()

    if args.require_benchmark_ready:
        records = assert_benchmark_ready(args.path, min_queries=args.min_queries)
    else:
        records = load_dataset(args.path)

    print(json.dumps(summarize_dataset(records), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
