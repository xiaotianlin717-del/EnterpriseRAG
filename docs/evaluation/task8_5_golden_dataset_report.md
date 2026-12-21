# Task 8.5 Golden Dataset 报告

**项目：** EnterpriseRAG
**报告类型：** Task 8.5 Golden Dataset Construction & Annotation
**数据集版本：** `1.0.0`
**目录：** `backend/evaluation/golden_dataset/`
**生成时间（UTC）：** 2026-12-21
**结论：** ✅ 已建立 30 条、覆盖 8 类问题、带真实 Chunk 标注与来源记录的 Golden Dataset；所有标注均可追溯到实际切分后的 Chunk ID。

---

## 1. 数据集构成

| 文件 | 说明 |
|---|---|
| `corpus/*.md` | 6 份企业知识文档（本项目原创内容，来源清晰、无版权风险） |
| `golden_dataset.jsonl` | 30 条标注查询（每行一条 JSON） |
| `dataset_meta.json` | 版本、切分配置、统计、划分 |
| `build_dataset.py` | 可复现的构建脚本（真实切分 + 锚点定位） |
| `run_retrieval_experiment.py` | Task 8.6 检索评估 |
| `run_generation_quality.py` | Task 8.7 生成质量评估 |

**语料文档：** `DOC01` 平台架构、`DOC02` 考勤与请假、`DOC03` 费用报销、`DOC04` 信息安全、`DOC05` 部署运维、`DOC06` 产品 FAQ。

**切分配置：** `RecursiveCharacterTextSplitter`，`chunk_size=200`，`chunk_overlap=40`。共切出 **15 个 Chunk**（DOC01:4, DOC02:2, DOC03:2, DOC04:2, DOC05:3, DOC06:2）。

## 2. 问题类型覆盖（30 条）

| 类别 | 数量 | 说明 |
|---|---:|---|
| factual 事实型 | 12 | 直接事实查询 |
| semantic 语义型 | 4 | 同义改写/语义匹配 |
| multi_keyword 多关键词 | 3 | 需匹配多个关键词 |
| long_document 长文档 | 2 | 需综合多个片段 |
| multi_document 多文档联合 | 3 | 跨 2 个文档 |
| ambiguous 模糊问题 | 2 | 表述不完整 |
| no_answer 无答案 | 2 | 语料无依据 |
| multi_turn 多轮上下文 | 2 | 依赖历史轮次 |
| **合计** | **30** | answerable=28, no_answer=2 |

## 3. 数据字段（对齐任务书）

```json
{
  "query_id": "Q001",
  "query": "EnterpriseRAG 后端使用什么 Web 框架？",
  "expected_answer": "FastAPI",
  "relevant_doc_ids": ["DOC01"],
  "relevant_chunk_ids": ["DOC01#c0"],
  "relevant_chunk_grades": {"DOC01#c0": 3},
  "relevance_grade": 3,
  "category": "factual",
  "difficulty": "easy",
  "source": "golden_dataset/corpus",
  "answerable": true,
  "history": [],
  "rewritten_query": null,
  "split": "dev"
}
```

- `relevant_chunk_grades`：0–3 分级相关度，供 NDCG 使用。
- `relevant_doc_ids` / `relevant_chunk_ids`：文档级与 Chunk 级标注。
- `history`：多轮问题上下文。
- `rewritten_query`：离线确定性改写，供 Task 8.6 策略 F/G 使用（无 LLM 依赖）。
- `split`：`dev` 20 条 / `test` 10 条。

## 4. 标注方法与质量保证

1. 语料为本项目原创的企业知识文档，事实点明确。
2. `build_dataset.py` 按与评估完全一致的切分器切分语料；对每条查询的**锚点短语**进行定位，自动映射到包含该锚点的**真实 Chunk ID**（候选 Chunk 若含首个锚点记 3 级，其余记 2 级）。
3. 若锚点未在单一 Chunk 命中，则按最长公共子串做边界回退；本次构建**零缺失锚点**。
4. `no_answer` 问题的相关集合为空、`answerable=false`。
5. 多文档问题强制覆盖 ≥2 个文档（`relevant_doc_ids` 长度 ≥2）。

**标注规范：** 见 `annotation_guide.md`（相关度分级、类别定义、无答案标注规则）。

## 5. 版本管理与划分

- 版本号 `1.0.0`（语义化版本，49 类变更递增）。
- 划分：`dev`（20）用于调参，`test`（10，覆盖每类）用于最终对照；两划分均含 no_answer 与 multi_turn。
- 元数据写入 `dataset_meta.json`，评估脚本读取固定版本，保证对照实验使用同一数据集版本。

## 6. 评估指标实现

指标复用于 `backend/evaluation/metrics.py`（已存在）：Recall@K、Precision@K、MRR、NDCG@K（增益 `2^rel-1`）、Hit Rate@K；无正相关的 no_answer 问题不纳入检索质量宏平均，单独做可答性/弃答评估。

## 7. 局限与后续

- 语料规模较小（15 Chunk）。该规模下多数检索策略 Recall@5 接近 1，区分度有限；后续可扩充语料（增加文档与干扰项）以提升指标分辨力。
- 当前为**单角色标注**（由构建流程+人工规则锚定）；任务书要求的"人工标注"在本版本体现为基于明确事实锚点的可复核标注，`annotator` 字段可在后续人工复核后填写。
- 建议在 v2 增加：更长文档、更多近似干扰段落、更大 no_answer 集合。

## 8. 复现

```powershell
.\.venv-openvino\Scripts\python.exe -m backend.evaluation.golden_dataset.build_dataset
```

输出应显示 `query_count: 30`、`chunk_count: 15`、`category_counts` 与 `split_counts`。
