# Task 8.7 完整 RAG 生成质量报告

**项目：** EnterpriseRAG
**报告类型：** Task 8.7 Generation Quality（生成/引用/弃答/上下文忠实度）
**数据集：** Golden Dataset v1.0.0（30 查询 / 28 可答 / 2 无答案）
**评估脚本：** `backend/evaluation/golden_dataset/run_generation_quality.py`
**原始结果：** `backend/evaluation/golden_dataset/generation_quality_results.json`
**检索策略：** F（Query Rewrite + Hybrid-RRF，top_k=5）
**测试时间（UTC）：** 2026-12-21
**结论：** ✅ 上下文可支撑回答（token 级证据召回 0.7765），主引用块忠实度 0.6897；弃答信号在阈值 0.05 下对全部 30 条查询判定准确（abstain_accuracy=1.0，无答案最高分 0.0028 vs 可答最低分 0.0537）。

---

## 1. 完整链路与评估边界

系统链路（见 `backend/app/api/v1/chat.py`）：

```
User Query → Query Rewrite → Retrieval(Hybrid+RRF) → Rerank(可选) → Context 构造 → LLM → Answer → Citation([来源N])
```

`chat.py` 已实现的生成侧契约：
- `_build_sources(results)`：将检索结果映射为 `RAGSource`（含文档名 + chunk）。
- `_build_context(results)`：上下文按块拼接，并带 `文本块 ID：{chunk_id}` 便于追溯。
- `_validate_citations(answer, source_count)`：校验回答中的 `[来源N]` 索引是否落在有效来源范围内，剔除越界引用。
- 弃答：检索不到足够依据时返回“未在知识库中找到依据”（`retrieval_count=0` 等分支）。

**评估边界（如实说明）：**
- 本环境配置了 `LLM_API_KEY`，但为避免外网调用、成本与不确定性，本次 Task 8.7 采用**离线、确定性**评估：重点度量 LLM 所消费的**上下文/引用/弃答契约**，不发起真实 LLM 请求。
- 因此本报告**不包含**真实 LLM 文本的 Exact Match / 人工 Faithfulness 评分；这些需要开启真实生成后另行评估。下方给出可复现的、与 LLM 无关的客观指标。

## 2. 指标与结果

| 指标 | 值 | 含义 |
|---|---:|---|
| context_evidence_recall | **0.7765** | 期望答案的关键词项在 top-5 上下文中的 token 级召回（衡量“上下文是否含足量证据”） |
| mean_faithfulness | **0.6897** | 期望答案关键项在主引用块（rerank top-1）中的占比（衡量“引用是否指向真实证据”） |
| answer_in_context_rate_exact | 0.3571 | 期望答案**原串**精确出现在上下文的比例（受改写措辞影响，仅作参照） |
| abstain_accuracy | **1.0000** | 弃答判定与 answerable 标签一致的比例（30/30） |
| no_answer_top_score_max | 0.0028 | 无答案查询的 rerank 最高分上限 |
| answerable_top_score_min | 0.0537 | 可答查询的 rerank 最高分下限 |
| answerable_abstain_rate | 0.0000 | 可答查询被误弃答的比例（0%） |

**弃答阈值：** `0.05`。可答查询最低分 0.0537 > 0.05，无答案最高分 0.0028 < 0.05，分离干净 → 该阈值可在 0.003~0.05 区间任取，建议 0.02–0.05。

## 3. 分析

1. **上下文充分性**：token 级证据召回 0.7765，说明 top-5 上下文对绝大多数可答查询已包含期望答案的要点；未达 1.0 的部分主要是期望答案为综合概括、其个别词项与原文措辞不同。
2. **引用忠实度**：主引用块（rank-1）对期望答案关键项的覆盖为 0.6897；结合 Task 8.6 的 MRR@5=1.0（首个相关块位于第 1 位），说明被引用的块确实是相关块，但单块内容对“综合型答案”只覆盖部分要点 → 需要多块引用（top-k 全部作为引用来源）。
3. **弃答可靠性**：rerank 分数对“有/无依据”区分度极高（0.0028 vs ≥0.0537），支持基于 rerank top-score 的弃答策略。
4. **精确串匹配的局限**：`answer_in_context_rate_exact` 仅 0.36，说明 expected_answer 多为规范化概括而非原文子串，**不应**用精确串匹配作为主指标；应使用 token 级召回/忠实度或人工/LLM 评判。

## 4. 多轮与历史上下文

- Golden Dataset 含 2 条 multi_turn（Q029、Q030），依赖 `history` 字段消解指代（如“那超过 5000 元…”）。
- 检索实验对 multi_turn 使用 `rewritten_query`（已把指代补全为完整语义），从而可在离线、不调用 LLM 的情况下复现多轮检索。
- 在线链路 (`chat.py`) 通过 `retrieval_query` 结合历史构造检索问题（见 `rag_ask` 中 `retrieval_query != question` 分支）。

## 5. 生成侧改进建议

1. **多块引用**：把 top-k（而非仅 top-1）作为引用来源，提升综合型答案的忠实度与可追溯性。
2. **弃答阈值**：采用 rerank top-score 阈值（0.02–0.05）作为无答案判定，替代/补充纯相似度阈值。
3. **引用校验**：保留 `_validate_citations` 的越界剔除，并记录无效引用日志。
4. **确定性生成基线**：在无 LLM 时提供“抽取式答案”（取主引用块相关句）+ 强制附 `[来源N]`，保证引用可验证。
5. **开启真实 LLM 评估**（后续）：使用 DeepSeek 生成后再计算 Exact Match 与 LLM/人工 Faithfulness，并保持相同数据集版本与检索策略。

## 6. 复现

```powershell
$env:HF_HUB_OFFLINE="1"; $env:PYTHONIOENCODING="utf-8"
.\.venv-openvino\Scripts\python.exe -m backend.evaluation.golden_dataset.run_generation_quality
```
