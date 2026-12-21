# Task 8.6 RAG 检索质量优化报告

**项目：** EnterpriseRAG
**报告类型：** Task 8.6 Retrieval Optimization（统一对照实验）
**数据集：** Golden Dataset v1.0.0（30 查询 / 15 Chunk / 28 可答）
**评估脚本：** `backend/evaluation/golden_dataset/run_retrieval_experiment.py`
**原始结果：** `backend/evaluation/golden_dataset/retrieval_experiment_results.json`
**测试时间（UTC）：** 2026-12-21
**环境：** Windows / Python `.venv-openvino` / OpenVINO 2026.5.1 / BGE-M3 + BGE-Reranker on Intel Iris Xe (GPU) / fp32
**结论：** ✅ 在 Golden Dataset v1.0 上，**F（Query Rewrite + Hybrid-RRF）** 取得最佳质量/延迟平衡（MRR@5=1.000、NDCG@5=0.989、P95≈84ms）；Reranker 在此小规模清洁语料上**未提升质量反而下降**且延迟增加约 20×，需候选裁剪/阈值化后再评估。

---

## 1. 实验组定义

| 编号 | 策略 | 实现 |
|---|---|---|
| A | Dense | BGE-M3 向量余弦相似度 |
| B | BM25 | jieba 分词 + BM25Okapi (k1=1.5, b=0.75) |
| C | Hybrid（加权） | dense/bm25 min-max 归一化后 0.5/0.5 融合 |
| D | Hybrid + RRF | RRF 融合，k=60 |
| E | Hybrid + Reranker | RRF 候选（top10）→ BGE-Reranker 精排 |
| F | Query Rewrite + Hybrid-RRF | 改写查询 → Dense+BM25 → RRF |
| G | 完整检索链路 | 改写 → RRF → Reranker 精排 |

**参数：** top_k=5，候选 K=10，RRF k=60；每策略对每个查询执行**完整在线链路**计时（查询 embedding、BM25、融合、重排），仅离线索引（Chunk 向量、BM25 语料）预构建一次。

**计时方法说明：** 初次实现曾跨策略复用缓存导致 C/D 延迟被低估；已重构为每策略独立计算，下表为**公平计时**结果（已覆盖旧结果文件）。

## 2. 结果总表（28 个可答查询宏平均）

| 策略 | R@5 | MRR@5 | NDCG@5 | Hit@5 | P50 ms | P95 ms | RPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| A Dense | 1.000 | 0.982 | 0.963 | 1.000 | 48.5 | 56.9 | 20.38 |
| B BM25 | 0.964 | 0.946 | 0.940 | 0.964 | 0.1 | 0.3 | 7553.89 |
| C Hybrid（加权） | 1.000 | 0.976 | 0.973 | 1.000 | 47.2 | 53.5 | 20.74 |
| D Hybrid + RRF | 1.000 | 0.973 | 0.963 | 1.000 | 47.5 | 55.7 | 20.41 |
| E Hybrid + Reranker | 1.000 | 0.964 | 0.943 | 1.000 | 869.7 | 1230.8 | 1.09 |
| **F Rewrite + Hybrid-RRF** | **1.000** | **1.000** | **0.989** | **1.000** | 48.1 | 83.9 | 18.61 |
| G Rewrite + Hybrid + Reranker | 1.000 | 1.000 | 0.977 | 1.000 | 871.3 | 906.6 | 1.13 |

> RPS 为单线程顺序执行的实测吞吐（28 查询 / 总耗时）。

## 3. 无答案与弃答信号

| 查询 | rerank top score |
|---|---:|
| Q027（年会抽奖规则，语料无） | 0.0028 |
| Q028（2026 股票期权条款，语料无） | 0.0004 |

- 两个 no_answer 的 rerank 最高分均 ≈0，与可答查询显著分离，可作为**弃答阈值**依据（详见 Task 8.7）。

## 4. 关键发现

1. **F 综合最优**：Query Rewrite + Hybrid-RRF 取得最高 MRR@5(1.000) 与 NDCG@5(0.989)，延迟与纯 Dense 同量级（P95 84ms vs 57ms），RPS 18.6。
2. **Reranker 在本数据集上反向降低质量**：E 的 MRR@5(0.964)/NDCG@5(0.943) 低于 D(0.973/0.963) 与 A，且 P95≈1231ms、RPS≈1.09，延迟约为 F 的 **15×**。原因：语料仅 15 个 Chunk 且高度干净，RRF 已把正确答案排在顶部，重排器的分数扰动反而改变顺序。
3. **BM25 极快但召回略低**（R@5 0.964）：纯关键词路径在 1 条查询上漏召回；Dense 补齐到 1.000。
4. **改写有效**：F 相对 D，在相同融合基础上 MRR 0.973→1.000、NDCG 0.963→0.989。
5. **G 中重排抵消了改写增益的一部分**（NDCG 0.989→0.977）且代价高昂。

## 5. 推荐方案

- **默认推荐：F（Query Rewrite + Hybrid-RRF）**，质量最高、延迟可接受。
- **Reranker 启用条件（二选一）**：
  - 候选裁剪：先由 Hybrid-RRF 取 top 候选并缩小到 4–8 再重排（当前 10 候选仍过重）；
  - 或用作**弃答/低置信度过滤**而非全量重排（与 Task 8.7 阈值结合）。
- 因当前语料小、召回接近饱和，**上线前必须用更大规模的 Golden Dataset v2 复测** Reranker 是否带来 NDCG 增益。

## 6. 与 Task 8.3 / 8.4 的关联

- Task 8.3：Reranker 是端到端延迟主导（~96%），吞吐饱和 ≈0.79 RPS。
- Task 8.4：Reranker fp32 数值正确，但 INT8 PTQ 崩溃（禁用）。
- 本任务：在质量维度确认，在**当前小语料**上 Reranker 的**收益尚不成立**，成本却确定。此结论必须在候选裁剪 + 更大数据集下再评估。

## 7. 复现

```powershell
$env:HF_HUB_OFFLINE="1"; $env:PYTHONIOENCODING="utf-8"
.\.venv-openvino\Scripts\python.exe -m backend.evaluation.golden_dataset.run_retrieval_experiment
```
