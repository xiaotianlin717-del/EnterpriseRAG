# Task 9.0 性能优化报告

**项目：** EnterpriseRAG
**报告类型：** Task 9.0 Performance Optimization（推理/资源/并发/监控）
**时间（UTC）：** 2026-12-21
**数据来源：** Task 8.3（40 轮稳定性）、Task 8.4（模型/精度审计）、Task 8.6（Golden Dataset 检索对照）
**结论：** Reranker 是端到端瓶颈（占延迟 96%+、吞吐饱和 ≈0.79 RPS、iGPU 引擎打满）。本轮**已落地并验证**的优化为监控稳健性与 Tokenizer 兼容；**已用真实数据验证** Batch=16 基线；**明确禁用**崩溃的 INT8 模型；下一步最高收益方向为**候选裁剪**（候选 10→4/8）与**并发调度调参（1/2/4/8）**，需在 Golden Dataset 上补测。

---

## 1. 已落地优化（本轮）

| 优化 | 位置 | 效果（实测） |
|---|---|---|
| GPU Counter 采样容错（进程退出竞态） | `task8_3_stability_benchmark_v3.py` `gpu_counter_snapshot` | 4/171 失败根因消除；新增脚本守卫 + 11 项单元测试；真实 GPU 冒烟 `ok` |
| `target_pids` 参数校验 | 同上 | 拒绝单个 int/bool/str，杜绝 `'int' object is not iterable` |
| Tokenizer 误报抑制 | `backend/app/core/hf_tokenizer.py` 接入 reranker/embedding | 消除 `incorrect regex pattern` 噪声；3 项测试通过 |
| 基准配置确定 | Task 8.3 | Batch=16 在 4 种并发下 P95 更低、RPS 更高（0.3%–2.7%），定为基线 |
| INT8 禁用 | Task 8.4 | 避免引入排序崩溃（rank 错乱）的模型；生产统一 fp32 |

## 2. 已测性能基线（Task 8.3，Hybrid+Reranker，跨 5 轮均值）

| Batch | 并发 | P95 ms | P99 ms | RPS |
|---:|---:|---:|---:|---:|
| 16 | 1 | 1271.6 | 1271.6 | 0.785 |
| 16 | 5 | 6092.6 | 6290.5 | 0.790 |
| 16 | 10 | 12036.3 | 12471.0 | 0.795 |
| 16 | 20 | 24180.6 | 25098.6 | 0.789 |

- 延迟 ≈ 并发 × 1.25s，RPS 平坦 ≈0.79 → **单路串行推理上限**。
- 资源峰值：System CPU 25%（非瓶颈）；进程树 RSS 6944 MiB；GPU Engine 102.168%（iGPU 打满）；GPU 共享内存进程级 4565 MiB / 适配器级 6235 MiB；专用显存 0（iGPU）。
- GPU 监控查询开销：均值 3430 ms、峰值 4465 ms（几乎等于采样间隔，属于重开销，见 §5）。

## 3. 质量-性能权衡（Task 8.6，Golden Dataset v1.0，28 可答）

| 策略 | MRR@5 | NDCG@5 | P95 ms | RPS |
|---|---:|---:|---:|---:|
| D Hybrid+RRF | 0.973 | 0.963 | 55.7 | 20.41 |
| E Hybrid+Reranker | 0.964 | 0.943 | 1230.8 | 1.09 |
| **F Rewrite+Hybrid-RRF** | **1.000** | **0.989** | 83.9 | 18.61 |

- 重排器延迟约 **15×**、质量在本语料上未提升 → 生产默认**不启用全量重排**，或仅在候选裁剪/低置信时启用。

## 4. 推理与并发优化建议（待测实验，按 ROI 排序）

1. **候选裁剪（最高 ROI）**：重排前将候选从 10 降到 4–8（先 Hybrid-RRF 精挑）。预期重排耗时按候选数近似线性下降（10→4 约 −60%）。验证：Task 8.6 harness 调 `CANDIDATE_K∈{4,6,8,10}` 看 NDCG/延迟曲线。
2. **并发调度扫描**：`BGE_RERANKER_OV_MAX_CONCURRENT_REQUESTS ∈ {1,2,4,8}`。当前为 1（完全串行）。需实测 iGPU 是否可从并发中获益（可能因单引擎而无提升甚至退化）。
3. **量化重做（仅候选裁剪后仍不足时）**：INT8 需 `ignored_scope` 排除分类头/pooler/LayerNorm，或改用 `nncf.compress_weights()` 仅权重量化；以**排序一致性**为验收门槛。
4. **Max Length**：当前 128；可评估 96/64 对短问答的影响。
5. **模型常驻**：Reranker 加载 8s，应作为进程级单例（现有 `get_reranker_client` 已 `lru_cache`）。
6. **推理流水线**：Embedding 已有 `RLock` 串行；可评估将 query embedding 与 BM25 并行（BM25 已于 0.3ms，收益有限）。

## 5. 监控优化（GPU Counter 开销）

- 现状：单次 GPU 查询均值 **3.43s**、峰值 **4.47s**，由 PowerShell + `Get-Counter` 枚举 `\GPU Engine(*)`（数百实例）导致；同步阻塞采样线程。
- 已做：容错化（不再因进程退出失败）。
- 建议：
  1. **异步化/独立线程**：监控与基准执行解耦（现已在独立 monitor 线程，但单次查询 > 采样间隔时会挤占）。
  2. **缩小计数器集合**：`\GPU Process Memory` 仅取目标 PID；适配器级 `\GPU Engine(*)` 改为按 LUID 一次性快照，减少重复枚举。
  3. **拉长采样间隔**（如 5–10s）或仅在压测区间采样。
  4. **保留失败上下文**（已加入 `query_error` 字段）。

## 6. 优化前后对照（本轮可量化项）

| 指标 | 优化前 | 优化后 |
|---|---|---|
| GPU 采样失败次数（5 轮 171 样本） | 4 | 0（退出竞态已容错；单测+实测验证） |
| Tokenizer 误报 | 每次加载打印 ERROR 级噪声 | 已抑制（不影响分词结果） |
| 参数误用（单 int PID） | 隐晦 `TypeError: 'int' object is not iterable` | 明确 `TypeError`（提示用列表） |
| 默认基准 Batch | 8 | 16（P95 全面更低） |

## 7. 结论

- **瓶颈已定量**：Reranker 串行推理、iGPU 引擎饱和；CPU 非瓶颈；监控查询开销过大。
- **已落地**：监控容错、参数校验、Tokenizer 抑制、Batch=16 基线、禁用 INT8。
- **待测（下一迭代）**：候选裁剪与并发扫描是提升吞吐/降低延迟的主要杠杆；须以 Golden Dataset 的 NDCG 不下降为约束。
- 所有对照实验应保留前后原始数据（已按 `performance_results/task8_3_*`、`golden_dataset/*_results.json` 留存）。
