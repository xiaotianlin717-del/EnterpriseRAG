# Task 8.3 最终验收报告：Reranker 稳定性与 GPU 资源基准

**项目：** EnterpriseRAG
**报告类型：** Task 8.3 Final Acceptance（数据审计 + 异常分析 + 回归测试）
**数据目录：** `backend/evaluation/performance_results/task8_3_stability_v3_20261221_173725`
**数据生成时间（UTC）：** 2026-12-21T09:54:59
**审计脚本：** `backend/evaluation/task8_3_audit.py`
**审计执行时间（UTC）：** 2026-12-21（接管复核）
**结论：** ✅ 通过（360 个 Hybrid+Reranker 请求 0 失败，GPU 采样成功率 97.66%，4 次异常已定位为进程退出竞态，非数据缺陷）

---

## 1. 测试环境

| 项目 | 值 |
|---|---|
| 平台 | Windows 10.0.22631 (win32) |
| GPU | Intel(R) Iris(R) Xe Graphics (iGPU) |
| OpenVINO DEVICE_LUID | `b114010000000000` |
| Windows LUID 过滤串 | `luid_0x00000000_0x000114b1` |
| GPU 报告显存容量 | 6762840064 bytes (≈6.30 GiB, 共享内存) |
| Python | `.venv-openvino` |
| 推理后端 | OpenVINO，设备 GPU |
| Embedding | BGE-M3 dense，OpenVINO GPU，fp32 |
| Reranker | BGE-Reranker-v2-m3，OpenVINO GPU，fp32 |
| Transformers | 4.57.6（PEFT FutureWarning，见 Task 8.4） |

## 2. 测试方法

- 由 `backend/evaluation/task8_3_stability_benchmark_v3.py` 驱动。
- 每一轮（trial）以独立子进程运行真实组件线程池基准 `backend/evaluation/gpu_concurrency_128.py`：
  - 128 个文档块，构建真实 Chroma 向量索引（隔离临时库）。
  - 策略：`dense` / `bm25` / `hybrid` / `hybrid_reranker`。
  - 并发：1 / 5 / 10 / 20；`repeat_per_concurrency = 1`；`external_llm_calls = 0`。
  - 每策略先 warmup 一次，再计时。
- 监控线程以固定间隔（`--interval 3`）采样：
  - 系统 CPU、系统内存。
  - 基准进程树 RSS / CPU（psutil 进程树）。
  - Windows GPU 性能计数器（按 OpenVINO LUID + 进程树 PID 过滤）。
- 延迟分位数（P50/P95/P99）由源基准基于每个请求的样本计算；跨轮均值为描述性统计。
- 本轮共 `--rounds 5`，批次 8 与 16 交替（奇数轮 8→16，偶数轮 16→8），消除顺序偏差。

## 3. 测试配置

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:BGE_RERANKER_BATCH_SIZE = "16"
$env:BGE_RERANKER_MAX_LENGTH = "128"
$env:BGE_RERANKER_OV_MAX_CONCURRENT_REQUESTS = "1"
$env:BGE_RERANKER_OV_PRECISION = "f32"
.\.venv-openvino\Scripts\python.exe -m backend.evaluation.task8_3_stability_benchmark_v3 --rounds 5 --interval 3
```

> 注：批次变量在每轮内由 harness 覆写为 8 或 16；其余变量对所有轮次一致。

## 4. 40 轮实验结果（Hybrid + Reranker 主口径）

2 批次 × 4 并发 × 5 轮 = 40 个聚合单元。下表为跨 5 轮均值与标准差。

| Batch | 并发 | 轮数 | 请求 | 失败 | P50 均值 ms | P95 均值 ms | P95 SD | P99 均值 ms | P99 SD | RPS 均值 | RPS SD |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1 | 5 | 5 | 0 | 1293.050 | 1293.050 | 68.276 | 1293.050 | 68.276 | 0.772 | 0.041 |
| 8 | 5 | 5 | 25 | 0 | 3907.314 | 6138.082 | 201.989 | 6336.156 | 209.916 | 0.783 | 0.026 |
| 8 | 10 | 5 | 50 | 0 | 7290.527 | 12344.538 | 395.552 | 12802.378 | 415.768 | 0.774 | 0.026 |
| 8 | 20 | 5 | 100 | 0 | 13865.186 | 24256.005 | 528.168 | 25192.627 | 546.981 | 0.786 | 0.017 |
| 16 | 1 | 5 | 5 | 0 | 1271.568 | 1271.568 | 55.019 | 1271.568 | 55.019 | 0.785 | 0.035 |
| 16 | 5 | 5 | 25 | 0 | 3867.779 | 6092.594 | 287.008 | 6290.532 | 295.997 | 0.790 | 0.037 |
| 16 | 10 | 5 | 50 | 0 | 7061.477 | 12036.279 | 213.635 | 12470.981 | 227.462 | 0.795 | 0.014 |
| 16 | 20 | 5 | 100 | 0 | 13392.008 | 24180.560 | 684.091 | 25098.583 | 704.845 | 0.789 | 0.022 |

> 当并发 = 1 时单请求，故 P50=P95=P99；标准差来自跨 5 轮。

## 5. 360 个请求统计（数据完整性）

由 `task8_3_audit.py` 从 `raw_results.json` 独立重算，并与 `summary.json` 逐项比对：

| 指标 | 值 | 说明 |
|---|---:|---|
| trial 数 | 10 | 2 批次 × 5 轮 |
| 轮次集合 | {1,2,3,4,5} | 完整 |
| Hybrid+Reranker 请求数 | **360** | 36 请求/轮/批次 × 10 trial |
| Hybrid+Reranker 失败数 | **0** | 全部成功 |
| 全策略请求数 | 1440 | 4 策略 × 360 |
| 全策略失败数 | **0** | 全部成功 |
| `summary.json` 与 `raw_results.json` 一致性 | **True** | 逐字段误差 < 0.01 |

请求数推导：每轮每批次 `(1+5+10+20)=36` 个 reranker 请求 × 5 轮 × 2 批次 = **360**，与任务书口径完全一致。

## 6. P50 / P95 / P99 特征

- 并发 = 1：单请求延迟 ≈ 1.27–1.29 s，P50=P95=P99。
- 并发增加时，P50 随并发近似线性增长；P95 略高于 P50（尾延迟放大）。
- 例：Batch 16 下 P50 从 1.27 s(C=1) → 3.87 s(C=5) → 7.06 s(C=10) → 13.39 s(C=20)，与并发几乎严格成正比（≈1.25 s × 并发）。
- 结论：系统处于**完全串行化推理**状态，延迟≈队列长度×单请求时间。

## 7. RPS（吞吐）

- 所有配置 RPS 稳定在 **0.772–0.795**，随并发几乎不变。
- 吞吐上限 ≈ **0.79–0.80 RPS**，即平均每 ~1.25 s 完成一个请求。
- 并发不带来吞吐提升，只线性放大延迟 → 典型**吞吐饱和**特征。

## 8. GPU Engine（引擎利用率）

| 指标 | 峰值 | 均值区间 |
|---|---:|---|
| GPU Engine（适配器级，per-engine 最大） | **102.168%** | 58.85%–73.32% |
| GPU Engine（进程级，per-engine 最大） | **102.168%** | 69.98%–83.79% |

解释与要求落实：

- **保留原始值**：>100% 的 102.168% 原样保留，不做截断。
- **计数器语义**：Windows `GPU Engine(*)\Utilization Percentage` 按引擎实例聚合，`Max` 为跨引擎/实例的最大值，允许超过 100%；该值表示引擎繁忙程度，不是"占整卡百分比"。
- **适配器级 vs 进程级**：本测试中二者峰值相同（102.168%），说明高负载时该引擎几乎全部由基准进程占用；但需注意适配器级统计涵盖所有进程，不能直接等同于模型独占。
- 进程级均值（69.98%–83.79%）高于适配器级均值，进一步佐证负载主要来自基准进程。

## 9. GPU 内存（共享 vs 专用）

| 指标 | 峰值 MiB | 说明 |
|---|---:|---|
| GPU Adapter Shared | 6234.973 | 适配器全体进程共享内存（含系统/桌面/其它进程） |
| GPU Adapter Dedicated | 0 | iGPU 无独立显存，符合预期 |
| GPU Process Shared | 4565.395 | 基准进程树在适配器上的共享内存 |
| GPU Process Dedicated | 0 | iGPU 无专用显存 |
| GPU Process Local | 4541.336 | 进程本地（实际驻留）显存 |
| GPU Process Non Local | 0 | 无跨适配器非本地内存 |

解释与要求落实：

- **区分共享/专用**：Iris Xe 为集成显卡，专用显存恒为 0，全部走系统共享内存，属正常现象。
- **区分适配器级/进程级**：Adapter Shared（≈6.2 GiB）≠ 模型独占；Process Shared/Local（≈4.5 GiB）才是基准进程树的实际占用。
- **不将适配器整体资源归属模型独占**：已在报告中显式标注。

## 10. CPU

| 指标 | 峰值 | 均值区间 |
|---|---:|---|
| System CPU % | 25.0% | 5.83%–9.06% |
| Process tree CPU %（多核累加） | **156.197%** | 27.22%–71.31% |

- System CPU 峰值仅 25%，说明瓶颈不在 CPU，而在 GPU 推理。
- 进程树 CPU 可 >100%（多核累加），单轮峰值 156%（batch 8 round 5），主要来自 tokenizer/数据搬运与 GPU 驱动线程。

## 11. 进程树 RSS

| 指标 | 峰值 MiB |
|---|---:|
| Process tree RSS | **6944.129**（batch 16 round 2） |
| 其中子进程 RSS | 6941.004 |
| 根进程 RSS | ≈3.5（monitor 宿主） |

- 进程树 RSS 峰值 ≈6.78 GiB，与 GPU 进程共享内存同量级，主要是模型权重 + 向量 + 运行时。
- 根/子进程分别保留，便于区分监控宿主与被测基准。

## 12. GPU Counter 采样成功率

| 指标 | 值 |
|---|---:|
| 采样总数 | 171 |
| 成功 | 167 |
| 失败 | 4 |
| 汇总成功率 | **97.66%** |
| 失败分布 | 4 个 trial 各 1 次（batch8 r3、batch16 r3、batch16 r4、batch8 r4） |

GPU Counter 查询耗时：峰值 4465.3 ms，均值 3430.072 ms；单次采集（含 psutil 进程树）峰值 4493.0 ms，均值 3452.555 ms。

## 13. 异常采样分析（4 次失败的根因）

**现象：** 4 次失败均为 PowerShell `Get-Counter` 抛 `CalledProcessError`（返回码非 0），错误消息为计数器路径查询失败。

**定位证据（`*_resources.json` 逐样本审计）：**

| trial | 样本数 | 失败样本下标 | 是否最后一个样本 |
|---|---:|---:|---|
| batch_8_round_3 | 17 | [16] | 是 |
| batch_8_round_4 | 17 | [16] | 是 |
| batch_16_round_3 | 17 | [16] | 是 |
| batch_16_round_4 | 17 | [16] | 是 |

4/4 失败**全部发生在该轮最后一个样本**，且失败前一样本状态为 `ok`、无后续样本。

**根因：进程退出竞态（process-exit race）。**

- 监控线程在 `process.wait()` 返回前采样最后一条；此时被测子进程（benchmark PID）正在/已经退出。
- 原脚本使用 `$ErrorActionPreference = 'Stop'` + `Get-Counter -ErrorAction Stop`。
- 当 `\GPU Process Memory(pid_XXXX_luid_...)\...` 对应的进程实例在枚举后、采样时消失，`Get-Counter` 产生非终止错误；在 `Stop` 语义下升级为终止错误，整条查询返回非 0，导致整样本失败。
- 独立 8 次诊断测试（查询一个**存活**进程）成功率 100%，与"仅进程退出瞬间失败"一致。

**影响评估：** 良性。失败样本发生在负载**结束之后**，不影响性能数据（性能来自基准自身 JSON 输出，而非监控）。GPU 适配器级计数器本身仍可读取，仅进程级实例缺失。

**修复（已实施，见第 17 节）：**
1. 脚本改为 `$ErrorActionPreference = 'Continue'` + `Get-Counter -ErrorAction SilentlyContinue`，允许进程实例缺失时仍返回适配器级样本。
2. 仅当**适配器级**样本也为空时才判为错误（`adapterRows.Count -eq 0` 守卫），并保留 `query_error` 上下文。
3. `gpu_counter_snapshot` 增加显式参数校验，杜绝 `'int' object is not iterable`。
4. 新增单元测试覆盖参数校验、退出竞态脚本标记、子进程异常、真实 GPU 冒烟。

## 14. Batch 8 / 16 对比

| 并发 | P95 B8 | P95 B16 | P95 变化 | RPS B8 | RPS B16 | RPS 变化 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1293.050 | 1271.568 | **−1.66%** | 0.772 | 0.785 | +1.68% |
| 5 | 6138.082 | 6092.594 | −0.74% | 0.783 | 0.790 | +0.89% |
| 10 | 12344.538 | 12036.279 | **−2.50%** | 0.774 | 0.795 | +2.71% |
| 20 | 24256.005 | 24180.560 | −0.31% | 0.786 | 0.789 | +0.38% |

结论：

- Batch 16 在全部四种并发下均略优（P95 更低、RPS 更高），优势幅度 0.3%–2.7%。
- 差异虽小但方向一致，**Batch 16 确认为后续基准配置**。
- 注意：两者吞吐都 ≈0.79 RPS，说明 batch 增大未突破串行化上限，收益主要来自单次前向利用率提升。

## 15. 性能瓶颈

1. **Reranker GPU 推理完全串行化**：`MAX_CONCURRENT_REQUESTS=1`，单请求耗时 ≈1.25 s，延迟随并发线性增长，吞吐恒 ≈0.79 RPS。
2. **Reranker 占端到端延迟的绝对主导**：同口径下 dense ≈42–50 ms、bm25 <1 ms、hybrid ≈42–50 ms、hybrid+reranker ≈1215–1342 ms（并发 1）。reranker 约占 96–97% 延迟。
3. **候选规模驱动成本**：每请求 128 候选，batch 16 → 8 次前向；候选数与 max_length 直接决定耗时。
4. **GPU 引擎饱和**：GPU Engine 峰值 102%，iGPU 在重排阶段被打满。
5. **CPU 非瓶颈**：System CPU 峰值 25%。

## 16. 下一步优化方案

| 方向 | 措施 | 预期 | 验证方式 |
|---|---|---|---|
| 候选裁剪 | rerank 前将候选 128 → 32/64（先 hybrid 粗排） | 延迟 ↓ 50–75% | 质量-延迟曲线（Task 8.6） |
| 量化 | 切换 `bge-reranker-v2-m3-int8` | 延迟 ↓，精度待评估 | 精度对齐 + 吞吐（Task 9.0） |
| 并发调度 | `MAX_CONCURRENT_REQUESTS` 1→2/4/8 | 可能提升吞吐 | 1/2/4/8 扫描（Task 9.0） |
| 批处理 | 跨请求动态 batching | 提升引擎利用率 | 压测 |
| 长度 | max_length 已 128，评估 96/64 | 延迟 ↓ | 精度-延迟 |
| 监控 | 采样异步化、容忍退出竞态（已修复）、降低查询开销 | 采样 100%、低开销 | 长期采样回归 |

> 上述优化须在 **Task 8.6（检索质量）/ Task 9.0（性能）** 中以统一 Golden Dataset 与多轮重复验证，避免仅凭单轮结论。

## 17. 本轮代码修改与回归

**修改文件：**
- `backend/evaluation/task8_3_stability_benchmark_v3.py`
  - `gpu_counter_snapshot` 增加 `target_pids` 参数校验（拒绝单个 int / bool / str / bytes）。
  - PowerShell 脚本改为容错采样（`Continue` + `SilentlyContinue` + 适配器级空值守卫 + `query_error` 透出）。
- `backend/evaluation/task8_3_audit.py`（新增）：可复现的数据审计脚本。
- `tests/test_task8_3_gpu_counter.py`（新增）：11 个单元测试。

**回归结果：**

```
tests/test_task8_3_gpu_counter.py ........... [100%]
11 passed
```

- 含真实 GPU 冒烟测试（对当前进程查询适配器计数器），修复后实际返回 `ok` 且 `adapter_counter_count > 0`。
- 全套测试基线：`209 passed`（新增前）→ 新增 11 后仍全绿（见 PROJECT_PROGRESS）。

## 18. 验收结论

| 验收项 | 结果 |
|---|---|
| 40 轮 / 10 trial 数据完整 | ✅ |
| 360 个 Hybrid+Reranker 请求、0 失败 | ✅ |
| `summary.json` 与 `raw_results.json` 一致 | ✅ |
| P50/P95/P99、RPS 可复算 | ✅ |
| GPU Engine / Memory / CPU / RSS 原始保留与语义说明 | ✅ |
| 4 次异常采样根因定位（进程退出竞态） | ✅ |
| 监控容错修复 + 参数校验 + 单元测试 | ✅ |
| 回归测试通过 | ✅ |

**Task 8.3 正式验收通过。** 下一步进入 Task 8.4（模型与 Tokenizer 深度审计）。
