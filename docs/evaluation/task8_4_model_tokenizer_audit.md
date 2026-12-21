# Task 8.4 模型与 Tokenizer 深度审计报告

**项目：** EnterpriseRAG
**报告类型：** Task 8.4 Model & Tokenizer Deep Audit
**审计脚本：**
- `backend/evaluation/task8_4_audit.py`（环境 + Tokenizer + Reranker 批处理/设备）
- `backend/evaluation/parity_torch_vs_openvino.py`（原始 PyTorch vs OpenVINO 一致性）
- `backend/evaluation/diagnose_int8_reranker.py`（INT8 崩溃诊断）
**原始输出：** `backend/evaluation/performance_results/task8_4/task8_4_audit.json`
**审计时间（UTC）：** 2026-12-21
**结论：** ✅ OpenVINO fp32 与原始模型数值一致（max diff 6e-6）；⚠️ INT8 重排模型严重崩溃，**不可用于生产**；✅ Tokenizer 正确，`incorrect regex pattern` 警告为误报（已安全抑制）。

---

## 1. 运行时环境版本（实测）

| 组件 | 版本 |
|---|---|
| transformers | 4.57.6 |
| tokenizers | 0.22.2 |
| peft | 0.22.0 |
| openvino | 2026.5.1 |
| optimum | 2.3.1 |
| optimum-intel | 2.2.0 |
| torch | 2.15.0 (**+cpu**，无 CUDA) |
| numpy | 2.5.5 |
| FlagEmbedding | 1.4.2 |
| sentencepiece | 0.2.3 |

**PEFT 兼容告警（已确认，非错误）：**

```
FutureWarning: Support for Transformers < 5.6 is deprecated in PEFT ...
You have Transformers 4.57.6. Please upgrade to Transformers >= 5.6.
```

- 来源：`peft/import_utils.py`，仅在导入 `peft` 时触发。
- 影响：无。OpenVINO 推理链路不依赖 PEFT 的高版本特性；PEFT 仅为 FlagEmbedding 的间接依赖。
- 处置：**暂不升级** transformers（4.57.6→5.x 属破坏性大版本升级，须在独立环境验证，见第 9 节）。当前保持版本锁定，仅在测试中把该告警视为已知噪声。

## 2. OpenVINO 实际执行设备（实测）

| 项目 | 值 |
|---|---|
| FULL_DEVICE_NAME | Intel(R) Iris(R) Xe Graphics (iGPU) |
| DEVICE_LUID | `b114010000000000` |
| GPU 显存容量 | 6762840064 bytes（≈6.30 GiB，共享） |
| Reranker EXECUTION_DEVICES | `['GPU.0']` |
| Reranker 推理精度属性 | `float32` |

结论：模型**确实运行在 Intel GPU（GPU.0）**，fp32 精度，与配置一致。

## 3. Tokenizer 深度审计

### 3.1 结构

| 属性 | 值 |
|---|---|
| 类 | XLMRobertaTokenizerFast（fast）/ XLMRobertaTokenizer（slow，embedding 使用） |
| 词表大小 | 250002 |
| model_max_length | 8192 |
| pre_tokenizer | **Metaspace**（sentencepiece 风格） |
| normalizer | Sequence |
| model | **Unigram** |
| 特殊 token | `<s>`=0, `<pad>`=1, `</s>`=2, `<unk>`=3, `<mask>`=250001 |

### 3.2 输入类别实验（实测）

| 用例 | 字符数 | token 数 | 是否截断 | 往返非空 | 耗时 ms |
|---|---:|---:|---|---|---:|
| 中文 | 24 | 17 | 否 | ✅ | 0.34 |
| 英文 | 74 | 19 | 否 | ✅ | 0.34 |
| 中英混合 | 44 | 21 | 否 | ✅ | 0.17 |
| 特殊字符（￥%©#@★制表/省略号） | 51 | 28 | 否 | ✅ | 0.16 |
| 长文本 | 2400 | 1603 | 否（<8192） | ✅ | 1.81 |
| 空输入（仅空白） | 3 | 2 | 否 | —（仅特殊 token） | 0.07 |
| 长文本截断 @128 | 2400 | 128 | ✅ | — | — |

结论：
- 中文、英文、中英混合、特殊字符均正确编码并可往返解码。
- 长文本在 8192 内不截断；强制 `max_length=128` 时正确截断到 128。
- 空/空白输入仅产出 `[<s>, </s>]` 两个特殊 token，不会报错。

### 3.3 `incorrect regex pattern` 警告（重点）

**警告原文：**

```
The tokenizer you are loading from '...bge-reranker-v2-m3-fp32' with an incorrect regex pattern:
https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503/discussions/84...
You should set the `fix_mistral_regex=True` flag ...
```

**判定：对本项目为误报（false positive）。证据：**

1. 该 tokenizer 的 pre_tokenizer 是 **`Metaspace`**（sentencepiece），模型为 **`Unigram`**，并非 Mistral/ByteLevel 分词器。
2. 尝试 `fix_mistral_regex=True` **直接抛错**：
   ```
   TypeError: 'tokenizers.pre_tokenizers.Metaspace' object does not support item assignment
   ```
   即 transformers 的修复逻辑假设 pre_tokenizer 是可索引列表（ByteLevel），对 Metaspace 不成立。
3. 不加该标志时，中文样本正确往返：`企业知识库检索增强` → `[0,6,2997,21001,30094,61026,20615,46376,2]` → `企业知识库检索增强`。

**处置（已实施）：**
- 新增 `backend/app/core/hf_tokenizer.py`，提供 `load_local_tokenizer()`，在加载期间**仅**抑制 `transformers.tokenization_utils_base` 的该条 WARNING，加载后恢复原日志级别。
- 已接入 `backend/app/reranker/openvino_backend.py` 与 `backend/app/embedding/openvino_backend.py`。
- 新增 `tests/test_hf_tokenizer.py`（3 个用例）：验证日志级别恢复、真实 tokenizer 往返、加载不产生该警告。

## 4. Reranker 推理审计

| 指标 | 值 |
|---|---:|
| 模型加载耗时 | 8049.9 ms |
| 单请求（4 候选，batch=1） | 464.5 ms（含首次） |
| batch=1 稳态 | 262.4 ms |
| batch=4 | 170.5 ms |
| batch=8 | 168.4 ms |
| batch=16 | 175.4 ms |
| 输出一致性（batch 1/4/8/16 排序） | **完全一致** ✅ |

- **Batch 不变性**：4 个候选在 batch 1/4/8/16 下得分完全相同（`[0.085051, 0.009149, 0.000017, 0.021542]`），排序一致 → 批处理不改变结果，可安全用于吞吐优化。
- batch 4→16 单批耗时基本持平（168–175 ms），说明在候选 ≤16、max_length=128 时 GPU 未因更大 batch 明显变慢；吞吐提升来自摊薄固定开销。

## 5. 原始 PyTorch vs OpenVINO 一致性（实测）

| 候选 | PyTorch logits | OpenVINO logits |
|---|---:|---:|
| 1 | -2.37563 | -2.37562 |
| 2 | -4.68486 | -4.68487 |
| 3 | -10.99384 | -10.99383 |
| 4 | -3.81596 | -3.81597 |

- **max abs diff = 6e-6，mean abs diff = 4e-6，排序完全一致（rank_match=true）**。
- 结论：OpenVINO fp32 转换**数值忠实**，可直接替代原始 PyTorch 推理。

## 6. INT8 重排模型审计（关键缺陷）

`models/openvino/bge-reranker-v2-m3-int8` 由 `backend/evaluation/quantization/quantize_reranker_int8.py` 使用 **NNCF PTQ（PERFORMANCE preset，target GPU）** 在真实语料（≤300 chunk × 3 query）上校准生成，权重 2271MB→570MB。

**实测结果（fp32 vs INT8，原始 logits，max_length=128）：**

| 候选 | fp32 logits | INT8 logits (hint=f32) | INT8 logits (hint=auto) |
|---|---:|---:|---:|
| 1 | -2.37562 | -0.89799 | -0.71729 |
| 2 | -4.68487 | -0.76313 | -0.75928 |
| 3 | -10.99383 | -0.98073 | -0.96924 |
| 4 | -3.81597 | -0.93182 | -0.72754 |

- fp32 logits 跨度 ≈ 8.6；INT8 logits 被压缩到 ≈ −0.7 ~ −0.98（跨度 ≈ 0.2），**接近常数**。
- 归一化后 INT8 得分全部落在 0.27–0.32 区间，`max_abs_diff = 0.309`，**rank_match = false**（排序被破坏）。

**根因：** NNCF 全图 PTQ 把序列分类头（单 logit 输出）与注意力权重一并量化，导致输出塌缩为近似常量；reranker 的打分头对量化极度敏感，PERFORMANCE preset 不适用。

**结论与处置：**
- **INT8 模型当前不可用于生产/演示**，禁止在 RAG 链路启用。
- 后续（Task 9.0）若要量化，应采用：
  1. `ignored_scope` 排除分类头 / pooler / LayerNorm；
  2. 或改用 `nncf.compress_weights()` 仅做权重量化（INT8/INT4），保留激活为 fp32；
  3. 用 Golden Dataset 的 rerank 排序一致性作为验收门槛（NDCG/排序相关性），而非仅看尺寸。
- 在此之前，**基准与生产统一使用 fp32**（与 Task 8.3 配置一致）。

## 7. 显存与内存

- Reranker fp32 权重 ≈ 2.27 GB（`openvino_model.bin` 2271088804 B）。
- iGPU 无专用显存，全部共享系统内存（见 Task 8.3 报告 GPU 内存分析）。
- 加载耗时 ~8 s（含 GPU 编译/权重上传），应作为服务常驻单例，避免重复加载。

## 8. 结论汇总

| 审计项 | 结果 |
|---|---|
| OpenVINO 实际执行设备可验证 | ✅ GPU.0，f32 |
| 中文/英文/混合/特殊字符/长文本/空输入 Tokenizer | ✅ 全部正确 |
| 长文本截断 | ✅ 正确 |
| Batch 8/16 输出一致性 | ✅ 完全一致 |
| 原始 vs OpenVINO 推理一致性 | ✅ max diff 6e-6，排序一致 |
| Tokenizer regex 警告 | ✅ 确认为误报，已安全抑制 |
| PEFT 兼容告警 | ✅ 非阻塞，暂不升级 |
| INT8 重排模型 | ❌ 严重崩溃，禁用，需重做量化 |

## 9. 依赖升级建议

- **transformers 4.57.6**：保持。升级到 5.x 为破坏性变更，须在独立 venv 验证 tokenizer/模型加载/optimum-intel 兼容后再切换。
- **PEFT**：无需单独升级；其告警不影响推理。
- 任何升级都先在隔离环境验证，再回填主环境。

## 10. 复现命令

```powershell
$env:HF_HUB_OFFLINE = "1"; $env:PYTHONIOENCODING = "utf-8"
.\.venv-openvino\Scripts\python.exe -m backend.evaluation.task8_4_audit
.\.venv-openvino\Scripts\python.exe -m backend.evaluation.parity_torch_vs_openvino
.\.venv-openvino\Scripts\python.exe -m backend.evaluation.diagnose_int8_reranker
.\.venv-openvino\Scripts\python.exe -m pytest tests/test_hf_tokenizer.py -q
```
