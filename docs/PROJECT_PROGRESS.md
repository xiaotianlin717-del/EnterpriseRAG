# EnterpriseRAG 项目进度记录

> 本文件为项目阶段进度统一记录。每次阶段推进更新：当前阶段、已完成工作、修改文件、测试结果、性能数据、遗留事项、下一阶段。

---

## 阶段总览

| 阶段 | 任务 | 状态 |
|---|---|---|
| 第一阶段 | 项目接管与现状审计 | ✅ 完成 |
| 第二阶段 | Task 8.3 稳定性最终验收 | ✅ 完成 |
| 第三阶段 | Task 8.4 模型与 Tokenizer 深度审计 | ✅ 完成 |
| 第四阶段 | Task 8.5 Golden Dataset / 8.6 检索优化 / 8.7 生成质量 | ✅ 完成 |
| 第五阶段 | Task 8.8 前后端验收 / 8.9 安全审计 / 9.0 性能优化 / 9.1 部署 | ✅ 完成 |
| 第六阶段 | GitHub 发布材料 / 最终交付报告 / 演示准备 | ✅ 完成（见最终交付报告待办清单） |

---

## 阶段一：项目接管与现状审计

**时间：** 2026-12-21

**已完成工作：**
- 检查 Git 状态：分支 `main`，2 个历史提交；工作区含大量未跟踪模块（backend app/db/embedding/reranker/services/vectorstore、frontend、tests、evaluation）。
- 审查代码结构：FastAPI 后端（users/documents/chat/conversations 路由）、OpenVINO embedding/reranker、Chroma 向量库、BM25、RRF、Query Rewrite、文档摄取/解析/切分。
- 阅读历史审计报告与 Task 8.3 原始结果。
- 运行测试基线：`209 passed`（1 个 PEFT FutureWarning）。

**修改文件：** 无（仅审计）。

**测试结果：** `pytest -q` → 209 passed, 1 warning。

**性能数据：** 见阶段二。

**遗留事项：**
- 根目录存在大量临时产物（*.zip、*.txt、*.ps1、备份文件），需在 GitHub 发布阶段清理。
- `.venv` 与 `.venv-openvino` 双环境，交付统一使用 `.venv-openvino`。

**下一阶段：** Task 8.3 最终验收。

---

## 阶段二：Task 8.3 稳定性最终验收

**时间：** 2026-12-21

**已完成工作：**
- 审计 `task8_3_stability_v3_20261221_173725` 全部产物（stability_report.md / summary.json / raw_results.json / detailed_results.csv / 各轮 JSON+log+resources / gpu_identity.json）。
- 新增可复现审计脚本 `backend/evaluation/task8_3_audit.py`，独立重算并与 summary 比对。
- 复核 360 个 Hybrid+Reranker 请求、0 失败；全策略 1440 请求、0 失败。
- 定位 4 次 GPU 采样失败根因：**进程退出竞态**（4/4 均发生在该轮最后一个样本）。
- 修复 `gpu_counter_snapshot`：参数校验 + PowerShell 容错采样 + 适配器级空值守卫。
- 新增 11 个单元测试（含真实 GPU 冒烟）。
- 产出正式报告 `docs/evaluation/task8_3_final_report.md`。

**修改文件：**
- `backend/evaluation/task8_3_stability_benchmark_v3.py`（修复）
- `backend/evaluation/task8_3_audit.py`（新增）
- `tests/test_task8_3_gpu_counter.py`（新增）
- `docs/evaluation/task8_3_final_report.md`（新增）

**测试结果：**
- `pytest tests/test_task8_3_gpu_counter.py -q` → 11 passed。
- 审计脚本输出：trials=10, rounds=[1..5], batches=[8,16], hybrid_reranker_requests=360, failed=0, summary_matches_raw=true, gpu 采样 171/167/4（97.66%）。

**性能数据（Hybrid+Reranker，跨 5 轮均值）：**

| Batch | 并发 | P95 ms | P99 ms | RPS |
|---:|---:|---:|---:|---:|
| 8 | 1 | 1293.050 | 1293.050 | 0.772 |
| 8 | 5 | 6138.082 | 6336.156 | 0.783 |
| 8 | 10 | 12344.538 | 12802.378 | 0.774 |
| 8 | 20 | 24256.005 | 25192.627 | 0.786 |
| 16 | 1 | 1271.568 | 1271.568 | 0.785 |
| 16 | 5 | 6092.594 | 6290.532 | 0.790 |
| 16 | 10 | 12036.279 | 12470.981 | 0.795 |
| 16 | 20 | 24180.560 | 25098.583 | 0.789 |

- 资源峰值：System CPU 25.0%；进程树 RSS 6944.129 MiB；GPU Engine 适配器/进程 102.168%；GPU 适配器共享 6234.973 MiB；GPU 进程共享 4565.395 MiB；专用显存 0（iGPU）。
- GPU Counter 查询：均值 3430 ms，峰值 4465 ms。

**结论：** 吞吐饱和（≈0.79 RPS），延迟随并发线性增长，Reranker 串行推理为绝对瓶颈。Batch 16 确认为基准配置。

**遗留事项：**
- 需在 Task 8.6/9.0 中以 Golden Dataset + 多轮重复验证候选裁剪、INT8、并发调度等优化。

**下一阶段：** Task 8.4 模型与 Tokenizer 深度审计。

---

## 阶段三：Task 8.4 模型与 Tokenizer 深度审计

**时间：** 2026-12-21

**已完成工作：**
- 实测运行时版本：transformers 4.57.6 / tokenizers 0.22.2 / peft 0.22.0 / openvino 2026.5.1 / optimum 2.3.1 / optimum-intel 2.2.0 / torch 2.15.0+cpu。
- 验证实际执行设备：GPU.0（Intel Iris Xe），f32。
- Tokenizer 全类别实验（中/英/混合/特殊字符/长文本/空输入/截断）全部通过；确认 pre_tokenizer=Metaspace、Unigram。
- 确认 `incorrect regex pattern` 为误报（`fix_mistral_regex=True` 反而崩溃），新增 `hf_tokenizer.py` 安全抑制并接入 reranker/embedding。
- 原始 PyTorch vs OpenVINO 一致性：max abs diff 6e-6，排序完全一致。
- Batch 1/4/8/16 输出完全一致（批不变性）。
- 发现 INT8 重排模型严重崩溃（logits 塌缩为近似常量，rank 错乱），标记禁用。

**修改文件：**
- `backend/app/core/hf_tokenizer.py`（新增）
- `backend/app/reranker/openvino_backend.py`（改用 helper）
- `backend/app/embedding/openvino_backend.py`（改用 helper）
- `backend/evaluation/task8_4_audit.py`（新增）
- `backend/evaluation/parity_torch_vs_openvino.py`（新增）
- `backend/evaluation/diagnose_int8_reranker.py`（新增）
- `tests/test_hf_tokenizer.py`（新增）
- `docs/evaluation/task8_4_model_tokenizer_audit.md`（新增）

**测试结果：**
- `pytest tests/test_hf_tokenizer.py -q` → 3 passed。
- `pytest tests/test_reranker_backends.py tests/test_reranker_model.py tests/test_reranker_batch.py -q` → 14 passed。

**性能数据：**
- Reranker 加载 8049.9 ms；单请求(batch=1) 262–464 ms；batch 4/8/16 稳态 168–175 ms。
- PyTorch↔OpenVINO logits max diff 6e-6。

**遗留事项：**
- INT8 需按 `ignored_scope` 排除分类头或改用权重压缩重做（Task 9.0）。
- transformers 升级须独立环境验证。

**下一阶段：** Task 8.5 Golden Dataset。

---

## 阶段四：Task 8.5 Golden Dataset / 8.6 检索优化 / 8.7 生成质量

**时间：** 2026-12-21

**已完成工作：**
- Task 8.5：建立 `backend/evaluation/golden_dataset/`（原创语料 6 篇 → 15 Chunk；30 条标注查询，覆盖 factual/semantic/multi_keyword/long_document/multi_document/ambiguous/no_answer/multi_turn；含来源、版本、划分、标注规范）。
- Task 8.6：实现并运行 A–G 七组检索对照实验（生产 embedding/BM25/RRF/reranker，公平计时）。
- Task 8.7：实现并运行离线确定性生成质量评估（上下文证据召回、引用忠实度、弃答准确率）。

**新增文件：**
- `backend/evaluation/golden_dataset/corpus/DOC01..DOC06*.md`
- `backend/evaluation/golden_dataset/build_dataset.py`
- `backend/evaluation/golden_dataset/golden_dataset.jsonl`、`dataset_meta.json`
- `backend/evaluation/golden_dataset/run_retrieval_experiment.py`、`run_generation_quality.py`
- `docs/evaluation/task8_5_golden_dataset_report.md`、`task8_6_retrieval_optimization.md`、`task8_7_generation_quality.md`

**测试/实验数据（Golden Dataset v1.0，28 可答查询）：**

| 策略 | R@5 | MRR@5 | NDCG@5 | P95 ms | RPS |
|---|---:|---:|---:|---:|---:|
| A Dense | 1.000 | 0.982 | 0.963 | 56.9 | 20.38 |
| B BM25 | 0.964 | 0.946 | 0.940 | 0.3 | 7553.9 |
| C Hybrid(加权) | 1.000 | 0.976 | 0.973 | 53.5 | 20.74 |
| D Hybrid+RRF | 1.000 | 0.973 | 0.963 | 55.7 | 20.41 |
| E Hybrid+Reranker | 1.000 | 0.964 | 0.943 | 1230.8 | 1.09 |
| **F Rewrite+Hybrid-RRF** | **1.000** | **1.000** | **0.989** | 83.9 | 18.61 |
| G 完整链路 | 1.000 | 1.000 | 0.977 | 906.6 | 1.13 |

- 生成质量：context_evidence_recall 0.7765；mean_faithfulness 0.6897；abstain_accuracy 1.0（阈值 0.05；no_answer 最高 0.0028 vs 可答最低 0.0537）。

**结论：** 推荐 F（Query Rewrite+Hybrid-RRF）；Reranker 当前小语料上质量无增益且延迟约 15×，需候选裁剪 + 更大数据集复评。

**遗留事项：**
- Golden Dataset 规模小（15 Chunk），需扩到 v2 以提高区分度。
- Task 8.7 为离线确定性评估；真实 LLM 生成（Exact Match/人工忠实度）待开启 LLM 后补充。

**下一阶段：** Task 8.8 前后端验收。

---

## 阶段五：Task 8.8 / 8.9 / 9.0 / 9.1

**时间：** 2026-12-21

**已完成工作：**
- Task 8.8：核对后端 API 全量路由；全量测试 223 passed；前端 `vue-tsc -b && vite build` 通过（1675 模块，bundle 1.19MB/gzip 389KB）；记录前端缺口（注册/设置/状态页、HelloWorld 残留、无 lint/test 脚本）。
- Task 8.9：完成密钥扫描、依赖审计、许可证审计、安全测试四份报告；确认 `.env` 未入库、无硬编码密钥、上传与鉴权实现良好；识别 PyMuPDF AGPL-3.0、requirements 版本不一致、DEV_AUTH_BYPASS 生产禁用、限流缺失等风险。
- Task 9.0：基于 8.3/8.4/8.6 真实数据形成性能优化报告（瓶颈定量、已落地项、待测杠杆）。
- Task 9.1：新增 `requirements.lock.txt`（由验证环境生成）、`Dockerfile`、`frontend/Dockerfile`、`frontend/nginx.conf`、`docker-compose.yml`、`.dockerignore`、部署指南、README_CN。

**新增文件：**
- `docs/evaluation/task8_8_acceptance_report.md`
- `docs/security/{secret_scan_report,dependency_audit,license_audit,security_test_report}.md`
- `docs/evaluation/task9_performance_optimization.md`
- `docs/deployment/deployment_guide.md`
- `docs/tutorials/quickstart.md`、`docs/project_audit/{takeover_audit,final_delivery_report}.md`
- `requirements.lock.txt`、`Dockerfile`、`frontend/Dockerfile`、`frontend/nginx.conf`、`docker-compose.yml`、`.dockerignore`、`README_CN.md`
- `LICENSE`（MIT）、`backend/app/core/http_security.py`、`backend/app/core/rate_limit.py`、`tests/test_http_security.py`、`tests/test_security_hardening.py`

**安全与合规加固（已落地）：**
- `backend/app/services/document_parser.py`：PDF 解析从 PyMuPDF（AGPL-3.0）改为 **pypdf（BSD-3-Clause）**，并处理加密 PDF；移除 `pymupdf`/`pymupdf4llm`/`pymupdf_layout` 依赖；顶层新增 **MIT LICENSE**。
- `backend/app/core/http_security.py`（新增）：运行时安全启动校验（生产开启 `DEV_AUTH_BYPASS` 即拒绝启动；`JWT_SECRET_KEY` 强制且生产要求 ≥32 位）、CORS 白名单（拒绝 `*`）、安全响应头（CSP / nosniff / DENY / no-store 等）、生产关闭 `/docs`。
- `backend/app/core/rate_limit.py`（新增）：按客户端 IP + 路由分组滑动窗口限流（默认 120/分钟；登录注册 10/分钟；Chat 30/分钟；429 附带 `Retry-After`）。
- `backend/app/schemas/user.py`：注册密码最小长度 12 位且必须含字母与数字。
- `backend/app/main.py`：生命周期安全校验，生产环境禁用文档端点。
- `frontend/nginx.conf`：`client_max_body_size 20m`、静态资源长缓存、安全响应头。
- `docker-compose.yml`：`APP_ENV=production`、`DEV_AUTH_BYPASS=false`、`RATE_LIMIT_ENABLED=true`（`environment` 优先于 `.env`，避免本地开发键泄露到生产）。
- `.gitignore`：去重并扩展（`frontend/dist/`、`*.ps1`、历史任务笔记等）。

**测试结果：** `pytest -q` → **238 passed**（含新增限流/安全头/密码策略/PDF 解析用例）；前端 `npm run build` → 成功。

**遗留事项（发布前必做）：**
- 生产关闭 `DEV_AUTH_BYPASS`（启动时已强制；且 `.env` 不得提交）。
- 前端补注册/设置/系统状态页、移动端适配、移除 HelloWorld.vue、增加 lint/test 脚本。
- 模型权重不入 Git，通过下载脚本/发布页分发。
- Task 8.7 真实 LLM 生成评估（需密钥）为后续增强项。
- 根目录一次性产物（`*.zip`、`*.ps1`、历史任务笔记等）建议人工删除/归档；`.gitignore` 已忽略，不进入仓库。

---

## 阶段六：最终交付

**时间：** 2026-12-21

**已完成工作：**
- 汇总最终交付报告 `docs/project_audit/final_delivery_report.md`（验收标准逐项对照）。
- 完成 `docs/` 目录结构：`PROJECT_PROGRESS.md`、`project_audit/`、`architecture/`、`deployment/`、`evaluation/`、`security/`、`tutorials/`。
- 保留全部原始实验数据（Task 8.3 结果目录、Task 8.4 JSON、8.6/8.7 结果 JSON）。
- 提供演示流程（`docs/tutorials/quickstart.md`）与架构/部署/API 文档。

**遗留事项（需人工决策/操作，超出代码自动化范围）：**
- 选择项目顶层 `LICENSE`（取决于 PyMuPDF 决策）。
- 实际执行 `git add/commit/push` 到 GitHub（按用户要求仅在明确指令时提交）。
- 录制演示视频/截图。

**下一阶段：** 交付评审与按需补强（Task 9.0 候选裁剪/并发扫描实验、Golden Dataset v2 扩样）。

---
