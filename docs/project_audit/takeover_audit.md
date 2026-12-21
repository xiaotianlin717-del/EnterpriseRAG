# EnterpriseRAG 项目接管审计（Phase 1）

**接管时间（UTC）：** 2026-12-21
**分支：** `main`（此前提交：`f24e3a7` 初始化、`5825550` 后端基础架构）
**基线测试：** `209 passed, 1 warning`（PEFT FutureWarning）

---

## 1. Git 与工作区现状

- 分支 `main`，工作区含**大量未跟踪模块**（后端 app 的 api/services/embedding/reranker/vectorstore/db、frontend/、tests/、backend/evaluation/ 等），说明此前迭代成果尚未提交。
- 根目录存在较多一次性产物：补丁 `*.zip`、`*_source.txt`、`*_audit*.txt`、`*.ps1`、`README_TASK*.md`、备份文件等（详见 `docs/security/secret_scan_report.md` §6）。
- `.gitignore` 已排除 `.env`、`models/`、`data/`、`*.db`、`backend/evaluation/performance_results/`、`.venv*/`、`*.zip`、`*.patch` 等；但存在重复的 "Safety Rules" 块（待清理）。

## 2. 技术架构（以代码为准）

| 模块 | 实现 |
|---|---|
| Web 后端 | FastAPI（users / documents / conversations / chat 路由），JWT(HS256)，Argon2 密码哈希 |
| 文档 | 上传（扩展名白名单 + 20MB + uuid 存储）→ 解析（pymupdf/python-docx）→ `RecursiveCharacterTextSplitter` 切分 → 向量入库 |
| 向量库 | ChromaDB（持久化），user_id 隔离 |
| Embedding | BGE-M3（OpenVINO，1024 维，GPU/CPU） |
| 关键词检索 | BM25（`rank_bm25` + jieba，k1=1.5，b=0.75） |
| 融合 | RRF（k=60） |
| 重排 | BGE-Reranker-v2-m3（OpenVINO，fp32） |
| 查询优化 | Query Rewrite |
| 生成 | DeepSeek / OpenAI 兼容 LLM，`[来源N]` 引用校验 + 弃答 |
| 前端 | Vue 3 + TS + Element Plus + Pinia + Vue Router + DOMPurify |
| 评测 | 自建 benchmark、指标模块（Recall/MRR/NDCG）、稳定性基准 v3 |
| 测试 | pytest（接管基线 209 项） |

## 3. 已有实验资产

- `backend/evaluation/performance_results/task8_3_stability_v3_20261221_173725`：Task 8.3 正式五轮结果（本次重点验收）。
- 历史结果目录：`task8_2_*`、`task8_3_stability_*`、`task8_3_stability_calibrated_*`、`task8_3_stability_v3_20261221_165717` 等。
- 模型：`models/openvino/bge-m3-dense-fp32`、`bge-reranker-v2-m3-fp32`、`bge-reranker-v2-m3-int8`。
- HF 原始权重缓存于 `~/.cache/huggingface/hub`（`BAAI/bge-m3`、`BAAI/bge-reranker-v2-m3`）。

## 4. 接管后识别出的关键问题（均已在后续阶段处理）

1. `gpu_counter_snapshot` 传单 PID 会抛 `TypeError: 'int' object is not iterable`（缺参数校验）→ Task 8.3 修复。
2. 4/171 GPU 采样失败 → 根因为**进程退出竞态**（`Get-Counter -ErrorAction Stop`）→ Task 8.3 容错修复。
3. `requirements.txt` 与实际环境版本不一致（transformers 5.27.1 vs 4.57.6）→ Task 9.1 生成 `requirements.lock.txt`。
4. `incorrect regex pattern` 为 XLM-R 误报，`fix_mistral_regex=True` 会崩溃 → Task 8.4 安全抑制。
5. INT8 重排模型输出塌缩、排序错乱 → Task 8.4 标记禁用。
6. 现有 `golden_dataset.jsonl` 仅 6 条草稿且语料薄（仅 requirements.txt）→ Task 8.5 重建。
7. 根目录一次生产物与 `.gitignore` 重复块 → 发布前清理（见最终交付报告）。
8. 前端缺注册/设置/系统状态页、`HelloWorld.vue` 残留 → Task 8.8 记录。

## 5. 接管结论

项目具备较完整的后端 RAG 实现与评测基础设施，核心链路（检索/重排/生成/多轮）均已落地；主要缺口在**数据/模型审计、可量化质量评估、安全合规与工程化发布**。后续按 Task 8.3 → 9.1 顺序推进并逐项落文档。
