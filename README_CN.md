# EnterpriseRAG

> 基于真实检索增强生成（RAG）的企业知识库问答系统：FastAPI 后端 + Vue 3 前端 + OpenVINO 本地推理（Intel Iris Xe / CPU）。

## 特性

- **检索**：BGE-M3 向量检索（Dense）+ BM25（jieba）+ RRF 融合（k=60）
- **重排**：BGE-Reranker-v2-m3（OpenVINO，GPU/CPU，fp32）
- **查询优化**：Query Rewrite
- **生成与引用**：RAG 链路输出 `[来源N]` 引用，可追溯到具体文档块；无依据时明确弃答
- **多轮对话**：会话与消息历史持久化
- **文档处理**：PDF / DOCX / TXT / MD 上传、解析、切分、向量入库
- **本地推理**：OpenVINO（BGE-M3 dense 1024 维 + BGE-Reranker），支持 Intel iGPU
- **可观测**：GPU Engine / GPU Memory / CPU / 进程树 RSS 监控（LUID + PID 过滤）
- **可量化评估**：Golden Dataset + 检索质量（Recall/MRR/NDCG）+ 生成质量（上下文/引用/弃答）

## 运行截图

| 登录 | 注册 |
|---|---|
| ![登录](docs/screenshots/01-login.png) | ![注册](docs/screenshots/02-register.png) |

**工作台**

![工作台](docs/screenshots/03-dashboard.png)

**文档管理**

![文档管理](docs/screenshots/04-documents.png)

**智能问答（含引用来源）**

| 多轮对话 | 引用来源展开 |
|---|---|
| ![智能问答](docs/screenshots/05-chat.png) | ![引用来源](docs/screenshots/06-chat-sources.png) |

**API 文档（Swagger UI）**

![API 文档](docs/screenshots/07-api-docs.png)

> 截图为本地实际运行系统（FastAPI 后端 + Vite/Vue 3 前端）生成，演示账号 `demo`，对话内容为示例数据。

## 技术栈

| 层 | 技术 |
|---|---|
| 后端 | Python 3.12, FastAPI, SQLAlchemy, SQLite, JWT(HS256), Argon2 |
| 前端 | Vue 3, TypeScript, Vite, Element Plus, Pinia, Vue Router, DOMPurify |
| 检索 | OpenVINO BGE-M3, ChromaDB, BM25 (rank_bm25 + jieba), RRF |
| 重排 | OpenVINO BGE-Reranker-v2-m3 (fp32) |
| 生成 | DeepSeek / OpenAI 兼容 LLM API |
| 测试 | pytest（223 项通过） |

## 快速开始

```powershell
# 1. 依赖（以验证过的锁文件为准）
.\.venv-openvino\Scripts\python.exe -m pip install -r requirements.lock.txt

# 2. 环境变量
copy .env.example .env    # 填写 LLM_API_KEY、JWT_SECRET_KEY 等

# 3. 启动后端
$env:HF_HUB_OFFLINE="1"
.\.venv-openvino\Scripts\python.exe -m uvicorn backend.app.main:app --port 8000

# 4. 启动前端
cd frontend; npm ci; npm run dev
```

模型权重位于 `models/openvino/`（不随代码分发）。Docker 部署见 `docs/deployment/deployment_guide.md`。

## 目录结构

```text
EnterpriseRAG/
├── backend/
│   ├── app/            # FastAPI 应用（api / services / embedding / reranker / vectorstore / db / core）
│   └── evaluation/     # 基准、Golden Dataset、检索/生成评估脚本
├── frontend/           # Vue 3 + TS 前端
├── models/             # 本地 OpenVINO 权重（.gitignore，不入库）
├── data/               # SQLite 数据库与上传文件（.gitignore）
├── docs/               # 架构 / 评估 / 安全 / 部署 / 进度
├── tests/              # pytest 测试
├── scripts/            # 辅助脚本
├── requirements.lock.txt
├── docker-compose.yml
└── README.md / README_CN.md / CHANGELOG.md
```

## 主要 API（前缀 `/api/v1`）

- `POST /users/register`、`POST /users/login`、`GET /users/me`
- `POST /documents/upload`、`GET /documents`、`GET /documents/{id}`、`DELETE /documents/{id}`、`POST /documents/{id}/process`
- `POST /conversations`、`GET /conversations`、`GET /conversations/{id}`、`GET /conversations/{id}/messages`、`PATCH /conversations/{id}`、`DELETE /conversations/{id}`
- `POST /chat/completions`、`POST /chat/retrieve`、`POST /chat/ask`
- `GET /health`

## 质量与性能（实测）

**稳定性（Task 8.3，5 轮 × 2 Batch × 4 并发，Hybrid+Reranker）：**
- 360 个请求 0 失败；吞吐饱和 ≈0.79 RPS；Batch 16 优于 Batch 8。
- 瓶颈：Reranker 串行 GPU 推理（延迟 ≈ 并发 × 1.25s）；iGPU 引擎 ~102%。

**检索质量（Task 8.6，Golden Dataset v1.0）：**
- 最优：Query Rewrite + Hybrid-RRF（MRR@5 1.000，NDCG@5 0.989，P95 ~84ms）。
- Reranker 在当前小语料上未提升质量且延迟 ~15×（需候选裁剪后再评估）。

**生成质量（Task 8.7）：**
- 上下文证据召回 0.7765；主引用忠实度 0.6897；弃答准确率 1.0（阈值 0.05）。

## 文档索引

- 进度：`docs/PROJECT_PROGRESS.md`
- 评估：`docs/evaluation/task8_3_final_report.md`、`task8_4_model_tokenizer_audit.md`、`task8_5_golden_dataset_report.md`、`task8_6_retrieval_optimization.md`、`task8_7_generation_quality.md`、`task8_8_acceptance_report.md`、`task9_performance_optimization.md`
- 安全：`docs/security/*`
- 部署：`docs/deployment/deployment_guide.md`
- 架构：`docs/architecture/system-overview.md`
- 实战文章（CSDN 版，含运行截图）：`docs/article/csdn_enterprise_rag.md`

## 许可证说明

- 关键依赖多数为 MIT/Apache-2.0/BSD；PDF 解析使用 **pypdf（BSD-3-Clause）**，项目顶层采用 **MIT** 许可证（见 `LICENSE` 与 `docs/security/license_audit.md`）。
- 模型权重的许可为 MIT（BAAI），不入 Git
- 发布前请完成 `docs/security/` 与 `docs/PROJECT_PROGRESS.md` 中的发布检查清单。
