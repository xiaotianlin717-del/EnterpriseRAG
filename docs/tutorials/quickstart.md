# EnterpriseRAG 快速上手与演示流程（Tutorial）

本教程演示从启动到完成一次可追溯的 RAG 问答的完整流程。

## 1. 启动系统

```powershell
# 后端
$env:HF_HUB_OFFLINE="1"
.\.venv-openvino\Scripts\python.exe -m uvicorn backend.app.main:app --port 8000

# 前端（新终端）
cd frontend; npm run dev    # http://localhost:5173
```

确认健康检查：访问 `http://localhost:8000/health` 返回 200。

## 2. 用户注册 / 登录

- 前端：登录页登录；或直接调用 API：
  ```http
  POST /api/v1/users/register  {"username": "...", "password": "..."}
  POST /api/v1/users/login     {"username": "...", "password": "..."}   -> access_token
  ```
- 后续请求携带 `Authorization: Bearer <token>`。

## 3. 上传并处理文档

```powershell
curl -X POST http://localhost:8000/api/v1/documents/upload -H "Authorization: Bearer <token>" -F "file=@公司制度.pdf"
curl -X POST http://localhost:8000/api/v1/documents/{id}/process -H "Authorization: Bearer <token>"
```

上传后系统自动完成：解析 → 切分 → BGE-M3 向量化 → ChromaDB 入库 → 同时建立 BM25 索引。

## 4. 检索与问答

```powershell
# 仅检索（观察 Dense+BM25+RRF+Rerank）
curl -X POST http://localhost:8000/api/v1/chat/retrieve -H "Authorization: Bearer <token>" -H "Content-Type: application/json" -d "{\"query\":\"报销需要多少天内提交？\"}"

# 完整 RAG 问答（含 Query Rewrite、来源引用、多轮、弃答）
curl -X POST http://localhost:8000/api/v1/chat/ask -H "Authorization: Bearer <token>" -H "Content-Type: application/json" -d "{\"question\":\"报销需要多少天内提交？\"}"
```

返回中：
- `answer` 含 `[来源N]` 引用；
- `sources` 列出每个来源的文档名与文本块；
- 无依据时返回“未在知识库中找到依据”。

## 5. 多轮对话

- 新建会话 `POST /api/v1/conversations`，随后在 `/chat/ask` 传入 `conversation_id`；
- 历史通过 `GET /api/v1/conversations/{id}/messages` 读取；
- 追问（如“那超过 5000 元需要谁审批？”）会结合历史消解指代。

## 6. 运行评估（可选）

```powershell
# 构建 Golden Dataset 并评测检索策略 A–G
.\.venv-openvino\Scripts\python.exe -m backend.evaluation.golden_dataset.build_dataset
.\.venv-openvino\Scripts\python.exe -m backend.evaluation.golden_dataset.run_retrieval_experiment
.\.venv-openvino\Scripts\python.exe -m backend.evaluation.golden_dataset.run_generation_quality
```

## 7. 性能与 GPU 监控

- GPU Counter 采样由 `backend/evaluation/task8_3_stability_benchmark_v3.py` 提供（OpenVINO LUID + 进程树 PID 过滤）；
- 正式报告见 `docs/evaluation/task8_3_final_report.md`。

## 8. 演示脚本（16 步对应任务书）

1) 启动系统 → 2) 登录 → 3) 创建知识库/会话 → 4) 上传文档 → 5) 解析 → 6) 向量入库 → 7) 输入问题 → 8) Dense 检索 → 9) BM25 检索 → 10) RRF 融合 → 11) Reranker 重排 → 12) LLM 生成 → 13) 显示引用来源 → 14) 多轮对话 → 15) 性能监控 → 16) GPU 资源展示。
