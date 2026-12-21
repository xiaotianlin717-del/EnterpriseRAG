# EnterpriseRAG 部署与工程化指南（Task 9.1）

## 1. 环境准备

| 项 | 要求 |
|---|---|
| Python | 3.12（推荐），使用 `.venv-openvino` 虚拟环境 |
| Node.js | 24.x / npm 11.x（前端） |
| 推理设备 | OpenVINO 支持设备（本机：Intel Iris Xe iGPU；容器默认 CPU） |
| 磁盘 | 模型权重约 5GB（`models/openvino/`） |
| 系统 | 开发机 Windows；容器/Linux 亦支持（GPU 需 OpenCL 运行时） |

## 2. Python 依赖

验证过的精确版本见 **`requirements.lock.txt`**（由 `.venv-openvino` `pip freeze` 生成）：
- `transformers==4.57.6`、`tokenizers==0.22.2`、`openvino==2026.5.1`、`optimum==2.3.1`、`optimum-intel==2.2.0`、`nncf==3.5.0`、`peft==0.22.0`、`torch==2.15.0`、`huggingface_hub==0.36.2`。

> ⚠️ 现有 `requirements.txt` 中存在与实测不一致的版本（transformers 5.27.1 / tokenizers 0.23.3 与 0.36.4 hub）；**部署请以 `requirements.lock.txt` 为准**，或按它同步 `requirements.txt`。

```powershell
python -m venv .venv-openvino
.\.venv-openvino\Scripts\python.exe -m pip install -r requirements.lock.txt
```

## 3. Node.js 依赖（前端）

```powershell
cd frontend
npm ci   # 或 npm install
```

## 4. 模型配置

- Embedding：`models/openvino/bge-m3-dense-fp32/openvino_model.xml`
- Reranker：`models/openvino/bge-reranker-v2-m3-fp32/openvino_model.xml`
- 权重**不进入 Git**（`.gitignore` 已排除 `models/`），需单独下载/解压到 `models/openvino/`。
- 模型 tokenizer 解析依赖本地 HuggingFace 缓存（`BAAI/bge-m3`），离线运行设置 `HF_HUB_OFFLINE=1`。

## 5. 环境变量（`.env`）

从 `.env.example` 复制并填写：

| 变量 | 说明 | 生产建议 |
|---|---|---|
| `LLM_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL` | LLM 配置（DeepSeek/OpenAI 兼容） | 使用密钥管理，勿入库 |
| `JWT_SECRET_KEY` | JWT 签名密钥（缺失启动失败） | 用强随机值，定期轮换 |
| `JWT_ALGORITHM` / `ACCESS_TOKEN_EXPIRE_MINUTES` | 令牌算法与过期 | HS256 / 按需 |
| `DEV_AUTH_BYPASS` | 开发鉴权旁路 | **生产必须 `false`** |
| `BGE_M3_BACKEND` / `BGE_M3_OV_DEVICE` / `BGE_M3_OV_MODEL_PATH` | 向量模型 | `openvino` / `GPU` 或 `CPU` |
| `BGE_RERANKER_*`（BACKEND/OV_DEVICE/OV_PRECISION/BATCH_SIZE/MAX_LENGTH/OV_MAX_CONCURRENT_REQUESTS） | 重排模型 | `openvino`/`GPU`/`f32`/`16`/`128`/`1` |

## 6. 数据库配置

- 默认 SQLite：`data/enterprise_rag.db`（已在 `.gitignore`）。
- 生产可切换 MySQL（通过配置）。

## 7. 启动与停止

**后端（开发/直连）：**
```powershell
$env:HF_HUB_OFFLINE="1"
.\.venv-openvino\Scripts\python.exe -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```

**前端（开发）：**
```powershell
cd frontend
npm run dev      # 默认 5173
npm run build    # 生产构建 -> dist/
```

**停止：** 终端 `Ctrl+C`；后台进程按 PID 结束（Windows `taskkill /PID <pid> /F`）。

## 8. 数据导入与知识库使用

1. 注册/登录获取 JWT。
2. `POST /api/v1/documents/upload` 上传（PDF/DOCX/TXT/MD，≤20MB）。
3. `POST /api/v1/documents/{id}/process` 触发解析、切分、向量入库。
4. `POST /api/v1/chat/ask` 提问（或 `/chat/retrieve` 仅检索）。

## 9. 健康检查与日志

- 健康检查：应用提供 `/health`（其实现位于 `backend/app/main.py`；容器/反代用于存活探测）。
- 日志：默认输出 stdout；日志规范文件为 `/var/log/enterprise_rag`（Linux 生产约定）。
- GPU 监控：见 `backend/evaluation/task8_3_stability_benchmark_v3.py`（LUID + 进程树 PID 过滤）。

## 10. Docker 部署

```powershell
$env:BGE_RERANKER_OV_DEVICE="CPU"   # 或 GPU（需宿主 OpenVINO GPU 运行时）
docker compose up -d --build
# 前端 http://localhost:5173  后端 http://localhost:8000
docker compose logs -f backend
docker compose down
```

- `models/` 以只读卷挂载（`./models:/app/models:ro`），`data/` 挂载持久化数据库。
- 容器默认使用 CPU 推理（跨平台可移植）；GPU 加速需宿主提供 OpenVINO GPU 运行时与设备映射。

## 11. 服务端到端验证（Task 8.3/8.6 复现）

```powershell
$env:HF_HUB_OFFLINE="1"; $env:PYTHONIOENCODING="utf-8"
.\.venv-openvino\Scripts\python.exe -m pytest -q
.\.venv-openvino\Scripts\python.exe -m backend.evaluation.task8_3_audit backend/evaluation/performance_results/task8_3_stability_v3_20261221_173725
.\.venv-openvino\Scripts\python.exe -m backend.evaluation.golden_dataset.build_dataset
.\.venv-openvino\Scripts\python.exe -m backend.evaluation.golden_dataset.run_retrieval_experiment
```

## 12. 部署核对清单

- [ ] `.env` 已配置，`DEV_AUTH_BYPASS=false`
- [ ] `models/openvino/` 权重就位
- [ ] 依赖按 `requirements.lock.txt` 安装
- [ ] 前端 `npm run build` 成功
- [ ] `/health` 返回 200
- [ ] `pytest -q` 全绿
