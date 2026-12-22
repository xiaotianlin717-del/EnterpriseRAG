
# EnterpriseRAG

企业级智能知识库问答系统。

基于 FastAPI 和大语言模型 API 构建的模块化 RAG 应用。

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

## 1. 项目介绍

EnterpriseRAG 是一个面向企业知识管理场景的智能问答系统。

项目通过 Python 后端、大语言模型和检索增强生成技术，实现企业文档的智能检索与问答。

## 2. 技术栈

### 当前已实现

- Python 3.12
- FastAPI
- Pydantic
- Uvicorn
- OpenAI Compatible API
- DeepSeek API
- HTTPX
- Pytest

### 后续规划

- MySQL
- SQLAlchemy
- Redis
- FAISS
- Embedding
- BM25
- Hybrid Search
- Reranker
- LangChain
- Docker

## 3. 当前功能

### V0.1

- [x] Python 虚拟环境
- [x] FastAPI 基础服务
- [x] DeepSeek API 接入
- [x] LLMClient 统一封装
- [x] 异步模型调用
- [x] Token 使用量统计
- [x] 统一日志管理
- [x] 全局异常处理
- [x] API 参数校验
- [x] Pytest 自动化测试

## 4. 项目结构

```text
EnterpriseRAG/
├── backend/
│   └── app/
│       ├── api/
│       ├── core/
│       ├── llm/
│       ├── schemas/
│       └── main.py
├── scripts/
├── tests/
├── docs/
├── requirements.in
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
└── CHANGELOG.md
```

## 5. 环境要求

- Windows 10/11
- Python 3.12
- Git

## 6. 安装与运行

创建虚拟环境：

```powershell
py -3.12 -m venv .venv
```

激活环境：

```powershell
.\.venv\Scripts\Activate.ps1
```

安装依赖：

```powershell
python -m pip install -r requirements.txt
```

配置环境变量：

复制 `.env.example` 为 `.env`，填写：

```env
LLM_API_KEY=你的API_KEY
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-flash
```

启动服务：

```powershell
python -m uvicorn backend.app.main:app --reload
```

访问接口文档：

http://127.0.0.1:8000/docs

## 7. 自动化测试

执行：

```powershell
python -m pytest tests/ -v
```

## 8. 开发路线

- V0.1：FastAPI 与大模型接入
- V0.2：用户系统与数据库
- V0.3：文档解析与文本切片
- V0.4：Embedding 与向量检索
- V0.5：混合检索与重排序
- V0.6：前端与流式输出
- V1.0：完整系统部署

## 9. 开源计划

项目源码、技术文档和开发记录将持续更新。

GitHub：待创建远程仓库

CSDN：持续更新 EnterpriseRAG 技术教程。
