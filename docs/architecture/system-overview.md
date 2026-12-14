# EnterpriseRAG 系统架构设计文档

**文档版本：** V0.1  
**项目名称：** EnterpriseRAG  
**文档类型：** System Architecture

---

## 1. 系统概述

EnterpriseRAG 是一个基于大语言模型和检索增强生成技术构建的企业级智能知识库问答系统。

系统采用模块化架构，通过 FastAPI 提供后端 API 服务，使用 LLMClient 统一管理大语言模型调用。

当前版本主要完成后端基础架构搭建和 DeepSeek API 接入，为后续文档解析、向量检索、混合检索等功能提供基础。

## 2. 技术架构

| 技术 | 用途 |
|---|---|
| Python 3.12 | 后端开发语言 |
| FastAPI | Web API 框架 |
| Uvicorn | ASGI 服务运行 |
| Pydantic | 数据校验与模型定义 |
| OpenAI SDK | 大模型 API 调用 |
| DeepSeek | 大语言模型服务 |
| Pytest | 自动化测试 |

## 3. 系统整体架构

当前系统采用分层架构设计。

```mermaid
flowchart TB
    A["客户端"] --> B["FastAPI 应用层"]

    subgraph Backend["Backend"]
        B --> C["API Router"]
        C --> D["Schema 数据校验"]
        C --> E["Dependency Injection"]
        E --> F["LLM Client"]

        G["Core 核心模块"]
        G --> H["Logger"]
        G --> I["Exception Handler"]
    end

    F --> J["DeepSeek API"]
    J --> F
    F --> C
    C --> K["JSON Response"]
```

## 4. 后端模块设计

### 4.1 API 模块

目录：`backend/app/api/`

负责接收 HTTP 请求、调用业务模块以及返回响应。

当前实现：

- chat.py：聊天接口。
- dependencies.py：依赖注入。

核心接口：

`POST /api/v1/chat/completions`

### 4.2 LLM 模块

目录：`backend/app/llm/`

核心文件：`client.py`

负责统一管理大语言模型调用。

主要功能：

- API Key 管理。
- Base URL 配置。
- 模型选择。
- 异步请求。
- Token 使用量统计。
- 异常封装。
- HTTP 客户端资源释放。

### 4.3 Core 模块

目录：`backend/app/core/`

负责系统基础设施管理。

当前包含：

**logger.py**

统一管理系统日志。

**exception_handlers.py**

统一处理大模型服务异常和系统内部异常。

### 4.4 Schemas 模块

目录：`backend/app/schemas/`

使用 Pydantic 定义请求和响应的数据结构。

当前包含：

- ChatMessage
- ChatRequest
- ChatResponse
- TokenUsage

主要负责请求参数校验和响应结构规范化。

### 4.5 Main 模块

文件：`backend/app/main.py`

负责：

- 创建 FastAPI 应用。
- 注册 API 路由。
- 注册异常处理器。
- 初始化日志。
- 管理应用生命周期。

通过 FastAPI Lifespan 管理 LLMClient 的创建和关闭。

## 5. 核心业务流程

以用户发送聊天请求为例：

1. 用户向 `/api/v1/chat/completions` 发送 POST 请求。
2. FastAPI 接收请求。
3. Pydantic 对请求参数进行校验。
4. API Router 获取 LLMClient 实例。
5. LLMClient 将请求发送至 DeepSeek API。
6. DeepSeek 返回模型生成结果。
7. LLMClient 提取回答内容和 Token 使用量。
8. API 层构造 ChatResponse。
9. FastAPI 返回 JSON 响应。

## 6. 异常处理设计

系统采用统一异常处理机制。

当前包含：

| 异常类型 | HTTP 状态码 | 处理方式 |
|---|---|---|
| LLM 服务异常 | 502 | 返回 LLM_SERVICE_ERROR |
| 未预期系统异常 | 500 | 返回 INTERNAL_SERVER_ERROR |
| 请求参数校验异常 | 422 | FastAPI 自动处理 |

通过统一异常处理，保证 API 返回结构的一致性。

## 7. 生命周期管理

系统使用 FastAPI Lifespan 管理 LLMClient。

应用启动：

1. 加载 `.env` 配置。
2. 初始化 LLMClient。
3. 将客户端保存到 `app.state`。

应用关闭：

1. 调用 LLMClient.close()。
2. 释放 HTTP 客户端资源。

该设计使多个 API 请求可以共享应用生命周期内的客户端实例。

## 8. 后续架构演进

后续版本计划逐步增加以下模块：

| 版本 | 模块 | 功能 |
|---|---|---|
| V0.2 | Database | MySQL 数据库接入 |
| V0.3 | Document | 文档上传与解析 |
| V0.4 | Embedding | 文本向量化 |
| V0.5 | Retrieval | 向量检索与 BM25 |
| V0.6 | Reranker | 检索结果重排序 |
| V0.7 | RAG Pipeline | 完整 RAG 问答链路 |
| V1.0 | Deployment | Docker 部署与系统集成 |

## 9. 当前开发状态

当前版本：V0.1

已完成：

- FastAPI 基础服务。
- DeepSeek API 接入。
- LLMClient 封装。
- 异步模型调用。
- Token 使用量统计。
- 统一异常处理。
- 日志系统。
- 自动化测试。

后续重点：数据库、文档解析和知识库检索模块。