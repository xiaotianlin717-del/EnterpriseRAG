
from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend.app.api.v1.chat import router as chat_router
from backend.app.core.logger import setup_logging
from backend.app.core.exception_handlers import (
    register_exception_handlers,
)
from backend.app.llm.client import LLMClient


# 初始化日志
setup_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """管理应用生命周期"""

    app.state.llm_client = LLMClient.from_env()

    try:
        yield
    finally:
        await app.state.llm_client.close()


app = FastAPI(
    title="EnterpriseRAG",
    description="企业级智能知识库问答系统",
    version="0.1.0",
    lifespan=lifespan,
)


# 注册异常处理器
register_exception_handlers(app)


# 注册业务路由
app.include_router(
    chat_router,
    prefix="/api/v1",
)


@app.get("/health", tags=["Health"])
async def health():
    return {
        "status": "ok",
        "service": "EnterpriseRAG",
        "version": "0.1.0",
    }
