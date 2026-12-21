from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend.app.api.v1.users import router as users_router
from backend.app.api.v1.documents import router as documents_router
from backend.app.api.v1.chat import router as chat_router
from backend.app.api.v1.conversations import router as conversations_router
from backend.app.core.logger import setup_logging
from backend.app.core.exception_handlers import register_exception_handlers
from backend.app.core.http_security import (
    is_production_env,
    register_http_security,
    validate_runtime_security,
)
from backend.app.llm.client import LLMClient


setup_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """管理应用生命周期。"""
    validate_runtime_security()

    app.state.llm_client = LLMClient.from_env()

    try:
        yield
    finally:
        await app.state.llm_client.close()


_docs_enabled = not is_production_env()


app = FastAPI(
    title="EnterpriseRAG",
    description="企业级智能知识库问答系统",
    version="0.1.0",
    docs_url="/docs" if _docs_enabled else None,
    redoc_url="/redoc" if _docs_enabled else None,
    openapi_url="/openapi.json" if _docs_enabled else None,
    lifespan=lifespan,
)

app.include_router(
    users_router,
    prefix="/api/v1",
)

app.include_router(
    documents_router,
    prefix="/api/v1",
)

app.include_router(
    chat_router,
    prefix="/api/v1",
)

app.include_router(
    conversations_router,
    prefix="/api/v1",
)

register_exception_handlers(app)
register_http_security(app)


@app.get("/health", tags=["Health"])
async def health():
    return {
        "status": "ok",
        "service": "EnterpriseRAG",
        "version": "0.1.0",
    }
