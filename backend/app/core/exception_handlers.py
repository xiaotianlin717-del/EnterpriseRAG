
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from backend.app.core.logger import get_logger
from backend.app.llm.client import LLMClientError


logger = get_logger("exception")


async def llm_exception_handler(
    request: Request,
    exc: LLMClientError,
):
    """处理大模型调用异常"""

    logger.error(
        "LLM request failed: %s %s | %s",
        request.method,
        request.url.path,
        exc,
        exc_info=(type(exc), exc, exc.__traceback__),
    )

    return JSONResponse(
        status_code=502,
        content={
            "error": {
                "code": "LLM_SERVICE_ERROR",
                "message": "大模型服务暂时不可用，请稍后重试。",
            }
        },
    )


async def global_exception_handler(
    request: Request,
    exc: Exception,
):
    """处理未预期的系统异常"""

    logger.error(
        "Unexpected error: %s %s",
        request.method,
        request.url.path,
        exc_info=(type(exc), exc, exc.__traceback__),
    )

    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "code": "INTERNAL_SERVER_ERROR",
                "message": "服务器内部错误，请稍后重试。",
            }
        },
    )


def register_exception_handlers(app: FastAPI):
    """注册全局异常处理器"""

    app.add_exception_handler(
        LLMClientError,
        llm_exception_handler,
    )

    app.add_exception_handler(
        Exception,
        global_exception_handler,
    )
