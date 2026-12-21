"""应用层安全中间件与运行时安全校验。

包含：
- 安全响应头（含仅作用于 API 的严格 CSP）
- CORS 白名单配置（禁止通配符）
- 生产环境安全启动校验（DEV_AUTH_BYPASS 等）
"""

import os

from fastapi import FastAPI
from starlette.datastructures import MutableHeaders
from starlette.middleware.cors import CORSMiddleware
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from backend.app.core.logger import get_logger
from backend.app.core.rate_limit import RateLimitMiddleware

logger = get_logger("security")

TRUE_VALUES = {"1", "true", "yes", "on"}

# 对所有 HTTP 响应生效的基础安全头
BASE_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Cross-Origin-Opener-Policy": "same-origin",
}

# API 响应专用：禁止任何资源加载与缓存
API_CSP = (
    "default-src 'none'; "
    "frame-ancestors 'none'; "
    "base-uri 'none'; "
    "form-action 'none'"
)
API_SECURITY_HEADERS = {
    **BASE_SECURITY_HEADERS,
    "Content-Security-Policy": API_CSP,
    "Cache-Control": "no-store",
}


def is_production_env() -> bool:
    """未显式声明开发环境时，一律按生产环境处理。"""

    return os.getenv("APP_ENV", "production").strip().lower() == "production"


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in TRUE_VALUES


def validate_runtime_security() -> None:
    """启动时校验安全配置，配置危险时拒绝启动。"""

    app_env = os.getenv("APP_ENV", "production").strip().lower()
    bypass_enabled = _env_bool("DEV_AUTH_BYPASS", False)

    if bypass_enabled and app_env != "development":
        raise RuntimeError(
            "DEV_AUTH_BYPASS 仅允许在 APP_ENV=development 时启用；"
            "生产环境必须禁用该开发后门"
        )

    if bypass_enabled:
        logger.warning(
            "[Security] DEV_AUTH_BYPASS 已启用，仅限本地开发环境使用"
        )

    secret = os.getenv("JWT_SECRET_KEY", "").strip()

    if not secret:
        raise RuntimeError("JWT_SECRET_KEY 未配置")

    if app_env == "production" and len(secret) < 32:
        raise RuntimeError(
            "生产环境 JWT_SECRET_KEY 长度必须不少于 32 个字符"
        )


def parse_cors_origins(raw: str | None) -> list[str]:
    """解析 CORS 白名单，禁止通配符来源。"""

    if not raw:
        return []

    origins: list[str] = []

    for item in raw.split(","):
        origin = item.strip().rstrip("/")

        if not origin:
            continue

        if origin == "*":
            raise ValueError(
                "CORS_ORIGINS 不允许使用通配符 *，请显式配置受信来源"
            )

        if origin not in origins:
            origins.append(origin)

    return origins


def configure_cors(app: FastAPI) -> None:
    """按 CORS_ORIGINS 白名单注册 CORS；未配置时保持同源策略。"""

    origins = parse_cors_origins(os.getenv("CORS_ORIGINS"))

    if not origins:
        return

    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
        max_age=600,
    )


class SecurityHeadersMiddleware:
    """为所有响应补充安全头，API 响应附加严格 CSP 与 no-store。"""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        headers_to_apply = (
            API_SECURITY_HEADERS
            if path.startswith("/api/")
            else BASE_SECURITY_HEADERS
        )

        async def send_with_security_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for name, value in headers_to_apply.items():
                    headers[name] = value

            await send(message)

        await self.app(scope, receive, send_with_security_headers)


def register_http_security(app: FastAPI) -> None:
    """注册限流、CORS 与安全响应头中间件。

    add_middleware 后注册者位于更外层：
    限流（内）→ CORS（中）→ 安全头（外），
    保证 429 / 预检响应同样带有安全头。
    """

    app.add_middleware(RateLimitMiddleware)
    configure_cors(app)
    app.add_middleware(SecurityHeadersMiddleware)
