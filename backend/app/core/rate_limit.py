"""轻量级应用内限流。

- 基于客户端 IP + 路由分组的滑动窗口计数
- 无第三方依赖，适用于单进程部署
- 多进程/多实例部署时，应同时启用网关（Nginx）限流
"""

import math
import os
import threading
import time
from collections import deque

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from backend.app.core.logger import get_logger

logger = get_logger("security.rate_limit")

TRUE_VALUES = {"1", "true", "yes", "on"}

AUTH_PATHS = {
    "/api/v1/users/login",
    "/api/v1/users/register",
}

CHAT_PATH_PREFIX = "/api/v1/chat/"

# (bucket, client_key) -> 最近请求时间戳（单调时钟）
_buckets: dict[tuple[str, str], deque[float]] = {}
_lock = threading.Lock()

_MAX_TRACKED_KEYS = 50_000


def reset_rate_limit_state() -> None:
    """清空限流状态（测试与运维重置使用）。"""

    with _lock:
        _buckets.clear()


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name)

    if raw is None or not raw.strip():
        return default

    try:
        value = int(raw)
    except ValueError:
        logger.warning(
            "[RateLimit] 无效配置 %s=%r，使用默认值 %s",
            name,
            raw,
            default,
        )
        return default

    return max(minimum, value)


def _prune_locked(now: float, window_seconds: int) -> None:
    cutoff = now - window_seconds

    for key in list(_buckets):
        bucket = _buckets[key]

        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

        if not bucket:
            del _buckets[key]


def check_rate_limit(
    bucket: str,
    client_key: str,
    limit: int,
    window_seconds: int,
    now: float | None = None,
) -> tuple[bool, int]:
    """滑动窗口限流，返回 (是否允许, Retry-After 秒数)。"""

    current = time.monotonic() if now is None else now
    cutoff = current - window_seconds
    key = (bucket, client_key)

    with _lock:
        timestamps = _buckets.get(key)

        if timestamps is None:
            timestamps = deque()
            _buckets[key] = timestamps

        while timestamps and timestamps[0] <= cutoff:
            timestamps.popleft()

        if len(timestamps) >= limit:
            retry_after = max(
                1,
                int(math.ceil(timestamps[0] + window_seconds - current)),
            )
            return False, retry_after

        timestamps.append(current)

        if len(_buckets) > _MAX_TRACKED_KEYS:
            _prune_locked(current, window_seconds)

        return True, 0


class RateLimitMiddleware:
    """对 /api/ 请求按 IP 与路由分组限流。"""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self.enabled = (
            os.getenv("RATE_LIMIT_ENABLED", "true").strip().lower()
            in TRUE_VALUES
        )
        self.window_seconds = _env_int("RATE_LIMIT_WINDOW_SECONDS", 60)
        self.default_limit = _env_int("RATE_LIMIT_REQUESTS", 120)
        self.auth_limit = _env_int("RATE_LIMIT_AUTH_REQUESTS", 10)
        self.chat_limit = _env_int("RATE_LIMIT_CHAT_REQUESTS", 30)
        self.trust_proxy_headers = (
            os.getenv("TRUST_PROXY_HEADERS", "false").strip().lower()
            in TRUE_VALUES
        )

    def _classify(self, path: str, method: str) -> tuple[str, int]:
        if method == "POST" and path in AUTH_PATHS:
            return "auth", self.auth_limit

        if method == "POST" and path.startswith(CHAT_PATH_PREFIX):
            return "chat", self.chat_limit

        return "default", self.default_limit

    def _client_key(self, scope: Scope) -> str:
        if self.trust_proxy_headers:
            for name, value in scope.get("headers") or []:
                if name.lower() == b"x-forwarded-for":
                    forwarded = value.decode("latin-1")
                    first = forwarded.split(",")[0].strip()
                    if first:
                        return first
                    break

        client = scope.get("client")
        return client[0] if client else "unknown"

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        if scope["type"] != "http" or not self.enabled:
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        method = scope.get("method", "GET").upper()

        if not path.startswith("/api/") or method == "OPTIONS":
            await self.app(scope, receive, send)
            return

        bucket, limit = self._classify(path, method)
        client_key = self._client_key(scope)

        allowed, retry_after = check_rate_limit(
            bucket=bucket,
            client_key=client_key,
            limit=limit,
            window_seconds=self.window_seconds,
        )

        if not allowed:
            logger.warning(
                "[RateLimit] 请求被限流 | bucket=%s | client=%s | path=%s",
                bucket,
                client_key,
                path,
            )
            response = JSONResponse(
                status_code=429,
                content={
                    "error": {
                        "code": "RATE_LIMITED",
                        "message": "请求过于频繁，请稍后重试",
                    }
                },
                headers={"Retry-After": str(retry_after)},
            )
            await response(scope, receive, send)
            return

        await self.app(scope, receive, send)
