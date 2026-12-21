
import os
from pathlib import Path

from dotenv import load_dotenv

from fastapi import (
    Depends,
    HTTPException,
    Request,
    status,
)

from fastapi.security import (
    HTTPBearer,
    HTTPAuthorizationCredentials,
)

from sqlalchemy.orm import Session

from backend.app.db.session import get_db
from backend.app.db.crud.user import get_user_by_id
from backend.app.core.security import decode_access_token


# 加载项目根目录 .env
PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(PROJECT_ROOT / ".env")


# LLM 客户端依赖
def get_llm_client(request: Request):
    return request.app.state.llm_client


# JWT 身份认证
bearer_scheme = HTTPBearer(auto_error=False)


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: Session = Depends(get_db),
):
    """获取当前用户，支持开发模式免 Token"""

    # 开发模式免认证
    app_env = os.getenv("APP_ENV", "production").lower()
    bypass = os.getenv("DEV_AUTH_BYPASS", "false").lower()

    if app_env == "development" and bypass in {"true", "1", "yes", "on"}:

        try:
            user_id = int(os.getenv("DEV_USER_ID", "1"))
        except ValueError:
            raise HTTPException(
                status_code=500,
                detail="DEV_USER_ID 配置错误",
            )

        user = get_user_by_id(db, user_id)

        if user is None:
            raise HTTPException(
                status_code=503,
                detail="开发测试用户不存在，请检查 DEV_USER_ID",
            )

        return user

    # 正常 JWT 认证
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
            headers={"WWW-Authenticate": "Bearer"},
        )

    payload = decode_access_token(credentials.credentials)

    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user_id = payload.get("sub")

    if user_id is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token payload",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        user_id = int(user_id)
    except (ValueError, TypeError):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid user identifier",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user = get_user_by_id(db, user_id)

    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return user


def get_current_active_user(
    current_user=Depends(get_current_user),
):
    """获取当前有效用户"""

    if not current_user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Inactive user",
        )

    return current_user
