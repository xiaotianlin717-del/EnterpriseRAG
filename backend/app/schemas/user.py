import re
from datetime import datetime

from pydantic import (
    BaseModel,
    ConfigDict,
    EmailStr,
    Field,
    field_validator,
)


class UserCreate(BaseModel):
    """用户注册请求"""

    username: str = Field(min_length=3, max_length=50)
    email: EmailStr
    password: str = Field(min_length=12, max_length=128)

    @field_validator("password")
    @classmethod
    def validate_password_strength(cls, value: str) -> str:
        """密码至少 12 位，且同时包含字母与数字。"""

        if not re.search(r"[A-Za-z]", value):
            raise ValueError("密码必须包含字母")

        if not re.search(r"\d", value):
            raise ValueError("密码必须包含数字")

        return value


class UserLogin(BaseModel):
    """用户登录请求"""

    username: str
    password: str


class UserResponse(BaseModel):
    """用户信息响应"""

    model_config = ConfigDict(from_attributes=True)

    id: int
    username: str
    email: EmailStr
    is_active: bool
    created_at: datetime
    updated_at: datetime


class TokenResponse(BaseModel):
    """JWT Token 响应"""

    access_token: str
    token_type: str = "bearer"
