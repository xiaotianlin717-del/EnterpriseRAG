from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from backend.app.api.dependencies import get_current_active_user
from backend.app.db.session import get_db
from backend.app.db.crud.user import (
    get_user_by_email,
    get_user_by_username,
    create_user,
)
from backend.app.core.security import (
    get_password_hash,
    verify_password,
    create_access_token
)
from backend.app.schemas.user import (
    UserCreate,
    UserResponse,
    UserLogin,
    TokenResponse
)


router = APIRouter(
    prefix="/users",
    tags=["Users"]
)


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED
)
def register_user(
    user_data: UserCreate,
    db: Session = Depends(get_db)
):
    """用户注册接口"""

    # 1. 检查邮箱
    if get_user_by_email(db, user_data.email):
        raise HTTPException(
            status_code=409,
            detail="Email already registered"
        )

    # 2. 检查用户名
    if get_user_by_username(db, user_data.username):
        raise HTTPException(
            status_code=409,
            detail="Username already registered"
        )

    # 3. 密码哈希
    hashed_password = get_password_hash(user_data.password)

    # 4. 创建用户
    user = create_user(
        db=db,
        username=user_data.username,
        email=user_data.email,
        hashed_password=hashed_password
    )


    # 5. 返回用户信息
    return user
@router.post(
    "/login",
    response_model=TokenResponse
)
def login_user(
    login_data: UserLogin,
    db: Session = Depends(get_db)
):
    """用户登录接口"""

    # 1. 查询用户
    user = get_user_by_username(
        db,
        login_data.username
    )

    # 2. 验证账号和密码
    if not user or not verify_password(
        login_data.password,
        user.hashed_password
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"}
        )

    # 3. 检查用户状态
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Inactive user"
        )

    # 4. 生成 JWT
    access_token = create_access_token(
        data={"sub": str(user.id)}
    )

    # 5. 返回 Token
    return {
        "access_token": access_token,
        "token_type": "bearer"
    }
@router.get(
    "/me",
    response_model=UserResponse
)
def get_me(
    current_user = Depends(get_current_active_user)
):
    """获取当前登录用户信息"""

    return current_user
    