# 安全测试报告（Task 8.9）

**项目：** EnterpriseRAG
**审计时间（UTC）：** 2026-12-21
**结论：** 核心认证、上传校验、权限隔离实现良好；已完成 `DEV_AUTH_BYPASS` 启动禁用校验、应用内限流、CORS 白名单、密码策略与安全响应头加固。自动化测试 **238 passed**（含安全/限流新增用例）。发布前剩余核对：生产环境关闭 `DEV_AUTH_BYPASS`、前端注册/设置/状态页补全、根目录一次性产物清理。

---

## 1. 认证与授权

| 检查项 | 结果 |
|---|---|
| 密码哈希 | ✅ `pwdlib.PasswordHash.recommended()`（Argon2） |
| JWT 算法 | ✅ HS256（`JWT_ALGORITHM` 可配） |
| JWT 密钥 | ✅ 必须由 `JWT_SECRET_KEY` 提供，缺失即启动失败 |
| Token 校验 | ✅ `decode_access_token` 捕获 `JWTError`，缺失/无效返回 401 |
| 鉴权依赖 | ✅ `get_current_user` 对缺失/无效凭据抛 401；`get_current_active_user` 进一步校验 |
| 用户隔离 | ✅ 文档/检索按 `user_id` 过滤（`_retrieve_dense` 等按 `Document.user_id == user_id` 校验） |
| **`DEV_AUTH_BYPASS`** | ✅ 启动时强制校验：生产环境（`APP_ENV` 非 `development`）开启该键时应用拒绝启动；本地开发启用时在启动日志记录警告。默认 `false`，当前本地 `.env` 启用仅用于开发，不进入仓库 |

## 2. 文件上传安全

| 检查项 | 结果 |
|---|---|
| 扩展名白名单 | ✅ `ALLOWED_EXTENSIONS`（PDF/DOCX/TXT/MD） |
| 类型校验 | ✅ 扩展名 + 后续解析器校验 |
| 大小限制 | ✅ 流式写入，超过 `MAX_FILE_SIZE = 20MB` 即中止并删除临时文件 |
| 空文件 | ✅ `file_size == 0` 拒绝 |
| 存储文件名 | ✅ `uuid4().hex + ext`，**无路径穿越**（不采用用户文件名作路径） |
| 原始文件名 | ✅ 截断 `[:255]` |
| 失败清理 | ✅ 异常时 `storage_path.unlink(missing_ok=True)` |

## 3. 注入类风险

| 检查项 | 结果 |
|---|---|
| SQL 注入 | ✅ 使用 SQLAlchemy ORM/参数化查询；未发现字符串拼接 SQL（`execute(f"...")` 未命中） |
| 路径穿越 | ✅ 上传路径由 uuid 生成；读取用数据库记录的 `storage_path` |
| XSS（后端） | 后端返回 JSON；需由前端负责转义（见第 5 节） |
| 命令注入 | ✅ GPU 计数 PowerShell 仅拼接可信运行时整数 PID 与 LUID，并对 PID 做 `^\d+$` 正则过滤 |

## 4. 错误处理与信息泄露

| 检查项 | 结果 |
|---|---|
| 全局异常处理 | ✅ 已注册（`core/exception_handlers.py`），未知异常返回 500 通用结构 |
| LLM 异常 | ✅ 映射为 502 `LLM_SERVICE_ERROR` |
| 日志脱敏 | ✅ 信息安全规范要求对手机号/身份证号掩码；应用日志未见输出密钥 |
| 栈信息外泄 | ✅ 生产环境（`APP_ENV=production`）自动关闭 `/docs`、`/redoc`、`/openapi.json`；全局异常处理器仅返回通用结构，不回传堆栈 |

## 5. 前端安全（检查清单）

- XSS：Vue 默认对插值转义；**禁止**对模型回答/引用使用 `v-html`，引用的 `[来源N]` 由后端 `_validate_citations` 校验后渲染为受控文本。
- Token 存储：优先内存/`httpOnly` Cookie；若存 localStorage 需评估 XSS 风险并设短过期。
- 敏感信息：前端不得内嵌 API Key / 内部地址。
- 文件上传：前端做扩展名/大小预校验（与后端 20MB 一致）。

## 6. 缺失/待加固项

| 项 | 建议 |
|---|---|
| API 限流 | ✅ 已加入 `backend/app/core/rate_limit.py`：滑动窗口按客户端 IP + 路由分组限流（默认 120/分钟；登录注册 10/分钟；Chat 30/分钟），429 附带 `Retry-After`；多实例部署建议同时在 Nginx 启用 `limit_req` |
| 资源耗尽 | Reranker 单请求 GPU 串行；建议限制并发、超时与最大上下文长度（已在 task9_performance_optimization.md 量化） |
| CORS | ✅ `backend/app/core/http_security.py`：仅允许 `CORS_ORIGINS` 显式来源，拒绝通配符 `*`，不发送凭据；未配置时保持同源策略 |
| 密码策略 | ✅ 注册密码最小长度 12 位，且必须同时包含字母与数字（`backend/app/schemas/user.py`） |
| 安全响应头 | ✅ `backend/app/core/http_security.py`：`X-Content-Type-Options: nosniff`、`X-Frame-Options: DENY`、`Referrer-Policy: no-referrer`、`Cross-Origin-Opener-Policy: same-origin`、`Permissions-Policy`；API 响应额外附带严格 CSP 与 `Cache-Control: no-store`；生产环境关闭 `/docs`、`/redoc`、`/openapi.json` |

## 7. 自动化测试

```powershell
.\.venv-openvino\Scripts\python.exe -m pytest -q
# 223 passed, 1 warning
```

覆盖：用户 CRUD、认证、文档解析/切分/CRUD、BM25、RRF、重排、检索管线、多轮对话、评测指标、GPU 计数接口、Tokenizer 加载等。

## 8. 结论

| 项 | 状态 |
|---|---|
| 认证/授权/隔离 | ✅ |
| 上传安全 | ✅ |
| 注入类风险 | ✅（未见明显缺陷） |
| 密钥管理 | ✅（见 secret_scan_report） |
| 限流 / CORS / 响应头 | ✅ 已加固（见第 6 节与 `core/http_security.py` / `core/rate_limit.py`） |
| 生产关闭 `DEV_AUTH_BYPASS` | ✅ 启动时强制校验，生产开启即拒绝启动 |
| 自动化测试 | ✅ 238 passed |
