# 密钥与敏感信息扫描报告（Task 8.9）

**项目：** EnterpriseRAG
**审计时间（UTC）：** 2026-12-21
**结论：** ✅ 仓库未跟踪 `.env`；后端代码无硬编码 API Key；⚠️ 根目录存在大量一次性审计/补丁产物（未跟踪），需在 GitHub 发布前清理；⚠️ 当前本地 `.env` 含 `DEV_AUTH_BYPASS`，生产必须关闭。

---

## 1. Git 跟踪与忽略

| 检查项 | 结果 |
|---|---|
| `.env` 是否被 git 跟踪 | ❌ 否（仅 `.env.example` 被跟踪）✅ |
| `.gitignore` 是否覆盖 | ✅ 覆盖 `.env`、`.env.*`、`models/`、`data/`、`*.db`、`*.sqlite*`、`backend/evaluation/performance_results/`、`.venv*/`、`*.zip`、`*.bak`、`*.patch`、`*_audit.txt` |
| `.gitignore` 重复段 | ⚠️ 存在重复的 "Safety Rules" 块（需清理，见下） |

## 2. 硬编码密钥扫描

对 `backend/**/*.py` 搜索 `sk-...` 与 `api_key = "..."` 模式：**0 命中**。

- `.env.example` 仅包含**空值占位**（`LLM_API_KEY=` 等），无真实密钥。✅
- `JWT_SECRET_KEY` 未硬编码：`backend/app/core/security.py` 无默认回退，缺失时 `raise RuntimeError("JWT_SECRET_KEY 未配置")`。✅

## 3. 本地 `.env` 键清单（仅键名，未读取值）

```
LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, JWT_SECRET_KEY, JWT_ALGORITHM,
ACCESS_TOKEN_EXPIRE_MINUTES, APP_ENV, DEV_AUTH_BYPASS, DEV_USER_ID,
BGE_RERANKER_* (MODEL_PATH/DEVICE/CPU_THREADS/BATCH_SIZE/MAX_LENGTH),
BGE_M3_* (BACKEND/OV_DEVICE/OV_PRECISION/BATCH_SIZE)
```

**风险与处置：**
- ⚠️ `DEV_AUTH_BYPASS` 在**本地** `.env` 中存在。`dependencies.py` 中该开关默认 `"false"`，但若生产环境误开可绕过鉴权（直接以 `DEV_USER_ID` 访问）。**生产必须设为 false 或删除。**
- `.env` 已被 `.gitignore` 忽略，不会被提交；发布前仍需确认 `git status` 无 `.env`。

## 4. Git 历史中的敏感信息

- 仅 2 个历史提交（`f24e3a7` 初始化、`5825550` 后端基础架构）。未发现 `.env`/密钥提交（`git ls-files` 仅含 `.env.example`）。
- 建议发布前执行一次全历史扫描：
  ```powershell
  git log --all --full-history -- .env
  git grep -I -n "sk-" $(git rev-list --all) -- "*.py" 2>$null
  ```

## 5. 模型权重与数据

- `models/`（~5GB 权重）与 `data/`（SQLite 数据库）均被 `.gitignore` 排除，**不进入 Git**。✅
- 模型通过 HF/本地路径加载；权重应通过发布页面/下载脚本分发，不提交仓库。

## 6. 根目录待清理的一次性产物（未跟踪）

以下为开发过程遗留、不应进入 GitHub 的文件（部分已被 `.gitignore` 忽略，部分未被忽略）：
- 补丁/压缩包：`*.zip`（多个）、`apply_task4_rrf_patch.py`、`apply_task5_bm25_patch.py`
- 审计/源码转储：`*_source.txt`、`*_audit*.txt`、`reranker_review.txt`、`task6_*.txt`、`前后端对接资料.txt`、`V2补充资料.txt`、`RAG优化阶段资料.txt`
- 脚本/备份：`*.ps1`、`README.md.security-backup`、`.gitignore.backup`、`probe.py`、`test_reranker_standalone.py`、`README_TASK4.md` 等
- 错误日志：`kernel.errors.txt`

**处置：** 发布前移动到 `archive/`（不提交）或直接删除；并在 `.gitignore` 增加 `*.zip`、`*.ps1`、`kernel.errors.txt`、`*_source.txt` 等（多数已覆盖）。同时删除 `.gitignore` 中重复块。

## 7. 结论

| 项 | 状态 |
|---|---|
| 无硬编码密钥 | ✅ |
| `.env` 未入库 | ✅ |
| 模型/数据未入库 | ✅ |
| `.env.example` 仅占位 | ✅ |
| 生产关闭 `DEV_AUTH_BYPASS` | ✅ 启动时强制校验：生产环境（`APP_ENV` 非 `development`）开启该键时应用拒绝启动；本地开发启用时启动日志记录警告，且 `.env` 不进入仓库 |
| 根目录产物清理 / `.gitignore` 去重 | ⚠️ 发布前执行 |
