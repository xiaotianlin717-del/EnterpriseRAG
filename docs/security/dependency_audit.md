# 依赖审计报告（Task 8.9）

**项目：** EnterpriseRAG
**审计时间（UTC）：** 2026-12-21
**结论：** ⚠️ `requirements.txt` 与**实际验证环境不一致**，必须修复；未执行 `pip-audit`（建议纳入 CI）；存在若干重型/可选依赖建议拆分。

---

## 1. 环境概况

- 虚拟环境：`.venv-openvino`（Python 运行时）。
- 已安装第三方包数量：**159**。
- 关键版本（实测）：transformers 4.57.6、tokenizers 0.22.2、peft 0.22.0、openvino 2026.5.1、optimum 2.3.1、optimum-intel 2.2.0、torch 2.15.0+cpu、numpy 2.5.5、FlagEmbedding 1.4.2、sentencepiece 0.2.3。

## 2. requirements.txt 与实测环境不一致（高优先级）

| 包 | requirements.txt | 实际运行环境 |
|---|---|---|
| transformers | **5.27.1** | **4.57.6** |
| tokenizers | **0.23.3** | **0.22.2** |
| huggingface_hub | 2.7.0 | 0.36.2（运行时报） |
| optimum / optimum-intel | 未列出 | 2.3.1 / 2.2.0 |
| nncf | 未列出 | 已安装（用于 INT8 量化） |
| peft | 0.22.0 | 0.22.0 ✅ |

**影响：** 按 `requirements.txt` 全新安装会得到未经验证的 transformers 5.x，可能破坏 Tokenizer/模型加载（见 Task 8.4）。**发布前必须用验证过的环境重新生成锁文件。**

**处置建议：**
```powershell
.\.venv-openvino\Scripts\python.exe -m pip freeze > requirements.lock.txt
```
并区分：
- `requirements.txt`（运行必需，锁定实测版本）
- `requirements-dev.txt`（pytest、ruff 等）
- `requirements-optional.txt`（datasets、ir_datasets、kubernetes、opentelemetry、sentence-transformers 等可选/传递依赖）

## 3. 依赖健康度

- 未发现已安装包名包含已知恶意/仿冒包（人工核对主要名称）。
- **未运行** `pip-audit` / `safety`（环境未安装）。建议在 CI 中加入：
  ```powershell
  .\.venv-openvino\Scripts\python.exe -m pip install pip-audit
  .\.venv-openvino\Scripts\python.exe -m pip_audit -r requirements.lock.txt
  ```
- 部分版本号较为前沿（如 starlette 1.10.0、pydantic 2.14.4、openai 3.68.0），需以本次 223 项测试通过为当前验证基线。

## 4. 前端 npm 依赖

- 前端位于 `frontend/`，另有根目录 `package.json`。需在发布前执行：
  ```powershell
  npm audit --omit=dev
  npm ci
  ```
- 本次审计未执行 npm audit（不在当前 shell 环境范围）；列入发布检查清单。

## 5. 结论

| 项 | 状态 |
|---|---|
| 版本锁定与实测一致 | ❌ 需重新生成（transformers/tokenizers 不一致） |
| 漏洞扫描（pip-audit） | ⏳ 未执行，建议纳入 CI |
| 依赖分层（运行/开发/可选） | ⏳ 建议拆分 |
| 注册表来源核对 | ✅ 未发现可疑包名 |
