# 开源许可证审计报告（Task 8.9）

**项目：** EnterpriseRAG
**审计时间（UTC）：** 2026-12-21
**结论：** ⚠️ **PyMuPDF 系列为 AGPL-3.0（强著佐权）**，是唯一需要决策的高风险项；模型权重（BGE-M3 / BGE-Reranker）为 MIT，可随项目分发但体积大；其余直接依赖以 MIT/Apache-2.0/BSD 为主。

---

## 1. Python 依赖许可证（直接/关键依赖）

> License 信息来自已安装包元数据（`License`/Classifier）与对应上游项目。部分包未在元数据中声明 License 字段，以下按上游公开许可标注。

| 包 | 用途 | 许可证 | 风险 |
|---|---|---|---|
| fastapi / starlette / pydantic / sqlalchemy | Web / ORM | MIT / BSD-3 / MIT / MIT | 低 |
| uvicorn | ASGI | BSD-3-Clause | 低 |
| openai | LLM SDK | Apache-2.0 | 低 |
| python-jose / argon2-cffi | 认证 / 密码哈希 | MIT | 低 |
| python-docx | DOCX 解析 | MIT | 低 |
| rank-bm25 / jieba | 关键词检索 / 分词 | Apache-2.0 / MIT | 低 |
| numpy / scipy / pandas | 数值 | BSD-3 / BSD-3 / BSD-3 | 低 |
| transformers / tokenizers | 模型/Tok 化 | Apache-2.0 | 低 |
| openvino / optimum / optimum-intel / nncf | 推理/优化 | Apache-2.0 | 低 |
| torch | 张量 | BSD-3-Clause | 低 |
| FlagEmbedding | BGE 封装 | MIT | 低 |
| chromadb | 向量库 | Apache-2.0 | 低 |
| sentencepiece | 分词 | Apache-2.0 | 低 |
| onnxruntime | ONNX 运行时 | MIT | 低 |
| peft | 参数高效微调 | Apache-2.0 | 低 |
| pypdf | PDF 解析 | **BSD-3-Clause** | 低 ✅（替代 pymupdf） |
| pymupdf | PDF 解析 | AGPL-3.0（或商业授权） | 已移除，不再作为项目依赖 |
| pymupdf4llm | PDF→Markdown | AGPL-3.0 | 已移除 |
| pymupdf_layout | 版面分析 | AGPL-3.0 | 已移除 |
| Pygments | 语法高亮 | BSD-2-Clause | 低 |
| PyYAML / jinja2 / click | 通用 | MIT / BSD-3 / BSD-3 | 低 |
| kubernetes / opentelemetry-* | 传递依赖 | Apache-2.0 | 低 |
| datasets / sentence-transformers / ir-datasets | 可选/传递 | Apache-2.0 | 低 |

## 2. 高风险项：PyMuPDF（AGPL-3.0）—— 已解决

- **原状：** `backend/app/services/document_parser.py` 曾通过 PyMuPDF（fitz/pymupdf4llm/pymupdf_layout）解析 PDF。
- **风险：** AGPL-3.0 要求：若将源码集成进软件并通过网络提供服务，须以 AGPL 兼容方式提供**完整对应源码**，且不得附加额外限制。
- **处置（已完成）：**
  1. `document_parser.py` 改用 **`pypdf`（BSD-3-Clause）** 实现 PDF 文本提取，并处理加密 PDF；
  2. `requirements.txt` / `requirements.lock.txt` 移除 `pymupdf`、`pymupdf4llm`、`pymupdf_layout`，新增 `pypdf==5.1.0`；
  3. 验证环境中卸载上述 PyMuPDF 包，测试全部通过；
  4. 项目顶层新增 `LICENSE`（MIT），与宽松许可依赖一致。
- **结论：** 不再存在 AGPL 传染风险；如后续需增强 PDF 版面/表格解析，应优先选择宽松许可方案（如 `pdfplumber` MIT、`pdfminer.six` MIT、`pypdf` BSD）。

## 3. 模型许可证

| 模型 | 许可 | 说明 |
|---|---|---|
| BAAI/bge-m3（Embedding） | MIT | 允许商用与再分发；权重不入 Git，通过下载脚本获取 |
| BAAI/bge-reranker-v2-m3（Reranker） | MIT | 同上 |

- 本项目自有的 OpenVINO 转换产物（`models/openvino/*`）属于上述权重的衍生格式，遵循同一许可；因体积（~5GB）**不进入 Git 仓库**，通过 `scripts/` 下载/转换脚本提供。

## 4. 数据集与语料

- `backend/evaluation/golden_dataset/corpus/*.md` 为**本项目原创**的企业知识示例文本，无第三方版权，可随项目以项目许可证分发。
- 原始 `data/enterprise_rag.db` 中的 `requirements.txt` 文档为项目依赖清单，无版权问题；数据库文件本身不入库（`.gitignore` 排除 `data/`）。

## 5. 第三方源码与前端依赖

- 前端若使用 Vue/TypeScript 生态（vue、vite 等），需在发布前执行 `license-checker`/`npm ls` 核对；Vue 生态主要为 MIT。
- 根目录遗留的第三方补丁 `.zip` 不应进入发布仓库（见 secret_scan_report）。

## 6. 结论

| 项 | 状态 |
|---|---|
| 主要依赖 MIT/Apache/BSD | ✅ |
| PyMuPDF AGPL-3.0 | ✅ 已移除，PDF 解析改用 pypdf（BSD-3-Clause） |
| 模型许可（BGE-M3 / Reranker） | ✅ MIT，权重不入 Git |
| 自有语料版权 | ✅ 原创 |
| npm 依赖许可核对 | ⏳ 发布前执行 |
| 项目顶层 LICENSE 文件 | ✅ 已添加 MIT（`LICENSE`） |
