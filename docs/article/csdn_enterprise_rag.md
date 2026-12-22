# 从 0 到 1 构建企业级 RAG 知识库问答系统：FastAPI + Vue 3 + OpenVINO 完整实战

> 一个可本地运行、可量化评估、可部署的企业级 RAG 项目：FastAPI 后端 + Vue 3 前端 + BGE-M3 / BGE-Reranker 本地 OpenVINO 推理，覆盖混合检索、引用溯源、多轮对话、Golden Dataset 评估、安全加固与 Docker 部署。
>
> 项目地址：<https://github.com/xiaotianlin717-del/EnterpriseRAG>

@[TOC](文章目录)

## 一、项目概览

很多 RAG Demo 只做到“上传文档 → 向量检索 → 丢给大模型”，真正落地企业知识库时，会碰到检索效果不稳、引用无法追溯、无依据时乱答、性能不可量化、缺少界面与部署方案等问题。

EnterpriseRAG 的目标是把这些问题逐项闭环：

- **完整业务链路**：登录/注册 → 文档上传 → 解析切分 → 向量入库 → 混合检索 → 引用问答 → 多轮对话；
- **本地推理**：BGE-M3 Embedding 与 BGE-Reranker-v2-m3 通过 OpenVINO 运行在 Intel iGPU / CPU；
- **可量化评估**：基于自建 Golden Dataset，对比 7 种检索策略，并评估生成质量与稳定性；
- **工程化交付**：238 项自动化测试、Docker/Compose、Nginx、安全加固与完整文档。

**技术栈一览**

| 层次 | 技术 |
|---|---|
| 后端 | Python 3.12、FastAPI、Pydantic、SQLAlchemy、SQLite、JWT |
| 前端 | Vue 3、TypeScript、Vite、Element Plus、Pinia、Vue Router |
| 检索 | OpenVINO BGE-M3、ChromaDB、BM25（jieba）、RRF |
| 重排 | OpenVINO BGE-Reranker-v2-m3（fp32） |
| 生成 | DeepSeek / OpenAI 兼容 LLM API |
| 测试与部署 | pytest、Docker、docker-compose、Nginx |

## 二、系统运行效果

> 以下截图均来自本地实际运行的系统：FastAPI 后端（`127.0.0.1:8000`）+ Vite/Vue 3 前端（`127.0.0.1:5173`）。演示账号为 `demo`，对话内容为演示数据。

**图 1：登录页**

![登录页](https://i-blog.csdnimg.cn/direct/81122e4a307d4f579e1f22ca056127d0.png#pic_center)

**图 2：注册页**（支持账号登录与用户注册切换）

![注册页](https://i-blog.csdnimg.cn/direct/3ccc4029ff404c72bc3005161b24dc4c.png#pic_center)

**图 3：工作台**（登录后入口，展示个人信息与功能导航）

![工作台](https://i-blog.csdnimg.cn/direct/00d3b9385f724aa2b966f74ce3768443.png#pic_center)

**图 4：文档管理**（上传、搜索、分页、解析与删除）

![文档管理](https://i-blog.csdnimg.cn/direct/99e024ff0e1749c3bbf8a3fb7747c206.png#pic_center)

**图 5：智能问答**（多轮对话、Markdown 回答、模型标识）

![智能问答](https://i-blog.csdnimg.cn/direct/b0955e996cd84945b21d73f05f594efa.png#pic_center)

**图 6：引用来源展开**（查看来源文档块、相似度与引用编号）

![引用来源](https://i-blog.csdnimg.cn/direct/5c1f96a09e65479d84c1111e239fd427.png#pic_center)

**图 7：API 文档（Swagger UI）**

![API 文档](https://i-blog.csdnimg.cn/direct/ecb3e0f9d7e44100b4ecea0293794628.png#pic_center)

## 三、系统架构

**整体架构**

```text
浏览器（Vue 3 SPA）
        │  /api 反向代理
        ▼
FastAPI /api/v1
├── 用户与鉴权：JWT + Argon2 + 用户隔离
├── 文档模块：上传校验 → 解析 → 切分 → Embedding → ChromaDB
├── 检索模块：BGE-M3 Dense + BM25 + RRF
├── 重排模块：BGE-Reranker-v2-m3（OpenVINO，可选）
├── 问答模块：Query Rewrite → LLM → 引用校验 → 弃答
└── 会话模块：conversations / messages（SQLite）
        │
        ├── ChromaDB（向量库）
        ├── BM25 索引（jieba，按用户维护）
        └── LLM API（DeepSeek / OpenAI 兼容）
```

**一次 RAG 问答的完整链路**

```text
用户问题
  ▼
Query Rewrite（结合多轮历史，失败自动回退原问题）
  ▼
Hybrid Retrieval
  ├─ Dense：BGE-M3 → ChromaDB
  └─ BM25：jieba 分词 + BM25Okapi（k1=1.5，b=0.75）
  ▼
RRF 融合（k=60）
  ▼
Reranker（可选，BGE-Reranker-v2-m3）
  ▼
Top-K 上下文 + 历史 → Prompt
  ▼
LLM 生成回答（带 [来源N] 引用）
  ▼
引用编号校验 → 保存会话与消息 → 返回
```

## 四、核心实现

### 4.1 认证、鉴权与用户隔离

- 密码使用 `pwdlib` 的 Argon2 哈希，不保存明文；
- JWT（HS256）签名，`JWT_SECRET_KEY` 缺失时应用直接启动失败；
- `get_current_user` / `get_current_active_user` 统一处理 401/403；
- 文档、向量检索、会话、消息全部按 `user_id` 过滤，避免越权访问；
- 注册密码至少 12 位，且必须同时包含字母和数字；
- `DEV_AUTH_BYPASS` 只允许在 `APP_ENV=development` 下使用，生产环境开启会直接拒绝启动。

### 4.2 文档上传、解析与入库

- 支持 **PDF / DOCX / TXT**，单文件限制 20MB，流式写入并对超限文件立即清理；
- 存储文件名使用 `uuid4().hex + 扩展名`，避免原始文件名引发路径穿越；
- PDF 使用 **pypdf**、DOCX 使用 **python-docx**、TXT 自动识别常见编码；
- 使用 `RecursiveCharacterTextSplitter` 切分，默认 `chunk_size=800`、`chunk_overlap=150`；
- BGE-M3 向量化并写入 ChromaDB，同时更新 SQLite 中的 `document_chunks`；
- 文档增删或重新解析后主动失效该用户的 BM25 缓存，保证检索一致。

> 合规说明：项目最初使用 PyMuPDF 解析 PDF，但其 AGPL-3.0 许可证不适合作为企业依赖；现已替换为 BSD-3-Clause 的 **pypdf**，项目顶层采用 MIT License。

### 4.3 混合检索与 RRF 融合

```text
RRF(d) = Σ 1 / (k + rank_i(d))，k = 60
```

- **Dense 检索**：BGE-M3 生成查询向量，在 ChromaDB 中按用户过滤检索；
- **BM25 检索**：jieba 分词 + `BM25Okapi(k1=1.5, b=0.75)`，按用户维护语料与缓存；
- **RRF 融合**：对多路结果按排名融合，避免单一相似度指标偏置；
- 融合候选可再交给 Reranker 精排，最终取 Top-K 构建上下文。

### 4.4 Query Rewrite、引用与弃答

- **Query Rewrite**：多轮追问中包含指代、省略时，结合最近历史改写为可独立检索的问题；任何异常自动回退原问题；
- **引用上下文**：每个检索块在 Prompt 中标记为 `来源 N`，要求模型在关键结论后输出 `[来源 N]`；
- **引用校验**：返回前用正则校验引用编号，规范化合法引用，记录越界引用告警；
- **弃答策略**：检索结果为空时直接返回“未检索到相关内容”，不调用大模型；Prompt 同时约束无依据时明确说明，不做编造。

### 4.5 多轮对话持久化

- `conversations` 与 `messages` 表保存会话、消息、引用来源、模型名与 Token 用量；
- 首次提问自动创建会话并根据问题生成标题；
- 读取最近若干轮历史消息作为 Prompt 上下文；
- 支持会话重命名、删除、消息分页查询，删除会话时级联清理消息。

## 五、本地推理与性能

### 5.1 OpenVINO 模型

| 模型 | 用途 | 设备 |
|---|---|---|
| BGE-M3 Embedding（1024 维 dense） | 文档与查询向量化 | OpenVINO GPU.0 / CPU |
| BGE-Reranker-v2-m3（fp32） | 候选重排 | OpenVINO GPU.0 / CPU |

模型权重不进入 Git，放置在 `models/openvino/` 下；通过环境变量切换后端与设备，未配置 LLM Key 时无法完成真实生成。

### 5.2 数值一致性与 Tokenizer

- PyTorch 与 OpenVINO 推理结果 logits 最大绝对误差 **6e-6**，排序一致；
- Batch 1/4/8/16 输出保持一致（批不变性）；
- Tokenizer 确认 `Metaspace + Unigram`，中英文、混合、特殊字符、长文本、空输入与截断场景均通过；
- 针对 Transformers 的 `incorrect regex pattern` 误报，新增 `hf_tokenizer.py` 安全抑制并接入 Embedding/Reranker 后端。

### 5.3 性能数据

- Reranker 加载约 **8.05s**，单例常驻；
- 单请求（batch=1）约 262–464ms；batch 4/8/16 稳态约 **168–175ms**；
- 最终基准配置采用 **Batch=16**；
- **INT8 重排模型被禁用**：logits 塌缩为近似常量、排序错乱，无法通过质量验收；生产统一使用 fp32。

Hybrid + Reranker 稳定性测试（5 轮 × 2 Batch × 4 并发）：

| 指标 | 结果 |
|---|---|
| Hybrid+Reranker 请求 | 360 次，0 失败 |
| 全策略请求 | 1440 次，0 失败 |
| 吞吐 | 约 0.79 RPS 饱和 |
| 延迟特征 | 近似“并发数 × 1.25s”，Reranker 串行推理为瓶颈 |
| 资源峰值 | System CPU 25%，进程树 RSS 6944 MiB，GPU Engine 102.168% |

## 六、检索与生成质量评估

### 6.1 Golden Dataset v1.0

- 原创企业语料 6 篇，切分后 15 个 Chunk；
- 30 条标注查询，覆盖 8 类：factual、semantic、multi_keyword、long_document、multi_document、ambiguous、no_answer、multi_turn；
- 其中 28 条可答、2 条无答案。

### 6.2 七组检索策略对照

| 策略 | 说明 | R@5 | MRR@5 | NDCG@5 | P95 (ms) | RPS |
|---|---|---:|---:|---:|---:|---:|
| A | Dense | 1.000 | 0.982 | 0.963 | 56.9 | 20.38 |
| B | BM25 | 0.964 | 0.946 | 0.940 | 0.3 | 7553.89 |
| C | Hybrid 加权 | 1.000 | 0.976 | 0.973 | 53.5 | 20.74 |
| D | Hybrid + RRF | 1.000 | 0.973 | 0.963 | 55.7 | 20.41 |
| E | Hybrid + Reranker | 1.000 | 0.964 | 0.943 | 1230.8 | 1.09 |
| F | Rewrite + Hybrid-RRF | 1.000 | 1.000 | 0.989 | 83.9 | 18.61 |
| G | Rewrite + RRF + Reranker | 1.000 | 1.000 | 0.977 | 906.6 | 1.13 |

**结论**

1. 综合效果最好的是 **F（Query Rewrite + Hybrid-RRF）**：MRR@5 1.000、NDCG@5 0.989、P95 83.9ms；
2. **Reranker 在当前 15 Chunk 小语料上没有质量增益**：E 的 MRR/NDCG 低于 Hybrid+RRF，且延迟约为 F 的 15 倍；
3. Query Rewrite 对融合链路有可见提升：相对 D，MRR 0.973 → 1.000，NDCG 0.963 → 0.989；
4. Reranker 更适合在“候选裁剪到 4–8 个”或低置信度弃答场景使用，需在更大数据集 v2 上复测。

### 6.3 生成质量

| 指标 | 结果 |
|---|---:|
| context_evidence_recall | 0.7765 |
| mean_faithfulness | 0.6897 |
| abstain_accuracy | 1.0000 |
| 无答案查询最高分 | 0.0028 |
| 可答查询最低分 | 0.0537 |
| 可答查询误弃答率 | 0.0000 |

弃答阈值 0.05 时，无答案与可答查询分数分离清晰；文档建议阈值可在 0.02–0.05 区间选取。该评估为离线确定性代理指标，真实 LLM 生成质量（Exact Match、人工忠实度）待配置真实 Key 后补充。

## 七、安全与合规

| 风险项 | 处理方式 |
|---|---|
| 限流 | 应用内滑动窗口：默认 120 次/分钟，登录注册 10 次/分钟，Chat 30 次/分钟；Nginx 再加 `limit_req` |
| CORS | `CORS_ORIGINS` 显式白名单，禁止 `*` |
| 安全响应头 | nosniff、X-Frame-Options、Referrer-Policy、Permissions-Policy；API 加严格 CSP 与 `no-store` |
| 生产文档泄露 | 生产环境自动关闭 `/docs`、`/redoc`、`/openapi.json` |
| 开发鉴权旁路 | 仅 development 可用，生产开启即拒绝启动 |
| 上传安全 | 扩展名白名单、20MB 限制、uuid 文件名、空文件拒绝、失败清理 |
| 密码策略 | 最少 12 位，字母 + 数字，Argon2 哈希 |
| 依赖许可证 | 移除 AGPL 的 PyMuPDF，改用 BSD-3 的 pypdf，项目使用 MIT License |
| 密钥与数据 | `.env`、`data/`、`models/` 等均在 `.gitignore`，扫描未发现硬编码密钥 |

## 八、测试与构建

最终测试基线：`pytest -q` → **238 passed, 1 warning**（PEFT FutureWarning，非阻塞）。

```powershell
# 后端测试
$env:HF_HUB_OFFLINE="1"; $env:PYTHONIOENCODING="utf-8"
.\.venv-openvino\Scripts\python.exe -m pytest -q

# 前端类型检查 + 生产构建
cd frontend
npm run build
```

测试覆盖：用户 CRUD、认证与安全加固、文档解析/切分/CRUD、BM25 缓存、RRF、检索管线、重排、Query Rewrite、多轮会话、Tokenizer、GPU 计数与评估模块等。

## 九、快速运行与部署

### 9.1 本地运行

```powershell
# 1. 安装依赖（以验证过的锁文件为准）
.\.venv-openvino\Scripts\python.exe -m pip install -r requirements.lock.txt

# 2. 配置环境变量
copy .env.example .env    # 填写 LLM_API_KEY、JWT_SECRET_KEY 等

# 3. 启动后端
$env:HF_HUB_OFFLINE="1"
.\.venv-openvino\Scripts\python.exe -m uvicorn backend.app.main:app --port 8000

# 4. 启动前端
cd frontend
npm ci
npm run dev
```

健康检查：

```powershell
curl http://localhost:8000/health
# {"status":"ok","service":"EnterpriseRAG","version":"0.1.0"}
```

模型权重约 5GB，不随代码分发，需单独下载到 `models/openvino/`。

### 9.2 Docker Compose

```powershell
$env:BGE_RERANKER_OV_DEVICE="CPU"   # 容器默认 CPU；GPU 需宿主 OpenVINO GPU 运行时
docker compose up -d --build
# 前端 http://localhost:5173，后端 http://localhost:8000
docker compose down
```

- 后端镜像使用 `python:3.12-slim`，依赖来自 `requirements.lock.txt`，模型与数据通过卷挂载；
- 前端镜像使用 Nginx 托管构建产物，并反向代理 `/api/` 到后端；
- Nginx 已配置安全响应头、20MB 上传限制与 `limit_req`；
- Compose 显式设置 `APP_ENV=production`、`DEV_AUTH_BYPASS=false`、`RATE_LIMIT_ENABLED=true`。

## 十、踩坑与经验

1. **AGPL 依赖要在早期处理**：PyMuPDF 换为 pypdf 后，需要重新测试 PDF 解析（包括加密 PDF）并同步锁文件，避免“代码换了、依赖没清干净”。
2. **requirements 版本漂移**：手工维护的依赖与实测环境容易不一致，应保存由验证环境导出的 `requirements.lock.txt`，部署以锁文件为准。
3. **Reranker 不是“加了就更好”**：小语料上 RRF 已经排对，Reranker 反而降低 NDCG 且延迟约 15 倍，必须用对照实验决策。
4. **INT8 量化验收要看排序一致性**：INT8 重排模型实测 logits 塌缩、排序错乱，只看“能跑/更快”很容易造成线上事故。
5. **GPU 监控采样的退出竞态**：压测结束进程退出时采样偶发失败；修复方式为参数校验、采样容错与空值守卫，并补单元测试。
6. **开发旁路不能带进生产**：`DEV_AUTH_BYPASS` 通过启动时强制校验（非 development 直接拒绝启动）比依赖代码评审更可靠。

## 十一、总结与后续规划

EnterpriseRAG 不只是一个 RAG Demo，而是一次完整的工程实践：从 Web 界面、JWT 鉴权、文档解析与混合检索，到 OpenVINO 本地推理、Golden Dataset 评估、安全加固与 Docker 部署。

后续计划：

- 扩展 Golden Dataset v2，复核 Reranker 的真实收益；
- 接入真实 LLM 后补充生成质量评估（Exact Match、引用忠实度、人工评审）；
- 落地候选裁剪 10→4/8、Reranker 并发扫描与监控异步化；
- 前端去除脚手架残留、路由级拆包、移动端适配与 lint/组件测试；
- 多实例部署时限流与缓存下沉到 Redis / 网关层；
- INT8 重做：排除分类头或仅权重量化，以排序一致性作为验收门槛。

项目地址：<https://github.com/xiaotianlin717-del/EnterpriseRAG>

如果这个项目对你有帮助，欢迎 Star；也欢迎在 Issues 中交流企业 RAG 的落地经验。
