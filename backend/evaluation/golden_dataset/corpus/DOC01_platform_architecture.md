# EnterpriseRAG 平台架构说明

EnterpriseRAG 是面向企业内部知识管理的检索增强生成（RAG）问答平台。后端基于 Python 3.12 与 FastAPI 构建，前端采用 Vue 3 与 TypeScript 开发。

文本向量化使用 BGE-M3 模型，输出 1024 维向量，向量索引由 ChromaDB 持久化存储。关键词检索采用 BM25 算法，参数为 k1=1.5、b=0.75。

混合检索将向量检索与 BM25 的结果通过 RRF 融合，RRF 常数 k=60。候选集大小取 top_k 的 3 倍，且最小为 10。精排阶段使用 BGE-Reranker-v2-m3 交叉编码器，通过 OpenVINO 部署到 Intel Iris Xe 集成显卡上运行，精度为 fp32。系统默认返回 top_k=5 条结果。

完整问答链路为：Query Rewrite 查询改写 → Hybrid 混合检索 → Reranker 精排 → Context 上下文构造 → LLM 生成答案 → 来源引用（Citation）。大语言模型接口对接 DeepSeek。
