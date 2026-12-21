# 部署与运维手册

EnterpriseRAG 支持通过 Docker Compose 进行独立部署。后端服务默认监听 8000 端口，前端服务默认监听 5173 端口。

系统提供健康检查接口 /health，用于监控服务存活状态。默认数据库为 SQLite，数据文件位于 data 目录；生产环境可切换为 MySQL。

本地模型权重存放在 models/openvino 目录下，包含 BGE-M3 向量模型与 BGE-Reranker 重排序模型。后端启动命令为 uvicorn backend.app.main:app。运行日志默认写入 /var/log/enterprise_rag 目录。

部署前须通过环境变量配置模型路径与推理设备，并在启动后访问健康检查接口确认服务正常。
