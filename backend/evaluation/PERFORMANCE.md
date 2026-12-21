# Task 6A：EnterpriseRAG 检索性能基线

## 测试范围

该脚本直接调用生产服务 `backend.app.services.retrieval.retrieve_chunks`，测量检索链路：

1. Query Embedding
2. ChromaDB Dense Retrieval
3. BM25 Retrieval
4. RRF Fusion
5. BGE-Reranker

测试包含 BM25 冷缓存/热缓存，以及 1、5、10、20 并发档位。

该阶段不包含 HTTP 网络开销、Query Rewrite 和 LLM 回答生成，便于单独观察检索链路。

## 执行

在项目根目录、已激活 `.venv` 的 PowerShell 中执行：

```powershell
python -m backend.evaluation.performance `
  --user-id 1 `
  --query "替换成知识库中的真实检索问题一" `
  --query "替换成知识库中的真实检索问题二" `
  --concurrency 1 5 10 20 `
  --requests 30 `
  --warmup 3 `
  --bm25-hot-repeats 10 `
  --top-k 5 `
  --output-dir backend\evaluation\performance_results
```

将 `--user-id 1` 改为实际拥有已入库文档的用户 ID。问题建议从当前知识库中选择 3–10 条具有代表性的真实问题。

## 输出

每次运行生成三个带时间戳的文件：

- `performance_baseline_*.json`：完整机器可读结果
- `performance_baseline_*.csv`：并发档位与缓存阶段的扁平指标
- `performance_baseline_*.md`：可阅读的性能报告

## 指标定义

- P50 / P95 / P99：请求延迟的 nearest-rank 百分位数
- QPS：完成请求数 / 本档测试总耗时（秒）
- 成功 QPS：成功请求数 / 本档测试总耗时（秒）
- CPU：基准测试 Python 进程的采样 CPU 使用率
- 内存：基准测试 Python 进程的 RSS 内存
- BM25 冷缓存：清空用户级 BM25 缓存后首次索引构建与检索耗时
- BM25 热缓存：同一用户索引已构建后的重复检索耗时

## 验收命令

```powershell
python -m pytest tests\evaluation\test_performance.py -q
python -m pytest -q
python -m backend.evaluation.performance --help
```
