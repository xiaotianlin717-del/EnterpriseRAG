# EnterpriseRAG Retrieval Evaluation

## A-E retrieval experiments

The experiment runner reuses the production retrieval services through
`retrieval_adapters.py`. The online `/chat/ask` route and its default retrieval
behavior remain unchanged.

| Method | Configuration |
|---|---|
| `dense` | BGE-M3 + ChromaDB |
| `bm25` | Jieba + BM25Okapi |
| `hybrid` | Dense + BM25 + production RRF |
| `hybrid_reranker` | Hybrid + BGE-Reranker-v2-m3 |
| `hybrid_reranker_rewrite` | Hybrid + Reranker + saved `rewritten_query` |

All methods use the same `top_k` and candidate pool size. The candidate pool
follows the online retrieval policy: `max(top_k * 3, 10)`. Methods A and B
return their first `top_k` candidates; C returns the first `top_k` RRF results;
D and E rerank the same Hybrid candidate pool.

Method E uses the dataset's precomputed `rewritten_query`. It does not call the
LLM rewrite service during the benchmark, so repeated runs use the same query
text. If a record has no saved rewrite, E uses the original query and records
`rewrite_applied=false`.

### Run a real benchmark (Windows PowerShell)

The runner requires at least 30 human-verified queries with coverage of all six
query types. It uses the local application database and the supplied user ID
to preserve the existing per-user document isolation.

```powershell
cd E:\项目\EnterpriseRAG

# Confirm runner options
python -m backend.evaluation.experiments --help

# Run all five methods against the real Golden Dataset
python -m backend.evaluation.experiments `
  --user-id 1 `
  --top-k 5 `
  --dataset backend\evaluation\datasets\golden_dataset.jsonl `
  --output-dir backend\evaluation\results

# Evaluate modules and full project
python -m pytest tests\evaluation -q
python -m pytest -q
```

Replace `1` with the ID of the account that owns the benchmark documents.

### Output files

- `results.json`: run metadata, dataset summary, aggregate metrics, metrics by
  query type, per-query rankings, and timing summaries.
- `results.csv`: one row per query and method, including ranking metrics,
  returned Chunk IDs, the effective query, rewrite status, and stage timings.

Latency fields include `embedding_ms`, `dense_ms`, `document_mapping_ms`,
`bm25_ms`, `rrf_ms`, `reranker_ms`, and `total_ms`. Each field is summarized
with mean, P50, P95, and maximum.

The first embedding or reranker invocation can include lazy model
initialization. The dedicated Stage 2 performance task will report model
initialization separately from steady-state inference.

The runner does not populate or synthesize Golden Dataset labels. The real
benchmark runs after the dataset has passed the human-annotation readiness
check.
