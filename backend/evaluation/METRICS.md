# Retrieval Metrics

## Relevance convention

A Chunk is considered relevant when its human relevance grade is greater than
zero. Grade 0 is irrelevant; grades 1, 2, and 3 are weakly relevant, relevant,
and highly relevant.

## Recall@K

\[
Recall@K = \frac{|TopK \cap Relevant|}{|Relevant|}
\]

Each retrieved Chunk ID is counted once, at its first occurrence.

## MRR@K

\[
MRR@K = \begin{cases}
1/r, & \text{if the first relevant result has rank } r \le K \\
0, & \text{otherwise}
\end{cases}
\]

## NDCG@K

Gain is graded:

\[
gain(rel_i) = 2^{rel_i} - 1
\]

\[
DCG@K = \sum_{i=1}^{K} \frac{2^{rel_i}-1}{\log_2(i+1)}
\]

\[
NDCG@K = \frac{DCG@K}{IDCG@K}
\]

IDCG is computed by sorting all known relevance grades in descending order.

## No-answer queries and aggregation

A query with no positive relevance labels receives 0 from each standalone
metric function. Dataset-level retrieval-quality averages exclude such
queries and report their count separately. This keeps answerability / abstention
evaluation separate from ranking quality.

## Example

```python
from backend.evaluation.dataset import load_dataset
from backend.evaluation.metrics import evaluate_dataset

queries = load_dataset()
rankings = {
    "q001": ["101", "102", "103"],
}
result = evaluate_dataset(queries, rankings)
print(result["metrics"])
print(result["by_query_type"])
```
