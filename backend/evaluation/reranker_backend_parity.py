import argparse
import inspect
import json
import statistics
import sys
import time

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

parser = argparse.ArgumentParser()
parser.add_argument("mode", choices=["reference", "openvino"])
parser.add_argument("--file", required=True)
args = parser.parse_args()

path = Path(args.file)
path.parent.mkdir(parents=True, exist_ok=True)

if args.mode == "reference":

    from backend.app.reranker.client import get_reranker_client
    from backend.evaluation.scale_benchmark import build_synthetic_texts

    client = get_reranker_client()
    model = client.model
    tokenizer = model.tokenizer

    max_length = client.max_length

    query_max_length = getattr(
        model, "query_max_length", None
    )

    if query_max_length is None:
        query_max_length = max_length * 3 // 4

    method = inspect.unwrap(model.compute_score_single_gpu)

    prepare = method.__globals__["prepare_for_model_compat"]

    documents = build_synthetic_texts(15, 20261216)

    report = {
        "max_length": max_length,
        "query_max_length": query_max_length,
        "batch_size": client.batch_size,
        "cases": [],
    }

    for query in [
        "FastAPI SQLAlchemy authentication",
        "BGE Reranker document relevance ranking",
    ]:

        pairs = [[query, doc] for doc in documents]

        encoded = []

        for q, d in pairs:

            q_ids = tokenizer(
                q,
                add_special_tokens=False,
                max_length=query_max_length,
                truncation=True,
            )["input_ids"]

            d_ids = tokenizer(
                d,
                add_special_tokens=False,
                max_length=max_length,
                truncation=True,
            )["input_ids"]

            item = prepare(
                tokenizer,
                q_ids,
                d_ids,
                truncation="only_second",
                max_length=max_length,
                padding=False,
            )

            encoded.append(item["input_ids"])

        client.compute_scores(query, documents)

        timings = []

        for _ in range(2):
            start = time.perf_counter()
            scores = client.compute_scores(query, documents)
            timings.append((time.perf_counter() - start) * 1000)

        report["cases"].append({
            "pairs": pairs,
            "encoded": encoded,
            "scores": scores,
            "timings_ms": timings,
        })

        print(query, statistics.mean(timings), "ms")

    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("Reference saved:", path)

else:

    from backend.app.reranker.openvino_backend import OpenVINOReranker

    report = json.loads(path.read_text(encoding="utf-8"))

    start = time.perf_counter()

    model = OpenVINOReranker(
        ROOT / "models/openvino/bge-reranker-v2-m3-fp32",
        device="GPU",
    )

    initialization_ms = (time.perf_counter() - start) * 1000

    comparisons = []

    for batch_size in [4, 15]:

        for case in report["cases"]:

            pairs = case["pairs"]

            kwargs = {
                "batch_size": batch_size,
                "max_length": report["max_length"],
                "query_max_length": report["query_max_length"],
            }

            encoded = model.encode_pairs(
                pairs,
                max_length=report["max_length"],
                query_max_length=report["query_max_length"],
            )

            if encoded != case["encoded"]:
                for i, (a, b) in enumerate(
                    zip(encoded, case["encoded"])
                ):
                    if a != b:
                        print("Token mismatch at candidate:", i)
                        print("OpenVINO:", a)
                        print("PyTorch:", b)
                        break

                raise RuntimeError("Tokenizer parity failed")

            model.compute_score(pairs, **kwargs)

            timings = []

            for _ in range(2):

                start = time.perf_counter()

                scores = model.compute_score(pairs, **kwargs)

                timings.append(
                    (time.perf_counter() - start) * 1000
                )

            reference = case["scores"]

            old_rank = sorted(
                range(len(reference)),
                key=lambda i: reference[i],
                reverse=True,
            )

            new_rank = sorted(
                range(len(scores)),
                key=lambda i: scores[i],
                reverse=True,
            )

            result = {
                "query": pairs[0][0],
                "batch_size": batch_size,
                "tokenizer_same": True,
                "pytorch_mean_ms": statistics.mean(
                    case["timings_ms"]
                ),
                "openvino_mean_ms": statistics.mean(timings),
                "ranking_same": old_rank == new_rank,
                "top1_same": old_rank[0] == new_rank[0],
                "top5_overlap": len(
                    set(old_rank[:5]) & set(new_rank[:5])
                ) / 5,
                "max_score_error": max(
                    abs(a - b)
                    for a, b in zip(reference, scores)
                ),
            }

            result["speedup"] = (
                result["pytorch_mean_ms"]
                / result["openvino_mean_ms"]
            )

            comparisons.append(result)
            print(json.dumps(result, indent=2))

    output = {
        "device": "GPU",
        "initialization_ms": initialization_ms,
        "comparisons": comparisons,
    }

    result_path = path.with_name(
        path.stem + "_openvino_gpu.json"
    )

    result_path.write_text(
        json.dumps(output, indent=2),
        encoding="utf-8",
    )

    print("Report:", result_path)

