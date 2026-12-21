import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import json
from backend.evaluation.dataset import DEFAULT_DATASET_PATH

dataset = DEFAULT_DATASET_PATH
review = ROOT / "backend/evaluation/results/annotation_review_user_1.txt"

print("=== PROJECT ROOT ===")
print(ROOT)

print("\n=== ORIGINAL DATASET ===")
print("Path:", dataset)

records = [
    json.loads(line)
    for line in dataset.read_text(encoding="utf-8-sig").splitlines()
    if line.strip()
]

for item in records:
    print(item["query_id"], ascii(item["query"]))

print("\n=== REVIEW FILE ===")

for line in review.read_text(encoding="utf-8-sig").splitlines():
    if line.startswith("Query:"):
        print(ascii(line))

print("\nENCODING DIAGNOSTIC COMPLETE")