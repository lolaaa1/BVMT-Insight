"""Benchmark de 2 tailles de chunking sur ~10 questions (livrable asynchrone Séance 3).

Prérequis : avoir ingéré le corpus deux fois dans deux collections :
    python scripts/ingest.py --child-words 128 --collection bvmt_c128 --recreate
    python scripts/ingest.py --child-words 256 --overlap 32 --collection bvmt_c256 --recreate
Puis :
    python scripts/benchmark_chunking.py --collections bvmt_c128 bvmt_c256

Format de data/eval/questions.jsonl (une ligne par question) :
    {"question": "...", "expected_doc": "stb_2023", "expected_page": 45}
Métriques : Hit@5 (bon doc + bonne page dans le top-5) et MRR.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.config import get_settings  # noqa: E402
from rag.embeddings import Embedder  # noqa: E402
from scripts.search_test import search  # noqa: E402


def evaluate(collection: str, questions: list[dict], embedder: Embedder, top_k: int = 5):
    hits, rr = 0, 0.0
    for q in questions:
        results = search(q["question"], top_k, collection, None, embedder)
        for rank, r in enumerate(results, start=1):
            pl = r.payload or {}
            if pl.get("doc_id") == q["expected_doc"] and pl.get("page") == q["expected_page"]:
                hits += 1
                rr += 1 / rank
                break
    n = len(questions)
    return hits / n, rr / n


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--collections", nargs=2, required=True)
    p.add_argument("--questions", default="data/eval/questions.jsonl")
    a = p.parse_args()

    lines = Path(a.questions).read_text("utf-8").splitlines()
    questions = [json.loads(line) for line in lines if line.strip()]
    embedder = Embedder(get_settings().embedding_model)
    print("| Collection | Hit@5 | MRR |\n|---|---|---|")
    for name in a.collections:
        hit, mrr = evaluate(name, questions, embedder)
        print(f"| {name} | {hit:.2f} | {mrr:.2f} |")


if __name__ == "__main__":
    main()
