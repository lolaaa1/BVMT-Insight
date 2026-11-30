"""Démo avant/après reranking sur les questions pièges du jeu de référence.

Une question piège contient un sigle ou un chiffre exact (LCR, CDL, 1.815.425,256...) :
la recherche dense seule la rate souvent, BM25 + reranker la rétablissent.
Usage : python scripts/demo_rerank.py [--limit 3]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.rag_engine import HybridRAGEngine  # noqa: E402
from scripts.evaluate_golden import first_rank, is_hit, load_golden  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def show(title: str, hits: list[dict], item: dict, score_key: str) -> None:
    print(f"  {title}")
    for rank, hit in enumerate(hits[:5], start=1):
        mark = "✅" if is_hit(hit, item) else "  "
        print(f"   {mark} [{rank}] {hit['doc_id']} p.{hit['page']} {score_key}="
              f"{hit.get(score_key, 0):.3f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--golden", default=str(ROOT / "data" / "benchmark_golden.json"))
    parser.add_argument("--collection")
    parser.add_argument("--limit", type=int, default=3)
    args = parser.parse_args()

    traps = [i for i in load_golden(Path(args.golden)) if i.get("trap")][: args.limit]
    engine = HybridRAGEngine(collection_name=args.collection)
    for item in traps:
        trace = engine.search_with_trace(item["question"], 5)
        print(f"\n=== {item['id']} : {item['question']}")
        print(f"    pages attendues : {item['expected_pages']}")
        show("AVANT (dense seul)", trace["dense"], item, "score_dense")
        show("APRÈS (hybride + reranker)", trace["final"], item, "score_cross")
        print(f"  rang correct : dense={first_rank(trace['dense'], item)} -> "
              f"final={first_rank(trace['final'], item)}")


if __name__ == "__main__":
    main()
