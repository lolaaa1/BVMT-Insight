"""PoC autonome : recherche hybride (dense + BM25 + RRF) puis reranking Cross-Encoder.

Prérequis : `docker compose up -d` puis `python scripts/ingest.py`.
Usage : python rag_hybrid_poc.py "Quel est le ratio LCR ?" [--societe biat] [--lang fr]
"""
import argparse
import logging

from app.services.rag_engine import HybridRAGEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def show(title: str, hits: list[dict], score_key: str, limit: int = 5) -> None:
    print(f"\n--- {title} ---")
    for rank, hit in enumerate(hits[:limit], start=1):
        excerpt = (hit.get("content") or "")[:110].replace("\n", " ")
        print(
            f"[{rank}] {score_key}={hit.get(score_key, 0):.4f} | {hit['doc_id']} "
            f"p.{hit['page']} | {excerpt}..."
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("--collection")
    parser.add_argument("--societe")
    parser.add_argument("--exercice", type=int)
    parser.add_argument("--lang")
    args = parser.parse_args()
    filters = {"societe": args.societe, "exercice": args.exercice, "lang": args.lang}
    filters = {k: v for k, v in filters.items() if v}

    engine = HybridRAGEngine(collection_name=args.collection)
    trace = engine.search_with_trace(args.query, 5, filters)
    print(f"\nRequête : {args.query}")
    show("AVANT : recherche dense seule", trace["dense"], "score_dense")
    show("BM25 seul", trace["sparse"], "score_sparse")
    show("APRÈS FUSION RRF (k=60)", trace["fused"], "score_rrf")
    show("APRÈS RERANKING CROSS-ENCODER", trace["final"], "score_cross")
    print("\nLatences (ms) :", {k: round(v, 1) for k, v in trace["latencies_ms"].items()})
    tokens = engine.estimate_context_tokens(trace["final"])
    print(f"Budget de contexte envoyé au LLM : ~{tokens} tokens")


if __name__ == "__main__":
    main()
