"""Recherche sémantique Top-k avec filtres optionnels (démo H3).

Usage :
    python scripts/search_test.py --query "Quelle est la rentabilité opérationnelle en 2023 ?"
    python scripts/search_test.py --query "endettement net" --societe stb --exercice 2023 --top-k 5
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qdrant_client import QdrantClient  # noqa: E402
from qdrant_client.http import models as qm  # noqa: E402

from rag.config import get_settings  # noqa: E402
from rag.embeddings import Embedder  # noqa: E402


def build_filter(societe: str | None, exercice: int | None, category: str | None):
    must = []
    if societe:
        must.append(qm.FieldCondition(key="societe", match=qm.MatchValue(value=societe.lower())))
    if exercice:
        must.append(qm.FieldCondition(key="exercice", match=qm.MatchValue(value=exercice)))
    if category:
        must.append(qm.FieldCondition(key="category", match=qm.MatchValue(value=category)))
    return qm.Filter(must=must) if must else None


def search(query: str, top_k: int, collection: str, flt, embedder: Embedder | None = None):
    cfg = get_settings()
    embedder = embedder or Embedder(cfg.embedding_model)
    client = QdrantClient(host=cfg.qdrant_host, port=cfg.qdrant_port)
    vector = embedder.encode([query])[0]
    return client.search(
        collection_name=collection, query_vector=vector, limit=top_k, query_filter=flt
    )


def main() -> None:
    cfg = get_settings()
    p = argparse.ArgumentParser()
    p.add_argument("--query", required=True)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--collection", default=cfg.collection)
    p.add_argument("--societe")
    p.add_argument("--exercice", type=int)
    p.add_argument("--category")
    a = p.parse_args()

    flt = build_filter(a.societe, a.exercice, a.category)
    results = search(a.query, a.top_k, a.collection, flt)
    print("=" * 80)
    print(f"TOP-{a.top_k} | collection={a.collection} | question : {a.query}")
    print("=" * 80)
    for rank, hit in enumerate(results, start=1):
        pl = hit.payload or {}
        print(f"\n[{rank}] score={hit.score:.4f} | {pl.get('source')} p.{pl.get('page')} "
              f"| {pl.get('societe')} {pl.get('exercice')} | {pl.get('chunk_type')}")
        print((pl.get("content") or "")[:250].replace("\n", " ") + "...")


if __name__ == "__main__":
    main()
