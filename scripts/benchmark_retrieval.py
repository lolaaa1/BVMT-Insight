"""Benchmark retrieval réel pour les collections Qdrant BVMT-Insight."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Iterable

os.environ.setdefault("QDRANT_DISABLE_GRPC", "1")
os.environ.setdefault("QDRANT_REST_PORT", "6333")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qdrant_client import QdrantClient  # noqa: E402

try:
    from rank_bm25 import BM25Okapi
except ImportError:
    BM25Okapi = None

from rag.config import get_settings  # noqa: E402
from rag.embeddings import Embedder  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUESTIONS = ROOT / "data" / "eval" / "questions.jsonl"
DEFAULT_DOC = ROOT / "docs" / "benchmark_chunking.md"
ARABIC_RE = re.compile(r"[\u0600-\u06ff]")
TOKEN_RE = re.compile(r"[0-9A-Za-zÀ-ÿ\u0600-\u06ff]+")


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text.lower())
    text = text.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    text = text.translate(str.maketrans("أإآٱ", "aaaa"))
    return text


def bm25_tokenize(text: str) -> list[str]:
    normalized = normalize_text(text)
    return [token for token in TOKEN_RE.findall(normalized) if len(token) > 1]


def load_questions(path: Path) -> list[dict]:
    questions = []
    for line_number, line in enumerate(path.read_text("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        item = json.loads(line)
        if "query" not in item or "relevant_doc_ids" not in item:
            raise ValueError(f"Ligne {line_number}: query et relevant_doc_ids sont requis")
        questions.append(item)
    if not questions:
        raise ValueError(f"Aucune question dans {path}")
    return questions


def scroll_all(client: QdrantClient, collection: str) -> list:
    points = []
    offset = None
    while True:
        batch, offset = client.scroll(
            collection_name=collection,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        points.extend(batch)
        if offset is None:
            break
    return points


def candidate_id(point) -> str:
    payload = point.payload or {}
    return str(payload.get("doc_id") or payload.get("source") or point.id)


def candidate_text(point) -> str:
    payload = point.payload or {}
    content = payload.get("content") or payload.get("parent_content") or ""
    return str(content)


def dense_search(
    client: QdrantClient,
    collection: str,
    embedder: Embedder,
    query: str,
    limit: int,
) -> list:
    vector = embedder.encode([query])[0]
    return client.search(
        collection_name=collection,
        query_vector=vector,
        limit=limit,
        with_payload=True,
    )


def sparse_search(bm25: "BM25Okapi", points: list, query: str, limit: int) -> list:
    scores = bm25.get_scores(bm25_tokenize(query))
    ranked = sorted(
        zip(scores, points, strict=True),
        key=lambda pair: pair[0],
        reverse=True,
    )
    return deduplicate_ranking(
        [point for score, point in ranked[:limit] if score > 0],
        limit,
    )


def deduplicate_ranking(ranking: list, limit: int = 20) -> list:
    unique = []
    seen = set()
    for point in ranking:
        key = candidate_id(point)
        if key not in seen:
            seen.add(key)
            unique.append(point)
        if len(unique) >= limit:
            break
    return unique


def rrf(rankings: Iterable[list], k: int = 60, limit: int = 20) -> list:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, point in enumerate(ranking, start=1):
            key = candidate_id(point)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)

    unique = {candidate_id(point): point for ranking in rankings for point in ranking}
    return [
        unique[key]
        for key, _ in sorted(scores.items(), key=lambda item: item[1], reverse=True)[:limit]
    ]


def rerank(query: str, candidates: list, model_name: str) -> tuple[list, str | None]:
    if not candidates:
        return [], None
    try:
        from sentence_transformers import CrossEncoder

        model = CrossEncoder(model_name)
        pairs = [[query, candidate_text(point)] for point in candidates]
        scores = model.predict(pairs)
        ranked = sorted(
            zip(scores, candidates, strict=True),
            key=lambda pair: float(pair[0]),
            reverse=True,
        )
        return [point for _, point in ranked[:5]], None
    except Exception as exc:
        return candidates[:5], f"{type(exc).__name__}: {exc}"


def percentile(values: list[float], percentile_value: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, math.ceil(percentile_value * len(ordered)) - 1)
    return ordered[index]


def metric_row(ranking: list, relevant_ids: set[str]) -> tuple[int, int, float, float]:
    ranked_ids = []
    for point in deduplicate_ranking(ranking, limit=5):
        candidate = candidate_id(point)
        if candidate not in ranked_ids:
            ranked_ids.append(candidate)
    hit1 = int(bool(set(ranked_ids[:1]) & relevant_ids))
    hit5 = int(bool(set(ranked_ids) & relevant_ids))
    reciprocal_rank = 0.0
    gains = []
    for rank, candidate in enumerate(ranked_ids, start=1):
        gain = 1 if candidate in relevant_ids else 0
        gains.append(gain)
        if gain and reciprocal_rank == 0.0:
            reciprocal_rank = 1.0 / rank

    ideal_gains = [1] * min(1, len(relevant_ids))
    dcg = sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains, start=1))
    idcg = sum(gain / math.log2(rank + 1) for rank, gain in enumerate(ideal_gains, start=1))
    ndcg = dcg / idcg if idcg else 0.0
    return hit1, hit5, reciprocal_rank, ndcg


def average_metrics(
    rankings: list[list],
    questions: list[dict],
) -> dict[str, float]:
    totals = [0.0, 0.0, 0.0, 0.0]
    for ranking, question in zip(rankings, questions, strict=True):
        relevant = set(question["relevant_doc_ids"])
        values = metric_row(ranking, relevant)
        for index, value in enumerate(values):
            totals[index] += value
    count = len(rankings)
    return {
        "Hit@1": totals[0] / count,
        "Hit@5": totals[1] / count,
        "MRR@5": totals[2] / count,
        "NDCG@5": totals[3] / count,
    }


def evaluate_collection(
    collection: str,
    questions: list[dict],
    embedder: Embedder,
    cfg,
) -> dict[str, dict[str, float | str]]:
    client = QdrantClient(host=cfg.qdrant_host, port=cfg.qdrant_port, prefer_grpc=False)
    if not client.collection_exists(collection):
        return {}

    points = scroll_all(client, collection)
    if not points:
        return {"Dense": {"status": "no_points"}}

    bm25_available = BM25Okapi is not None
    bm25 = (
        BM25Okapi([bm25_tokenize(candidate_text(point)) for point in points])
        if bm25_available
        else None
    )
    rows: dict[str, dict[str, float | str]] = {}

    for mode in ("Dense", "Sparse", "Hybrid RRF", "Hybrid Reranker"):
        rankings = []
        latencies = []
        reranker_error = None
        for question in questions:
            start = time.perf_counter()
            query = question["query"]
            if mode == "Dense":
                ranking = dense_search(client, collection, embedder, query, 20)
            elif mode == "Sparse":
                if bm25 is None:
                    ranking = []
                else:
                    ranking = sparse_search(bm25, points, query, 20)
            else:
                dense = dense_search(client, collection, embedder, query, 20)
                sparse = sparse_search(bm25, points, query, 20) if bm25 is not None else []
                ranking = rrf([dense, sparse], k=60, limit=20)
                if mode == "Hybrid Reranker":
                    ranking, reranker_error = rerank(query, ranking, cfg.reranker_model)
            if mode != "Sparse":
                ranking = deduplicate_ranking(ranking, limit=20)
            latencies.append((time.perf_counter() - start) * 1000)
            rankings.append(ranking)

        if mode == "Sparse" and bm25 is None:
            rows[mode] = {"status": "dependency_missing"}
            continue
        if mode == "Hybrid Reranker" and reranker_error:
            rows[mode] = {"status": "reranker_unavailable", "error": reranker_error}
            continue

        metrics = average_metrics(rankings, questions)
        rows[mode] = {
            **metrics,
            "latency_avg_ms": sum(latencies) / len(latencies),
            "latency_p95_ms": percentile(latencies, 0.95),
        }
    client.close()
    return rows


def format_results(results: dict) -> str:
    lines = [
        "| Collection | Mode | Hit@1 | Hit@5 | MRR@5 | NDCG@5 | Latence moy. ms | P95 ms | État |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for collection, modes in results.items():
        for mode, values in modes.items():
            if "status" in values:
                status = values["status"]
                if "error" in values:
                    status = f"{status}: {values['error']}"
                lines.append(
                    f"| {collection} | {mode} | - | - | - | - | - | - | {status} |"
                )
            else:
                lines.append(
                    f"| {collection} | {mode} "
                    f"| {values['Hit@1']:.4f} "
                    f"| {values['Hit@5']:.4f} "
                    f"| {values['MRR@5']:.4f} "
                    f"| {values['NDCG@5']:.4f} "
                    f"| {values['latency_avg_ms']:.2f} "
                    f"| {values['latency_p95_ms']:.2f} "
                    f"| Mesuré |"
                )
    return "\n".join(lines)


def export_markdown(path: Path, table: str, questions_count: int, results: dict) -> None:
    collections = ", ".join(results)
    content = f"""# Benchmark retrieval

**Objectif :** comparer dense, sparse/BM25, RRF et reranker sur les questions réellement évaluées.

**Corpus évalué :** {collections}

**Nombre de questions mesurées :** {questions_count}

Ces résultats proviennent d'exécutions réelles.
Les cellules « indisponible » ne représentent aucun chiffre estimé.

## Résultats mesurés

{table}

## Interprétation

Ne comparer que les configurations présentes dans cette table.
Un mode marqué indisponible n'a pas été mesuré.
"""
    path.write_text(content, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark retrieval réel BVMT-Insight")
    parser.add_argument(
        "--collections",
        nargs="+",
        default=["bvmt_chunks"],
        help="Collections Qdrant à évaluer",
    )
    parser.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    parser.add_argument("--output", default=str(DEFAULT_DOC))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    questions = load_questions(Path(args.questions))
    cfg = get_settings()
    embedder = Embedder(cfg.embedding_model)
    results = {}
    for collection in args.collections:
        results[collection] = evaluate_collection(collection, questions, embedder, cfg)

    table = format_results(results)
    print(table)
    export_markdown(Path(args.output), table, len(questions), results)
    print(f"\nRésultats exportés dans {args.output}")


if __name__ == "__main__":
    main()
