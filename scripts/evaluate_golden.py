"""Évalue le retrieval (dense / BM25 / RRF / reranking) sur le jeu de référence, au niveau page.

Un résultat est correct si son document ET sa page figurent dans `expected_pages`.
  python scripts/evaluate_golden.py                      # pipeline complet (Qdrant + modèles)
  python scripts/evaluate_golden.py --write-fiche        # + écrit docs/fiche_evaluation_ia.md
  python scripts/evaluate_golden.py --offline            # BM25 seul, sans Qdrant ni modèle
Compare deux tailles de chunk : lancer avec --collection bvmt_c128 puis --collection bvmt_c256.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.chunking import build_chunks  # noqa: E402
from rag.config import get_settings  # noqa: E402
from rag.parsing import SUPPORTED_SUFFIXES, load_document, parse_pdf  # noqa: E402
from rag.payload import parse_filename  # noqa: E402
from rag.retrieval import BM25Index  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SLA_MS = {"encode": 30, "dense": 40, "sparse": 15, "rrf": 5, "rerank": 150}
STAGE_LABELS = {
    "encode": "1. Encodage de la requête (Bi-Encoder)",
    "dense": "2. Recherche dense Qdrant (HNSW Top-20)",
    "sparse": "3. Recherche sparse BM25 (Top-20)",
    "rrf": "4. Fusion par rangs RRF",
    "rerank": "5. Reranking Cross-Encoder (Top-5)",
}


def load_golden(path: Path, only_validated: bool = False) -> list[dict]:
    items = json.loads(path.read_text("utf-8"))
    return [i for i in items if i.get("validated")] if only_validated else items


def is_hit(hit: dict, item: dict) -> bool:
    return hit.get("doc_id") == item["expected_doc"] and hit.get("page") in item["expected_pages"]


def first_rank(ranking: list[dict], item: dict, k: int | None = None) -> int | None:
    for rank, hit in enumerate(ranking[:k] if k else ranking, start=1):
        if is_hit(hit, item):
            return rank
    return None


def summarize(ranks: list[int | None]) -> dict[str, float]:
    n = len(ranks) or 1
    return {
        "hit@1": sum(1 for r in ranks if r == 1) / n,
        "hit@5": sum(1 for r in ranks if r is not None and r <= 5) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,
    }


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(pct / 100 * (len(ordered) - 1)))] if ordered else 0.0


def offline_hits(
    raw_dir: Path, child: int, overlap: int, parent: int, ocr: bool = True
) -> list[dict]:
    hits: list[dict] = []
    for path in sorted(p for p in raw_dir.rglob("*") if p.suffix.lower() in SUPPORTED_SUFFIXES):
        societe, exercice = parse_filename(path.stem)
        pages = parse_pdf(path, enable_ocr=ocr) if path.suffix == ".pdf" else load_document(path)
        for chunk in build_chunks(pages, child, overlap, parent):
            hits.append({
                "id": f"{path.stem}:{chunk.chunk_index}", "doc_id": path.stem, "page": chunk.page,
                "content": chunk.text, "parent_content": chunk.parent_text, "lang": chunk.lang,
                "societe": societe, "exercice": exercice, "source": path.name,
            })
    return hits


def run_offline(items: list[dict], args: argparse.Namespace) -> dict:
    cfg = get_settings()
    hits = offline_hits(
        Path(args.raw_dir), cfg.child_words, cfg.child_overlap, cfg.parent_words, not args.no_ocr
    )
    index = BM25Index(hits)
    print(f"{len(hits)} chunks indexés hors ligne (BM25 seul)")
    ranks = [first_rank(index.search(i["question"], 20), i) for i in items]
    return {"modes": {"BM25 seul": summarize(ranks)}, "latencies": {}, "traps": []}


def run_online(items: list[dict], args: argparse.Namespace) -> dict:
    from app.services.rag_engine import HybridRAGEngine

    engine = HybridRAGEngine(collection_name=args.collection)
    engine.initialize_bm25_index()
    engine.rerank("warmup", [{"id": "0", "content": "warmup"}], 1)  # charge le modèle une fois
    ranks: dict[str, list] = {m: [] for m in ("dense", "sparse", "rrf", "rerank")}
    stage_ms: dict[str, list[float]] = {s: [] for s in SLA_MS}
    traps = []
    for item in items:
        trace = engine.search_with_trace(item["question"], 5)
        ranks["dense"].append(first_rank(trace["dense"], item))
        ranks["sparse"].append(first_rank(trace["sparse"], item))
        ranks["rrf"].append(first_rank(trace["fused"], item))
        ranks["rerank"].append(first_rank(trace["final"], item))
        for stage, value in trace["latencies_ms"].items():
            stage_ms[stage].append(value)
        if item.get("trap"):
            traps.append({"item": item, "trace": trace})
    names = {"dense": "Dense seul", "sparse": "BM25 seul", "rrf": "Hybride RRF",
             "rerank": "Hybride + reranker"}
    return {
        "modes": {names[m]: summarize(r) for m, r in ranks.items()},
        "latencies": {s: v for s, v in stage_ms.items() if v},
        "traps": traps,
    }


def metrics_table(modes: dict) -> str:
    rows = ["| Mode | Hit@1 | Hit@5 | MRR |", "| :--- | :-: | :-: | :-: |"]
    for name, m in modes.items():
        rows.append(f"| {name} | {m['hit@1']:.2f} | {m['hit@5']:.2f} | {m['mrr']:.2f} |")
    return "\n".join(rows)


def latency_table(latencies: dict) -> str:
    rows = ["| Étape | Moyenne (ms) | P95 (ms) | Seuil SLA (ms) | Statut |",
            "| :--- | :-: | :-: | :-: | :-: |"]
    for stage, label in STAGE_LABELS.items():
        values = latencies.get(stage)
        if not values:
            continue
        mean, p95 = sum(values) / len(values), percentile(values, 95)
        status = "Validé" if mean < SLA_MS[stage] else "Hors SLA"
        rows.append(f"| {label} | {mean:.1f} | {p95:.1f} | < {SLA_MS[stage]} | {status} |")
    return "\n".join(rows)


def _cell(hit: dict | None, item: dict, score_key: str) -> tuple[str, str]:
    if hit is None:
        return "-", "-"
    mark = "✅ " if is_hit(hit, item) else ""
    return f"{mark}{hit['doc_id']} p.{hit['page']}", f"{hit[score_key]:.3f}"


def before_after_table(trap: dict) -> str:
    trace, item = trap["trace"], trap["item"]
    rows = [
        "| Rang | Chunk (dense seul) | Score cosine | Chunk (après reranker) | Score cross-enc. |",
        "| :-: | :--- | :-: | :--- | :-: |",
    ]
    for rank in range(5):
        dense = trace["dense"][rank] if rank < len(trace["dense"]) else None
        final = trace["final"][rank] if rank < len(trace["final"]) else None
        d_chunk, d_score = _cell(dense, item, "score_dense")
        f_chunk, f_score = _cell(final, item, "score_cross")
        rows.append(f"| {rank + 1} | {d_chunk} | {d_score} | {f_chunk} | {f_score} |")
    return "\n".join(rows)


def write_fiche(path: Path, result: dict, n_items: int, n_validated: int) -> None:
    cfg = get_settings()
    trap = result["traps"][0] if result["traps"] else None
    parts = [
        "# Fiche d'Évaluation MLOps & Benchmark RAG\n",
        "## 1. Identité de l'évaluation\n",
        "- **Projet :** BVMT-Insight",
        "- **Équipe :** Wissal Ait Brahim (retrieval), Nour Al Amal Torkhani (MLOps/backend), "
        "Tayssir Amira (frontend)",
        f"- **Bi-Encoder :** `{cfg.embedding_model}`",
        f"- **Cross-Encoder :** `{cfg.reranker_model}`",
        "- **LLM juge (Ragas) :** non configuré, métriques Ragas non mesurées\n",
        "## 2. Impact du reranker sur une question piège\n",
    ]
    if trap:
        parts += [f"**Question :** « {trap['item']['question']} » (page attendue : "
                  f"{trap['item']['expected_pages']})\n", before_after_table(trap), ""]
    parts += [
        f"## 3. Métriques de retrieval ({n_items} questions, {n_validated} validées humainement)\n",
        metrics_table(result["modes"]),
        "\nRagas (Faithfulness, Answer Relevance, Context Recall) : **non mesuré**, "
        "nécessite un LLM générateur et un LLM juge.\n",
        "## 4. Budget de latence (hors LLM)\n",
        latency_table(result["latencies"]),
        "\nLe TTFT du LLM n'est pas mesuré (aucun LLM branché).\n",
        "## 5. Analyse des échecs et décisions\n",
        "À rédiger par l'équipe à partir des tableaux ci-dessus.\n",
    ]
    path.write_text("\n".join(parts), encoding="utf-8")
    print(f"Fiche écrite : {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--golden", default=str(ROOT / "data" / "benchmark_golden.json"))
    parser.add_argument("--raw-dir", default=str(ROOT / "data" / "raw"))
    parser.add_argument("--collection")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--no-ocr", action="store_true", help="hors ligne : sans repli OCR")
    parser.add_argument("--only-validated", action="store_true")
    parser.add_argument("--write-fiche", action="store_true")
    args = parser.parse_args()

    items = load_golden(Path(args.golden), args.only_validated)
    all_items = load_golden(Path(args.golden))
    validated = sum(1 for i in all_items if i.get("validated"))
    print(f"{len(items)} questions évaluées ({validated}/{len(all_items)} validées humainement)")
    result = run_offline(items, args) if args.offline else run_online(items, args)
    print("\n" + metrics_table(result["modes"]))
    if result["latencies"]:
        print("\n" + latency_table(result["latencies"]))
    if args.write_fiche and not args.offline:
        write_fiche(ROOT / "docs" / "fiche_evaluation_ia.md", result, len(items), validated)


if __name__ == "__main__":
    main()
