"""Briques du retrieval hybride : tokenisation FR/AR, index BM25, filtres et fusion RRF."""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from typing import Any

Hit = dict[str, Any]

HIT_FIELDS = (
    "doc_id",
    "source",
    "page",
    "category",
    "content",
    "parent_content",
    "societe",
    "exercice",
    "lang",
    "chunk_type",
)
_TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]+")
_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_ALEF = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا"})


def normalize_text(text: str) -> str:
    """NFKC, minuscules, chiffres arabes -> latins, sans tatweel, accents ni diacritiques."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("’", "'").replace("\u0640", "")
    text = text.translate(_ARABIC_DIGITS).translate(_ALEF)
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def bm25_tokenize(text: str) -> list[str]:
    """Mots (FR/AR) et nombres entiers conservés ('10,5', '1.815.425,256'), unités séparées."""
    return [t for t in _TOKEN_RE.findall(normalize_text(text)) if len(t) > 1 or t.isdigit()]


def point_to_hit(point: Any, score_key: str | None = None) -> Hit:
    """Convertit un point Qdrant en dict de travail ; l'id du point identifie le CHUNK."""
    payload = point.payload or {}
    hit: Hit = {"id": str(point.id)}
    for name in HIT_FIELDS:
        hit[name] = payload.get(name)
    hit["content"] = hit["content"] or ""
    if score_key is not None:
        hit[score_key] = float(point.score)
    return hit


def scroll_hits(client: Any, collection: str, batch_size: int = 256) -> list[Hit]:
    """Charge tous les chunks d'une collection (pour construire l'index BM25)."""
    hits: list[Hit] = []
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection,
            limit=batch_size,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        hits.extend(point_to_hit(p) for p in points)
        if offset is None:
            return hits


def matches_filters(
    hit: Hit,
    societe: str | None = None,
    exercice: int | None = None,
    lang: str | None = None,
    category: str | None = None,
) -> bool:
    if societe and str(hit.get("societe") or "").lower() != societe.lower():
        return False
    if exercice is not None and hit.get("exercice") != int(exercice):
        return False
    if lang and hit.get("lang") != lang:
        return False
    return not (category and hit.get("category") != category)


def build_qdrant_filter(
    societe: str | None = None,
    exercice: int | None = None,
    lang: str | None = None,
    category: str | None = None,
) -> Any:
    if not (societe or exercice is not None or lang or category):
        return None
    from qdrant_client.http import models as qm

    conditions = []
    if societe:
        conditions.append(
            qm.FieldCondition(key="societe", match=qm.MatchValue(value=societe.lower()))
        )
    if exercice is not None:
        conditions.append(
            qm.FieldCondition(key="exercice", match=qm.MatchValue(value=int(exercice)))
        )
    if lang:
        conditions.append(qm.FieldCondition(key="lang", match=qm.MatchValue(value=lang)))
    if category:
        conditions.append(
            qm.FieldCondition(key="category", match=qm.MatchValue(value=category))
        )
    return qm.Filter(must=conditions)


class BM25Index:
    """Index lexical BM25Okapi (rank-bm25) sur le texte des chunks, filtrable."""

    def __init__(self, hits: list[Hit]):
        self.hits = hits
        self._bm25 = None
        if hits:
            from rank_bm25 import BM25Okapi

            self._bm25 = BM25Okapi([bm25_tokenize(h["content"]) for h in hits])

    def search(self, query: str, limit: int = 20, **filters: Any) -> list[Hit]:
        tokens = bm25_tokenize(query)
        if self._bm25 is None or not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        results: list[Hit] = []
        for index in order:
            if scores[index] <= 0:
                break
            hit = self.hits[index]
            if not matches_filters(hit, **filters):
                continue
            results.append({**hit, "score_sparse": float(scores[index])})
            if len(results) >= limit:
                break
        return results


def reciprocal_rank_fusion(
    rankings: Iterable[list[Hit]], k: int = 60, top_n: int = 20
) -> list[Hit]:
    """RRF : score(d) = somme sur les listes de 1 / (k + rang). La clé est l'id du CHUNK."""
    scores: dict[str, float] = {}
    merged: dict[str, Hit] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            key = str(hit["id"])
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            if key not in merged:
                merged[key] = dict(hit)
            else:
                merged[key].update({n: v for n, v in hit.items() if n.startswith("score_")})
    ordered = sorted(scores, key=lambda key: scores[key], reverse=True)[:top_n]
    return [{**merged[key], "score_rrf": scores[key]} for key in ordered]
