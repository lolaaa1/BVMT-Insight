"""Reranking Cross-Encoder (modèle chargé à la première utilisation)."""
from __future__ import annotations

from typing import Any

from rag.retrieval import Hit


class CrossEncoderReranker:
    def __init__(self, model_name: str, model: Any = None):
        self.model_name = model_name
        self._model = model

    @property
    def model(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, query: str, candidates: list[Hit], top_k: int = 5) -> list[Hit]:
        if not candidates:
            return []
        scores = self.model.predict([[query, c["content"]] for c in candidates])
        scored = [{**c, "score_cross": float(s)} for c, s in zip(candidates, scores, strict=True)]
        scored.sort(key=lambda hit: hit["score_cross"], reverse=True)
        return scored[:top_k]
