"""Moteur RAG hybride : dense (Qdrant) + BM25 -> fusion RRF -> reranking Cross-Encoder."""
from __future__ import annotations

import logging
import time
from typing import Any

from rag.config import get_settings
from rag.reranker import CrossEncoderReranker
from rag.retrieval import (
    BM25Index,
    Hit,
    build_qdrant_filter,
    point_to_hit,
    reciprocal_rank_fusion,
    scroll_hits,
)

logger = logging.getLogger("HybridRAGEngine")


class HybridRAGEngine:
    """Pipeline complet ; dépendances lourdes injectables (tests) et chargées à la demande."""

    def __init__(
        self,
        qdrant_host: str | None = None,
        qdrant_port: int | None = None,
        collection_name: str | None = None,
        embedding_model_name: str | None = None,
        reranker_model_name: str | None = None,
        *,
        client: Any = None,
        embedder: Any = None,
        reranker: Any = None,
    ):
        cfg = get_settings()
        self.qdrant_host = qdrant_host or cfg.qdrant_host
        self.qdrant_port = qdrant_port or cfg.qdrant_port
        self.collection_name = collection_name or cfg.collection
        self.embedding_model_name = embedding_model_name or cfg.embedding_model
        self.reranker_model_name = reranker_model_name or cfg.reranker_model
        self._client = client
        self._embedder = embedder
        self._reranker = reranker or CrossEncoderReranker(self.reranker_model_name)
        self.bm25: BM25Index | None = None
        self.latencies: dict[str, float] = {}

    @property
    def client(self) -> Any:
        if self._client is None:
            from qdrant_client import QdrantClient

            self._client = QdrantClient(host=self.qdrant_host, port=self.qdrant_port)
        return self._client

    @property
    def embedder(self) -> Any:
        if self._embedder is None:
            from rag.embeddings import Embedder

            self._embedder = Embedder(self.embedding_model_name)
        return self._embedder

    def _record(self, stage: str, started: float) -> None:
        self.latencies[stage] = (time.perf_counter() - started) * 1000

    def initialize_bm25_index(self, documents: list[Hit] | None = None) -> None:
        """Construit l'index BM25 depuis `documents`, sinon depuis tous les chunks de Qdrant."""
        docs = documents
        if docs is None:
            docs = scroll_hits(self.client, self.collection_name)
        logger.info("Construction de l'index BM25 sur %d chunks", len(docs))
        self.bm25 = BM25Index(docs)

    def dense_search(
        self, query: str, limit: int = 20, filters: dict | None = None
    ) -> list[Hit]:
        started = time.perf_counter()
        vector = self.embedder.encode([query])[0]
        self._record("encode", started)
        started = time.perf_counter()
        points = self.client.search(
            collection_name=self.collection_name,
            query_vector=vector,
            limit=limit,
            query_filter=build_qdrant_filter(**(filters or {})),
            with_payload=True,
        )
        self._record("dense", started)
        return [point_to_hit(p, "score_dense") for p in points]

    def sparse_search(
        self, query: str, limit: int = 20, filters: dict | None = None
    ) -> list[Hit]:
        if self.bm25 is None:
            self.initialize_bm25_index()
        started = time.perf_counter()
        hits = self.bm25.search(query, limit, **(filters or {}))
        self._record("sparse", started)
        return hits

    def reciprocal_rank_fusion(
        self, dense_hits: list[Hit], sparse_hits: list[Hit], k: int = 60, top_n: int = 20
    ) -> list[Hit]:
        started = time.perf_counter()
        fused = reciprocal_rank_fusion([dense_hits, sparse_hits], k=k, top_n=top_n)
        self._record("rrf", started)
        return fused

    def rerank(self, query: str, candidates: list[Hit], top_k: int = 5) -> list[Hit]:
        started = time.perf_counter()
        final = self._reranker.rerank(query, candidates, top_k)
        self._record("rerank", started)
        return final

    def search_with_trace(
        self,
        query: str,
        final_top_k: int = 5,
        filters: dict | None = None,
        candidates: int = 20,
    ) -> dict[str, Any]:
        """Exécute tout le pipeline et conserve chaque étape (avant/après reranking, latences)."""
        self.latencies = {}
        dense = self.dense_search(query, candidates, filters)
        sparse = self.sparse_search(query, candidates, filters)
        fused = self.reciprocal_rank_fusion(dense, sparse, k=60, top_n=candidates)
        final = self.rerank(query, fused, final_top_k)
        return {
            "query": query,
            "dense": dense,
            "sparse": sparse,
            "fused": fused,
            "final": final,
            "latencies_ms": dict(self.latencies),
            "total_ms": sum(self.latencies.values()),
        }

    def search_hybrid_and_rerank(
        self, query: str, final_top_k: int = 5, filters: dict | None = None
    ) -> tuple[list[Hit], list[Hit]]:
        """Retourne (candidats fusionnés avant rerank, Top-k final après rerank)."""
        trace = self.search_with_trace(query, final_top_k, filters)
        return trace["fused"], trace["final"]

    @staticmethod
    def estimate_context_tokens(hits: list[Hit], use_parent: bool = True) -> int:
        """Budget de tokens du contexte envoyé au LLM (approximation : 1 token ~ 4 caractères)."""
        chars = sum(
            len((h.get("parent_content") if use_parent else None) or h.get("content") or "")
            for h in hits
        )
        return round(chars / 4)
