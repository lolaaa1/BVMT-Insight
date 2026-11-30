import pytest

pytest.importorskip("rank_bm25")

from app.services.rag_engine import HybridRAGEngine  # noqa: E402


class FakePoint:
    def __init__(self, point_id, score, payload):
        self.id, self.score, self.payload = point_id, score, payload


class FakeClient:
    def __init__(self, points):
        self.points, self.calls = points, []

    def search(self, **kwargs):
        self.calls.append(kwargs)
        return self.points[: kwargs["limit"]]

    def scroll(self, **kwargs):
        return self.points, None


class FakeEmbedder:
    def encode(self, texts):
        return [[0.1, 0.2] for _ in texts]


class FakeReranker:
    def rerank(self, query, candidates, top_k=5):
        ranked = [{**c, "score_cross": float(len(c["content"]))} for c in candidates]
        return sorted(ranked, key=lambda h: h["score_cross"], reverse=True)[:top_k]


def make_points():
    texts = [
        "ratio LCR de 547,5% à fin 2023",
        "coefficient d'exploitation de 40,4%",
        "effectif de 2 130 personnes au 31/12/2023",
    ]
    return [
        FakePoint(f"p{i}", 0.9 - i * 0.1, {"doc_id": "d", "page": i + 1, "content": t,
                                           "parent_content": t + " (contexte)"})
        for i, t in enumerate(texts)
    ]


def make_engine():
    return HybridRAGEngine(
        collection_name="test",
        client=FakeClient(make_points()),
        embedder=FakeEmbedder(),
        reranker=FakeReranker(),
    )


def test_pipeline_returns_fused_candidates_and_final_top_k():
    fused, final = make_engine().search_hybrid_and_rerank("ratio LCR", final_top_k=2)
    assert len(final) == 2
    assert {h["id"] for h in final} <= {h["id"] for h in fused}
    assert all("score_cross" in h for h in final)


def test_trace_exposes_every_stage_and_latencies():
    trace = make_engine().search_with_trace("ratio LCR 547,5%", final_top_k=3)
    assert set(trace) >= {"dense", "sparse", "fused", "final", "latencies_ms", "total_ms"}
    assert set(trace["latencies_ms"]) == {"encode", "dense", "sparse", "rrf", "rerank"}
    assert trace["sparse"][0]["page"] == 1  # BM25 retrouve le chiffre exact
    assert trace["total_ms"] == pytest.approx(sum(trace["latencies_ms"].values()))


def test_filters_are_sent_to_qdrant():
    pytest.importorskip("qdrant_client")
    engine = make_engine()
    engine.dense_search("ratio LCR", filters={"societe": "biat", "exercice": 2023})
    assert engine.client.calls[0]["query_filter"] is not None


def test_no_filter_sends_none():
    engine = make_engine()
    engine.dense_search("ratio LCR")
    assert engine.client.calls[0]["query_filter"] is None


def test_context_token_budget_uses_parent_text():
    hits = [{"content": "a" * 40, "parent_content": "b" * 400}]
    assert HybridRAGEngine.estimate_context_tokens(hits) == 100
    assert HybridRAGEngine.estimate_context_tokens(hits, use_parent=False) == 10
