import pytest

from rag.reranker import CrossEncoderReranker


class FakeModel:
    def predict(self, pairs):
        return [float(len(text)) for _, text in pairs]


def test_rerank_sorts_by_cross_score_and_truncates():
    reranker = CrossEncoderReranker("fake", model=FakeModel())
    candidates = [{"id": "a", "content": "x"}, {"id": "b", "content": "xxx"},
                  {"id": "c", "content": "xx"}]
    result = reranker.rerank("q", candidates, top_k=2)
    assert [h["id"] for h in result] == ["b", "c"]
    assert result[0]["score_cross"] == pytest.approx(3.0)


def test_rerank_empty_candidates():
    assert CrossEncoderReranker("fake", model=FakeModel()).rerank("q", []) == []
