import json
from pathlib import Path

from scripts.evaluate_golden import first_rank, is_hit, summarize

GOLDEN = Path(__file__).resolve().parents[1] / "data" / "benchmark_golden.json"


def test_golden_file_is_well_formed_and_big_enough():
    items = json.loads(GOLDEN.read_text("utf-8"))
    assert len(items) >= 15
    ids = [i["id"] for i in items]
    assert len(ids) == len(set(ids))
    for item in items:
        for key in ("question", "ground_truth", "answer_snippet", "expected_doc", "lang"):
            assert item[key]
        assert item["expected_pages"] and all(isinstance(p, int) for p in item["expected_pages"])
        assert item["lang"] in {"fr", "ar"}


def test_hit_is_page_level_and_doc_level():
    item = {"expected_doc": "d", "expected_pages": [8, 9]}
    assert is_hit({"doc_id": "d", "page": 8}, item)
    assert not is_hit({"doc_id": "d", "page": 10}, item)
    assert not is_hit({"doc_id": "other", "page": 8}, item)


def test_first_rank_and_summary():
    item = {"expected_doc": "d", "expected_pages": [3]}
    ranking = [{"doc_id": "d", "page": 1}, {"doc_id": "d", "page": 3}]
    assert first_rank(ranking, item) == 2
    assert first_rank(ranking, item, k=1) is None
    stats = summarize([1, 2, None])
    assert stats["hit@1"] == 1 / 3 and stats["hit@5"] == 2 / 3
    assert abs(stats["mrr"] - 0.5) < 1e-9
