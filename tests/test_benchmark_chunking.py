import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import benchmark_chunking


def test_load_questions_requires_ten_document_targets(tmp_path: Path):
    path = tmp_path / "questions.jsonl"
    path.write_text(
        "\n".join(
            json.dumps({"question": f"Question {i}", "expected_doc": f"doc_{i}"})
            for i in range(10)
        ),
        encoding="utf-8",
    )

    assert len(benchmark_chunking.load_questions(path)) == 10

    path.write_text('{"question": "Question", "expected_doc": "doc"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="10 questions sont requises"):
        benchmark_chunking.load_questions(path)


def test_evaluate_uses_document_target_and_rank(monkeypatch):
    questions = [
        {"question": f"Question {i}", "expected_doc": f"doc_{i}"}
        for i in range(10)
    ]

    def fake_search(question, top_k, collection, flt, embedder):
        target = int(question.rsplit(" ", 1)[1])
        return [
            SimpleNamespace(payload={"doc_id": "other"}),
            SimpleNamespace(payload={"doc_id": f"doc_{target}"}),
        ]

    monkeypatch.setattr(benchmark_chunking, "search", fake_search)

    hit, mrr = benchmark_chunking.evaluate("collection", questions, object())

    assert hit == 1
    assert mrr == 0.5
