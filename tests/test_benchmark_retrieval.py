from scripts.benchmark_retrieval import metric_row


class FakePoint:
    def __init__(self, doc_id: str):
        self.payload = {"doc_id": doc_id}
        self.id = doc_id


def test_metric_row_is_bounded_and_uses_relevant_document():
    ranking = [FakePoint("rapport_annuel_2023"), FakePoint("autre")]

    hit1, hit5, mrr, ndcg = metric_row(ranking, {"rapport_annuel_2023"})

    assert hit1 == 1
    assert hit5 == 1
    assert mrr == 1.0
    assert ndcg == 1.0
