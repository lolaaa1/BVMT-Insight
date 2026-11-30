import pytest

from rag.retrieval import (
    BM25Index,
    bm25_tokenize,
    matches_filters,
    normalize_text,
    reciprocal_rank_fusion,
)


def hit(chunk_id: str, content: str = "", **extra) -> dict:
    return {"id": chunk_id, "doc_id": "doc", "page": 1, "content": content, **extra}


def test_normalize_folds_accents_arabic_digits_and_diacritics():
    assert normalize_text("Résultat Net") == "resultat net"
    assert normalize_text("٢٠٢٣") == "2023"
    assert normalize_text("أَحْمَد") == "احمد"


def test_tokenizer_keeps_figures_and_splits_units():
    tokens = bm25_tokenize("Le LCR est de 547,5% ; total 22 945MD ; 1.815.425,256 ت.د")
    assert "547,5" in tokens
    assert "1.815.425,256" in tokens
    assert "md" in tokens and "945" in tokens
    assert "lcr" in tokens


def test_tokenizer_matches_query_without_accents():
    assert bm25_tokenize("coefficient d’exploitation") == bm25_tokenize(
        "coefficient d'exploitation"
    )


def test_rrf_orders_by_combined_rank():
    dense = [hit("a"), hit("b"), hit("c")]
    sparse = [hit("c"), hit("a")]
    fused = reciprocal_rank_fusion([dense, sparse], k=60, top_n=10)
    assert [h["id"] for h in fused] == ["a", "c", "b"]
    assert fused[0]["score_rrf"] == pytest.approx(1 / 61 + 1 / 62)


def test_rrf_keeps_distinct_chunks_of_the_same_document():
    fused = reciprocal_rank_fusion([[hit("a"), hit("b")], [hit("c")]], top_n=10)
    assert {h["id"] for h in fused} == {"a", "b", "c"}


def test_rrf_merges_scores_of_both_retrievers():
    fused = reciprocal_rank_fusion(
        [[hit("a", score_dense=0.9)], [hit("a", score_sparse=3.2)]], top_n=5
    )
    assert fused[0]["score_dense"] == 0.9 and fused[0]["score_sparse"] == 3.2


def test_rrf_respects_top_n():
    fused = reciprocal_rank_fusion([[hit(str(i)) for i in range(30)]], top_n=20)
    assert len(fused) == 20


def test_matches_filters():
    h = hit("a", societe="biat", exercice=2023, lang="fr", category="rapport_annuel")
    assert matches_filters(h, societe="BIAT", exercice=2023, lang="fr")
    assert not matches_filters(h, societe="stb")
    assert not matches_filters(h, exercice=2022)
    assert not matches_filters(h, lang="ar")


def test_bm25_ranks_exact_figure_first_and_applies_filters():
    pytest.importorskip("rank_bm25")
    docs = [
        hit("1", "le ratio LCR atteint 547,5% fin 2023", societe="biat"),
        hit("2", "la marge en intérêts progresse fortement", societe="biat"),
        hit("3", "le ratio LCR atteint 120% fin 2023", societe="stb"),
        hit("4", "recrutement et formation du personnel", societe="biat"),
        hit("5", "responsabilité sociale et mécénat", societe="biat"),
        hit("6", "gouvernance et comité d'audit", societe="biat"),
        hit("7", "gestion des risques de marché", societe="stb"),
        hit("8", "transformation digitale des agences", societe="biat"),
    ]
    index = BM25Index(docs)
    results = index.search("ratio LCR 547,5%", limit=3)
    assert results[0]["id"] == "1" and "score_sparse" in results[0]
    only_stb = index.search("ratio LCR", limit=3, societe="stb")
    assert [h["id"] for h in only_stb] == ["3"]


def test_bm25_empty_index_and_empty_query():
    assert BM25Index([]).search("lcr") == []
