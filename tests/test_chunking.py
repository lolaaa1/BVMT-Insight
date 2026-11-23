import pytest

from rag.chunking import build_chunks, split_words
from rag.parsing import PageContent, table_to_markdown


def test_split_words_overlap():
    text = " ".join(str(i) for i in range(10))
    pieces = split_words(text, size=4, overlap=1)
    assert pieces[0] == "0 1 2 3"
    assert pieces[1].startswith("3 ")  # 1 mot de recouvrement
    assert pieces[-1].endswith("9")


def test_split_words_invalid_params():
    with pytest.raises(ValueError):
        split_words("a b c", size=2, overlap=2)


def test_split_words_empty():
    assert split_words("   ", size=5) == []


def test_parent_child_structure():
    text = " ".join(f"w{i}" for i in range(300))
    chunks = build_chunks([PageContent(1, text)], child_words=50, overlap=5, parent_words=150)
    assert all(c.chunk_type == "text" for c in chunks)
    assert all(len(c.text.split()) <= 50 for c in chunks)
    assert all(len(c.parent_text.split()) <= 150 for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_table_kept_whole():
    table = table_to_markdown([["Poste", "2023"], ["Résultat", "12"]])
    chunks = build_chunks([PageContent(3, "", [table])])
    assert len(chunks) == 1
    assert chunks[0].chunk_type == "table"
    assert chunks[0].page == 3
    assert "| Résultat | 12 |" in chunks[0].text
