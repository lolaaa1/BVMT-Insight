from pathlib import Path

from rag.chunking import Chunk
from rag.payload import build_payload, category_from_path, parse_filename, point_id


def test_parse_filename():
    assert parse_filename("STB_2023") == ("stb", 2023)
    assert parse_filename("rapport") == ("rapport", None)
    assert parse_filename("rapport_annuel") == ("unknown", None)
    assert parse_filename("rapport_annuel_2023") == ("unknown", 2023)


def test_category_from_path():
    root = Path("data/raw")
    assert category_from_path(root / "rapport_annuel" / "stb_2023.pdf", root) == "rapport_annuel"
    assert category_from_path(root / "stb_2023.pdf", root) == "non_classe"


def test_payload_has_mandatory_fields():
    root = Path("data/raw")
    chunk = Chunk("texte", "parent", 4, 0, "text")
    payload = build_payload(root / "etats_financiers" / "stb_2023.pdf", root, chunk)
    for key in ("doc_id", "source", "page", "category", "content"):
        assert key in payload
    assert payload["page"] == 4 and payload["exercice"] == 2023
    assert payload["lang"] == "unknown"
    assert payload["extraction_mode"] == "native"


def test_point_id_is_deterministic():
    chunk = Chunk("t", "p", 1, 0, "text")
    assert point_id("doc", chunk) == point_id("doc", chunk)
