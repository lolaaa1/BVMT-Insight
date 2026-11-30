import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from rag import parsing, vectorstore
from rag.chunking import build_chunks


def test_normalize_arabic_text():
    text = "\ufefb ﺷـَـﺮِﻛَﺔٌ أَرْبَاح إِجْمَالِيّ ٢٠٢٣"
    normalized = parsing.normalize_arabic_text(text)

    assert "\u0640" not in normalized
    assert not any(char in normalized for char in "أإآ")
    assert "2023" in normalized
    assert "شركة" in normalized
    assert "ارباح" in normalized


def test_arabic_reversal_heuristic_preserves_normal_text_and_numbers():
    normal = "الشركة التونسية للبنك حققت أرباحا صافية خلال السنة المالية 2023"
    assert not parsing.is_arabic_reversed(normal)
    assert parsing.fix_reversed_arabic(normal) == normal

    reversed_text = "،لضافلأا يئلامزو تايلضفلا يتلايمز ،ءلاجلأا ءادمعلا ةداسلا"
    assert parsing.is_arabic_reversed(reversed_text)
    fixed = parsing.clean_text(parsing.fix_reversed_arabic(reversed_text))
    assert "السادة العمداء الاجلاء" in fixed
    assert "زميلاتي الفضليات وزملائي الافاضل" in fixed

    reversed_numbers = "110 244,906 98 144,386 ةيداملا ريغ لوصلاا"
    fixed_numbers = parsing.clean_text(parsing.fix_reversed_arabic(reversed_numbers))
    assert "الاصول غير المادية" in fixed_numbers
    assert "98 144,386" in fixed_numbers
    assert "110 244,906" in fixed_numbers


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Rentabilité opérationnelle de la banque en 2023.", "fr"),
        ("التقرير المالي للسنة القضائية", "ar"),
        ("Rapport annuel BIAT التقرير المالي السنوي", "mixed"),
        ("2023 - 125 000", "unknown"),
    ],
)
def test_detect_language(text, expected):
    assert parsing.detect_language(text) == expected


def test_needs_ocr_detection():
    assert parsing.needs_ocr("", [])
    assert parsing.needs_ocr("   12 ", [])
    assert parsing.needs_ocr("(cid:1)(cid:2)(cid:3)(cid:4)", [])
    assert not parsing.needs_ocr("Rapport annuel 2023 BIAT", [])
    assert not parsing.needs_ocr("", ["| A | B |\n|---|---|\n| 1 | 2 |"])


def test_page_metadata_is_preserved_in_chunks():
    page = parsing.PageContent(
        page=2,
        text="Rapport financier détaillé",
        lang="fr",
        extraction_mode="ocr",
    )

    chunks = build_chunks([page], child_words=20, overlap=0, parent_words=30)

    assert len(chunks) == 1
    assert chunks[0].lang == "fr"
    assert chunks[0].extraction_mode == "ocr"


def test_parse_pdf_runs_mocked_ocr_for_pages_without_text(monkeypatch, tmp_path: Path):
    fake_pages = [
        SimpleNamespace(
            extract_text=lambda: "Analyse financière détaillée de la société STB en 2023.",
            extract_tables=lambda: [],
        ),
        SimpleNamespace(extract_text=lambda: "", extract_tables=lambda: []),
        SimpleNamespace(
            extract_text=lambda: "(cid:10)(cid:11)(cid:12)(cid:13)",
            extract_tables=lambda: [],
        ),
    ]

    class FakePDF:
        pages = fake_pages

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setitem(
        sys.modules,
        "pdfplumber",
        SimpleNamespace(open=lambda path: FakePDF()),
    )
    ocr_calls = []

    def fake_ocr(path: Path, page_index: int, lang: str = "fra+ara") -> str:
        ocr_calls.append((page_index, lang))
        if page_index == 1:
            return "التقرير المالي للشركة التونسية"
        return "Bilan consolidé exercice 2023"

    monkeypatch.setattr(parsing, "ocr_pdf_page", fake_ocr)
    pages = parsing.parse_pdf(tmp_path / "dummy.pdf")

    assert ocr_calls == [(1, "fra+ara"), (2, "fra+ara")]
    assert [(page.extraction_mode, page.lang) for page in pages] == [
        ("native", "fr"),
        ("ocr", "ar"),
        ("ocr", "fr"),
    ]


def test_ocr_missing_dependency_warns(monkeypatch, caplog, tmp_path: Path):
    monkeypatch.setattr(parsing, "_OCR_WARNED", False)
    monkeypatch.setitem(sys.modules, "pytesseract", None)
    with caplog.at_level("WARNING"):
        result = parsing.ocr_pdf_page(tmp_path / "missing.pdf", 0)

    assert result == ""
    assert "Repli OCR indisponible" in caplog.text


@pytest.mark.asyncio
async def test_ensure_collection_creates_dynamic_dimension_and_indexes(monkeypatch):
    fake_models = SimpleNamespace(
        VectorParams=lambda **kwargs: SimpleNamespace(**kwargs),
        Distance=SimpleNamespace(COSINE="cosine"),
        HnswConfigDiff=lambda **kwargs: SimpleNamespace(**kwargs),
        PayloadSchemaType=SimpleNamespace(KEYWORD="keyword", INTEGER="integer"),
    )
    monkeypatch.setattr(vectorstore, "qm", fake_models)
    client = AsyncMock()
    client.collection_exists.return_value = False

    await vectorstore.ensure_collection(client, "bvmt_test", 384)

    client.collection_exists.assert_awaited_once_with("bvmt_test")
    client.create_collection.assert_awaited_once()
    assert client.create_collection.await_args.kwargs["vectors_config"].size == 384
    assert client.create_payload_index.await_count == (
        len(vectorstore.KEYWORD_FIELDS) + len(vectorstore.INTEGER_FIELDS)
    )
