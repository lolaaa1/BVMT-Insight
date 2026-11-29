import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from rag import embeddings, parsing, vectorstore
from rag.config import get_settings
from scripts import ingest


def test_normalize_arabic_nfkc_tatweel_diacritics_alef_digits():
    # Forme de présentation ligature ﻻ (U+FEFB), tatweel, diacritiques, أ/إ/آ et chiffres arabes
    raw = "\ufefb ﺷـَـﺮِﻛَﺔٌ أَرْبَاح إِجْمَالِيّ آلات ٢٠٢٣"
    norm = parsing.normalize_arabic_text(raw)
    assert "\u0640" not in norm
    assert "أ" not in norm and "إ" not in norm and "آ" not in norm
    assert "2023" in norm
    assert "شركة" in norm
    assert "ارباح" in norm


def test_is_arabic_reversed_and_never_reverses_normal_arabic():
    normal = "الشركة التونسية للبنك حققت أرباحا صافية خلال السنة المالية 2023"
    assert not parsing.is_arabic_reversed(normal)
    assert parsing.fix_reversed_arabic(normal) == normal

    other_normal_samples = [
        "المؤسسات المالية العربية والمؤسسات الاستثمارية حققت أرباحا",
        "نسبة الدين إلى الحقوق الخاصة بلغت 58.4 بالمائة في 2023",
        "أرباح الشركات المدرجة ارتفعت خلال السنة المالية",
    ]
    for sample in other_normal_samples:
        assert not parsing.is_arabic_reversed(sample)
        assert parsing.fix_reversed_arabic(sample) == sample

    # Échantillon réel de rf.pdf (ordre visuel inversé + ligatures Lam-Alef)
    reversed_sample = "،لضافلأا يئلامزو تايلضفلا يتلايمز ،ءلاجلأا ءادمعلا ةداسلا"
    assert parsing.is_arabic_reversed(reversed_sample)
    fixed = parsing.clean_text(parsing.fix_reversed_arabic(reversed_sample))
    assert "السادة العمداء الاجلاء" in fixed
    assert "زميلاتي الفضليات وزملائي الافاضل" in fixed


def test_reversed_arabic_preserves_formatted_numbers_and_dates():
    line = "110 244,906 98 144,386 ةيداملا ريغ لوصلاا"
    assert parsing.is_arabic_reversed(line)
    fixed = parsing.clean_text(parsing.fix_reversed_arabic(line))
    assert "الاصول غير المادية" in fixed
    assert "98 144,386" in fixed
    assert "110 244,906" in fixed


def test_detect_language():
    assert parsing.detect_language("Rentabilité opérationnelle de la banque en 2023.") == "fr"
    assert parsing.detect_language("التقرير المالي للسنة القضائية") == "ar"
    assert (
        parsing.detect_language(
            "Rapport annuel BIAT 2023 التقرير المالي السنوي للشركة التونسية"
        )
        == "mixed"
    )
    assert parsing.detect_language("2023 - 125 000") == "unknown"


def test_needs_ocr_detection():
    assert parsing.needs_ocr("", [])
    assert parsing.needs_ocr("   12 ", [])
    assert parsing.needs_ocr("(cid:1)(cid:2)(cid:3)(cid:4)", [])
    assert not parsing.needs_ocr("Rapport annuel 2023 BIAT", [])
    assert not parsing.needs_ocr("", ["| A | B |\n|---|---|\n| 1 | 2 |"])


def test_parse_pdf_triggers_mocked_ocr_on_empty_or_cid_page(monkeypatch, tmp_path: Path):
    fake_pages = [
        SimpleNamespace(
            extract_text=lambda: "Analyse financière détaillée de la société STB en 2023.",
            extract_tables=lambda: [],
        ),
        SimpleNamespace(
            extract_text=lambda: "",
            extract_tables=lambda: [],
        ),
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

    fake_pdfplumber = SimpleNamespace(open=lambda path: FakePDF())
    monkeypatch.setitem(sys.modules, "pdfplumber", fake_pdfplumber)

    ocr_calls = []

    def fake_ocr(path: Path, page_index: int, lang: str = "fra+ara") -> str:
        ocr_calls.append((page_index, lang))
        if page_index == 1:
            return "التقرير المالي للشركة التونسية"
        return "Bilan consolidé exercice 2023"

    monkeypatch.setattr(parsing, "ocr_pdf_page", fake_ocr)

    pages = parsing.parse_pdf(tmp_path / "dummy.pdf", enable_ocr=True)
    assert ocr_calls == [(1, "fra+ara"), (2, "fra+ara")]
    assert pages[0].extraction_mode == "native" and pages[0].lang == "fr"
    assert pages[1].extraction_mode == "ocr" and pages[1].lang == "ar"
    assert pages[2].extraction_mode == "ocr" and pages[2].lang == "fr"


def test_ocr_missing_dependency_warns_gracefully(monkeypatch, tmp_path: Path, caplog):
    monkeypatch.setattr(parsing, "_OCR_WARNED", False)
    monkeypatch.setitem(sys.modules, "pytesseract", None)
    with caplog.at_level("WARNING"):
        out = parsing.ocr_pdf_page(tmp_path / "missing.pdf", 0)
    assert out == ""
    assert "Repli OCR indisponible" in caplog.text


def test_ensure_collection_indexes_lang_and_uses_dynamic_dim():
    assert "lang" in vectorstore.KEYWORD_FIELDS
    assert "extraction_mode" in vectorstore.KEYWORD_FIELDS
    assert "societe" in vectorstore.KEYWORD_FIELDS
    assert "chunk_type" in vectorstore.KEYWORD_FIELDS
    assert "exercice" in vectorstore.INTEGER_FIELDS
    assert "page" in vectorstore.INTEGER_FIELDS


@pytest.mark.asyncio
async def test_ensure_collection_creates_with_dynamic_dim_and_indexes(monkeypatch):
    fake_models = SimpleNamespace(
        VectorParams=lambda **kwargs: SimpleNamespace(**kwargs),
        Distance=SimpleNamespace(COSINE="cosine"),
        HnswConfigDiff=lambda **kwargs: SimpleNamespace(**kwargs),
        PayloadSchemaType=SimpleNamespace(KEYWORD="keyword", INTEGER="integer"),
    )
    fake_http = ModuleType("qdrant_client.http")
    fake_http.models = fake_models
    fake_qdrant = ModuleType("qdrant_client")
    fake_qdrant.http = fake_http
    monkeypatch.setitem(sys.modules, "qdrant_client", fake_qdrant)
    monkeypatch.setitem(sys.modules, "qdrant_client.http", fake_http)

    client = AsyncMock()
    client.collection_exists.return_value = False

    await vectorstore.ensure_collection(client, "bvmt_test", 384)

    client.collection_exists.assert_awaited_once_with("bvmt_test")
    client.create_collection.assert_awaited_once()
    create_kwargs = client.create_collection.await_args.kwargs
    assert create_kwargs["collection_name"] == "bvmt_test"
    assert create_kwargs["vectors_config"].size == 384
    assert client.create_payload_index.await_count == (
        len(vectorstore.KEYWORD_FIELDS) + len(vectorstore.INTEGER_FIELDS)
    )


@pytest.mark.asyncio
async def test_ensure_collection_recreate_deletes_existing_collection(monkeypatch):
    fake_models = SimpleNamespace(
        VectorParams=lambda **kwargs: SimpleNamespace(**kwargs),
        Distance=SimpleNamespace(COSINE="cosine"),
        HnswConfigDiff=lambda **kwargs: SimpleNamespace(**kwargs),
        PayloadSchemaType=SimpleNamespace(KEYWORD="keyword", INTEGER="integer"),
    )
    fake_http = ModuleType("qdrant_client.http")
    fake_http.models = fake_models
    fake_qdrant = ModuleType("qdrant_client")
    fake_qdrant.http = fake_http
    monkeypatch.setitem(sys.modules, "qdrant_client", fake_qdrant)
    monkeypatch.setitem(sys.modules, "qdrant_client.http", fake_http)

    client = AsyncMock()
    client.collection_exists.return_value = True

    await vectorstore.ensure_collection(client, "bvmt_test", 384, recreate=True)

    client.delete_collection.assert_awaited_once_with("bvmt_test")
    client.create_collection.assert_awaited_once()


@pytest.mark.asyncio
async def test_ingest_run_upserts_batches_and_reports_points(monkeypatch):
    from rag import embeddings

    class FakeEmbedder:
        dim = 384
        max_seq_length = 128

        def __init__(self, model_name: str):
            self.model_name = model_name

        def truncation_stats(self, texts):
            return 0, len(texts), self.max_seq_length

        def encode(self, texts):
            return [[0.1, 0.2] for _ in texts]

    client = AsyncMock()
    client.get_collection.return_value = SimpleNamespace(points_count=2)
    monkeypatch.setattr(ingest, "AsyncQdrantClient", lambda **kwargs: client)
    monkeypatch.setattr(
        ingest,
        "qm",
        SimpleNamespace(PointStruct=lambda **kwargs: SimpleNamespace(**kwargs)),
    )
    monkeypatch.setattr(embeddings, "Embedder", FakeEmbedder)
    monkeypatch.setattr(
        ingest,
        "collect_points",
        lambda raw_dir, child_words, overlap, parent_words: [
            ("id-1", "texte un", {"doc_id": "doc"}),
            ("id-2", "texte deux", {"doc_id": "doc"}),
        ],
    )
    ensure_collection = AsyncMock()
    monkeypatch.setattr(ingest, "ensure_collection", ensure_collection)

    args = SimpleNamespace(
        raw_dir="data/raw",
        child_words=128,
        overlap=16,
        parent_words=512,
        batch_size=1,
        collection="bvmt_test",
        recreate=True,
    )
    await ingest.run(args)

    ensure_collection.assert_awaited_once()
    assert client.upsert.await_count == 2
    assert client.close.await_count == 1
    client.get_collection.assert_awaited_once_with("bvmt_test")


def test_embedder_truncation_stats_with_mocked_model(monkeypatch):
    class FakeTokenizer:
        def encode(self, text: str, add_special_tokens: bool = True):
            return list(range(len(text.split()) + (2 if add_special_tokens else 0)))

    class FakeST:
        max_seq_length = 5
        tokenizer = FakeTokenizer()

        def __init__(self, model_name: str):
            self.model_name = model_name

        def get_sentence_embedding_dimension(self):
            return 384

    monkeypatch.setattr(embeddings, "SentenceTransformer", FakeST)
    emb = embeddings.Embedder("paraphrase-multilingual-MiniLM-L12-v2")
    assert emb.dim == 384
    assert emb.max_seq_length == 5
    over, total, limit = emb.truncation_stats(["un deux", "un deux trois quatre cinq"])
    assert (over, total, limit) == (1, 2, 5)


def test_settings_defaults_and_env_override(monkeypatch):
    monkeypatch.delenv("EMBEDDING_MODEL_NAME", raising=False)
    monkeypatch.delenv("RERANKER_MODEL_NAME", raising=False)
    cfg = get_settings()
    assert cfg.embedding_model == "paraphrase-multilingual-MiniLM-L12-v2"
    assert cfg.reranker_model == "BAAI/bge-reranker-base"

    monkeypatch.setenv("EMBEDDING_MODEL_NAME", "BAAI/bge-m3")
    cfg2 = get_settings()
    assert cfg2.embedding_model == "BAAI/bge-m3"
