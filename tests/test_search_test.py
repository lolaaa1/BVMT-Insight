import sys
from types import ModuleType, SimpleNamespace

from scripts.search_test import build_filter


def test_build_filter_language(monkeypatch):
    fake_models = SimpleNamespace(
        FieldCondition=lambda **kwargs: SimpleNamespace(**kwargs),
        MatchValue=lambda **kwargs: SimpleNamespace(**kwargs),
        Filter=lambda **kwargs: SimpleNamespace(**kwargs),
    )
    fake_http = ModuleType("qdrant_client.http")
    fake_http.models = fake_models
    fake_qdrant = ModuleType("qdrant_client")
    fake_qdrant.http = fake_http
    monkeypatch.setitem(sys.modules, "qdrant_client", fake_qdrant)
    monkeypatch.setitem(sys.modules, "qdrant_client.http", fake_http)

    flt = build_filter(None, None, None, "ar")

    assert flt is not None
    assert len(flt.must) == 1
    assert flt.must[0].key == "lang"
    assert flt.must[0].match.value == "ar"
