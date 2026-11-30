import sys
from types import ModuleType

from rag.embeddings import Embedder


def test_embedder_loads_sentence_transformer_lazily(monkeypatch):
    class FakeSentenceTransformer:
        def __init__(self, model_name: str):
            self.model_name = model_name

        def get_sentence_embedding_dimension(self):
            return 384

        def encode(self, texts, show_progress_bar, normalize_embeddings):
            return FakeVectors([[0.1, 0.2] for _ in texts])

    class FakeVectors(list):
        def tolist(self):
            return list(self)

    fake_module = ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

    embedder = Embedder("paraphrase-multilingual-MiniLM-L12-v2")

    assert embedder.dim == 384
    assert embedder.encode(["texte"]) == [[0.1, 0.2]]
