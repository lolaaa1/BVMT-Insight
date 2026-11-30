"""Configuration centralisée, lue depuis les variables d'environnement (.env)."""
import os
from dataclasses import dataclass

try:  # python-dotenv est optionnel (absent en CI)
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass


@dataclass(frozen=True)
class Settings:
    qdrant_host: str = os.getenv("QDRANT_HOST", "localhost")
    qdrant_port: int = int(os.getenv("QDRANT_REST_PORT", "6333"))
    collection: str = os.getenv("QDRANT_COLLECTION_NAME", "bvmt_chunks")
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL_NAME", "paraphrase-multilingual-MiniLM-L12-v2"
    )
    reranker_model: str = os.getenv("RERANKER_MODEL_NAME", "BAAI/bge-reranker-base")
    child_words: int = int(os.getenv("CHILD_WORDS", "128"))
    child_overlap: int = int(os.getenv("CHILD_OVERLAP", "16"))
    parent_words: int = int(os.getenv("PARENT_WORDS", "512"))
    batch_size: int = int(os.getenv("BATCH_SIZE", "64"))


def get_settings() -> Settings:
    return Settings()
