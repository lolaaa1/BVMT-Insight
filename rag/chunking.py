"""Chunking Parent-Document : enfants vectorisés, parents donnés au LLM.

Les tailles sont exprimées en MOTS (approximation simple d'un nombre de tokens).
Les tableaux ne sont jamais découpés : 1 tableau = 1 chunk (Table-Aware).
"""
from dataclasses import dataclass

from rag.parsing import PageContent


@dataclass
class Chunk:
    text: str          # texte de l'enfant : c'est lui qui est vectorisé
    parent_text: str   # contexte large renvoyé au LLM
    page: int
    chunk_index: int
    chunk_type: str    # "text" | "table"
    lang: str = "unknown"
    extraction_mode: str = "native"


def split_words(text: str, size: int, overlap: int = 0) -> list[str]:
    """Découpe en fenêtres glissantes de `size` mots avec `overlap` mots de recouvrement."""
    if size <= 0:
        raise ValueError("size doit être > 0")
    if not 0 <= overlap < size:
        raise ValueError("overlap doit être dans [0, size[")
    words = text.split()
    if not words:
        return []
    step = size - overlap
    pieces = []
    for start in range(0, len(words), step):
        pieces.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return pieces


def build_chunks(
    pages: list[PageContent],
    child_words: int = 128,
    overlap: int = 16,
    parent_words: int = 512,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    index = 0
    for page in pages:
        for parent in split_words(page.text, parent_words, 0):
            for child in split_words(parent, child_words, overlap):
                chunks.append(
                    Chunk(
                        child,
                        parent,
                        page.page,
                        index,
                        "text",
                        page.lang,
                        page.extraction_mode,
                    )
                )
                index += 1
        for table in page.tables:
            chunks.append(
                Chunk(
                    table,
                    table,
                    page.page,
                    index,
                    "table",
                    page.lang,
                    page.extraction_mode,
                )
            )
            index += 1
    return chunks
