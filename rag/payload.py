"""Construction du payload Qdrant (métadonnées obligatoires du cours + champs métier)."""
import re
import uuid
from pathlib import Path

from rag.chunking import Chunk

_NAME_RE = re.compile(r"^(?P<societe>.+)_(?P<exercice>\d{4})$")
_NAMESPACE = uuid.UUID("6f1f6a52-6c0e-4b52-9d7a-2a6a1c8b5e11")
_GENERIC_STEMS = {"rapport_annuel", "etats_financiers"}


def parse_filename(stem: str) -> tuple[str, int | None]:
    """Extrait société/exercice sans interpréter un nom de catégorie comme une société."""
    match = _NAME_RE.match(stem)
    if not match:
        if stem.lower() in _GENERIC_STEMS:
            return "unknown", None
        return stem, None
    societe = match["societe"].lower()
    if societe in _GENERIC_STEMS:
        return "unknown", int(match["exercice"])
    return societe, int(match["exercice"])


def category_from_path(path: Path, raw_root: Path) -> str:
    """Catégorie = nom du sous-dossier de data/raw (ex. rapport_annuel), sinon 'non_classe'."""
    relative = path.relative_to(raw_root)
    return relative.parts[0] if len(relative.parts) > 1 else "non_classe"


def point_id(doc_id: str, chunk: Chunk) -> str:
    """ID déterministe : relancer l'ingestion met à jour les points au lieu de les dupliquer."""
    key = f"{doc_id}:{chunk.page}:{chunk.chunk_index}:{chunk.chunk_type}"
    return str(uuid.uuid5(_NAMESPACE, key))


def build_payload(path: Path, raw_root: Path, chunk: Chunk) -> dict:
    societe, exercice = parse_filename(path.stem)
    return {
        "doc_id": path.stem,
        "source": path.name,
        "page": chunk.page,
        "category": category_from_path(path, raw_root),
        "content": chunk.text,
        "societe": societe,
        "exercice": exercice,
        "chunk_type": chunk.chunk_type,
        "chunk_index": chunk.chunk_index,
        "parent_content": chunk.parent_text,
        "lang": chunk.lang,
        "extraction_mode": chunk.extraction_mode,
    }
