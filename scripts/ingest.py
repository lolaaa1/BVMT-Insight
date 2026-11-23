"""Ingestion asynchrone par lots : data/raw -> chunks -> embeddings -> Qdrant.

Usage :
    python scripts/ingest.py
    python scripts/ingest.py --child-words 256 --collection bvmt_chunks_256 --recreate
"""
import argparse
import asyncio
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qdrant_client import AsyncQdrantClient  # noqa: E402
from qdrant_client.http import models as qm  # noqa: E402

from rag.chunking import build_chunks  # noqa: E402
from rag.config import get_settings  # noqa: E402
from rag.embeddings import Embedder  # noqa: E402
from rag.parsing import SUPPORTED_SUFFIXES, load_document  # noqa: E402
from rag.payload import build_payload, point_id  # noqa: E402
from rag.vectorstore import ensure_collection  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ingest")


def collect_points(raw_dir: Path, child_words: int, overlap: int, parent_words: int):
    """Parse + chunk tous les documents. Retourne [(id, texte à vectoriser, payload)]."""
    points = []
    files = sorted(p for p in raw_dir.rglob("*") if p.suffix.lower() in SUPPORTED_SUFFIXES)
    logger.info("%d document(s) trouvé(s) dans %s", len(files), raw_dir)
    for path in files:
        try:
            chunks = build_chunks(load_document(path), child_words, overlap, parent_words)
        except Exception:
            logger.exception("Échec de lecture de %s (ignoré)", path.name)
            continue
        logger.info("%s -> %d chunks", path.name, len(chunks))
        for chunk in chunks:
            points.append((point_id(path.stem, chunk), chunk.text,
                           build_payload(path, raw_dir, chunk)))
    return points


async def run(args: argparse.Namespace) -> None:
    cfg = get_settings()
    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Parsing (CPU / disque) déporté hors de l'event loop
    points = await asyncio.to_thread(
        collect_points, raw_dir, args.child_words, args.overlap, args.parent_words
    )
    if not points:
        logger.warning("Aucun chunk à indexer : déposez des PDF/TXT dans %s", raw_dir)
        return

    embedder = await asyncio.to_thread(Embedder, cfg.embedding_model)
    client = AsyncQdrantClient(host=cfg.qdrant_host, port=cfg.qdrant_port)
    try:
        await ensure_collection(client, args.collection, embedder.dim, args.recreate)
        total = len(points)
        for start in range(0, total, args.batch_size):
            batch = points[start:start + args.batch_size]
            vectors = await asyncio.to_thread(embedder.encode, [b[1] for b in batch])
            await client.upsert(
                collection_name=args.collection,
                points=[
                    qm.PointStruct(id=b[0], vector=v, payload=b[2])
                    for b, v in zip(batch, vectors, strict=True)
                ],
            )
            logger.info("Progression : %d / %d", min(start + args.batch_size, total), total)
        info = await client.get_collection(args.collection)
        logger.info("Terminé. Points dans '%s' : %s", args.collection, info.points_count)
    finally:
        await client.close()


def parse_args() -> argparse.Namespace:
    cfg = get_settings()
    p = argparse.ArgumentParser(description="Ingestion du corpus dans Qdrant")
    p.add_argument("--raw-dir", default="data/raw")
    p.add_argument("--collection", default=cfg.collection)
    p.add_argument("--child-words", type=int, default=cfg.child_words)
    p.add_argument("--overlap", type=int, default=cfg.child_overlap)
    p.add_argument("--parent-words", type=int, default=cfg.parent_words)
    p.add_argument("--batch-size", type=int, default=cfg.batch_size)
    p.add_argument("--recreate", action="store_true", help="Supprime puis recrée la collection")
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(run(parse_args()))
