"""Création de la collection Qdrant (HNSW + Cosine) et des index de payload."""
import logging

from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as qm

logger = logging.getLogger(__name__)

KEYWORD_FIELDS = [
    "societe",
    "category",
    "doc_id",
    "chunk_type",
    "lang",
    "extraction_mode",
]
INTEGER_FIELDS = ["exercice", "page"]


async def ensure_collection(
    client: AsyncQdrantClient, name: str, dim: int, recreate: bool = False
) -> None:
    exists = await client.collection_exists(name)
    if exists and recreate:
        logger.info("Suppression de la collection '%s' (--recreate)", name)
        await client.delete_collection(name)
        exists = False
    if exists:
        logger.info("Collection '%s' déjà présente", name)
        return
    await client.create_collection(
        collection_name=name,
        vectors_config=qm.VectorParams(size=dim, distance=qm.Distance.COSINE),
        hnsw_config=qm.HnswConfigDiff(m=16, ef_construct=100),
    )
    for field_name in KEYWORD_FIELDS:
        await client.create_payload_index(name, field_name, qm.PayloadSchemaType.KEYWORD)
    for field_name in INTEGER_FIELDS:
        await client.create_payload_index(name, field_name, qm.PayloadSchemaType.INTEGER)
    logger.info("Collection '%s' créée (dim=%d, Cosine, HNSW m=16 ef=100)", name, dim)
