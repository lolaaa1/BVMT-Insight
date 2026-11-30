# Composants et explication du code

## 1. Vue d'ensemble
```
data/raw/<categorie>/<societe>_<annee>.pdf
        │  parsing.py  (texte + tableaux par page)
        ▼
  PageContent[]
        │  chunking.py  (enfants 128 mots / parents 512 mots ; tableaux entiers)
        ▼
  Chunk[]
        │  payload.py  (métadonnées + ID déterministe)       embeddings.py (bge-m3)
        ▼                                                         │
  (id, texte, payload) ───────────────► vecteurs normalisés ◄─────┘
        │  ingest.py : lots de 64, upsert async
        ▼
  Qdrant (collection bvmt_chunks : HNSW + Cosine + index de payload)
        ▲
        │  search_test.py : question → embedding → Top-k (+ filtres société/exercice)
```

## 2. Infrastructure (rôle MLOps — Nour)
- **`docker-compose.yml`** (gabarit du prof) : `qdrant` (v1.9.0, REST 6333, gRPC 6334, volume `qdrant_data`) et `db` (PostgreSQL 16, volume `postgres_data`), réseau `backend-net`, healthchecks. Les ports et mots de passe viennent du `.env`.
- **`.env.example`** : toutes les variables ; le vrai `.env` est ignoré par Git. Les tailles de chunk y sont aussi réglables.
- **`.github/workflows/ci.yml`** : Ruff + Pytest à chaque push et pull request.
- **`rag/vectorstore.py`** : crée la collection (dimension du modèle, Cosine, HNSW m=16 / ef_construct=100) et les index de payload (`societe`, `category`, `doc_id`, `chunk_type` en keyword ; `exercice`, `page` en entier). `--recreate` repart d'une collection vide.
- **`scripts/ingest.py`** : orchestre tout, de façon asynchrone.

## 3. Retrieval (rôle Retrieval — Wissal)
- **`rag/parsing.py`** : `pdfplumber` extrait le texte et les tableaux de chaque page ; les pages pauvres en texte passent par PDFium + Tesseract (français/arabe). Le texte arabe est normalisé et une inversion RTL n'est corrigée qu'en présence d'indices lexicaux ; chaque page reçoit `lang` et `extraction_mode`. Les `.txt/.md` sont aussi acceptés.
- **`rag/chunking.py`** : `split_words(text, size, overlap)` = fenêtre glissante en mots. `build_chunks` crée pour chaque page des parents (512 mots), les découpe en enfants (128 mots, recouvrement 16) ; chaque tableau devient un chunk unique. Seul l'**enfant** est vectorisé ; le **parent** est stocké dans le payload (`parent_content`) pour être donné au LLM.
- **`rag/payload.py`** : `parse_filename("stb_2023")` → société + exercice ; la catégorie vient du sous-dossier ; `point_id` = uuid5 déterministe.
- **`rag/embeddings.py`** : charge SentenceTransformer à la demande ; le modèle par défaut est `paraphrase-multilingual-MiniLM-L12-v2`, configurable via `EMBEDDING_MODEL_NAME`. La dimension est lue du modèle et les vecteurs sont normalisés.
- **`scripts/search_test.py`** : embedding de la question → `client.search` avec filtre optionnel (`--societe`, `--exercice`, `--category`) → affichage du rang, score, source, page, extrait.
- **`scripts/benchmark_chunking.py`** : compare deux collections (deux tailles de chunk) sur `data/eval/questions.jsonl` avec Hit@5 et MRR.

## 4. Le payload d'un point Qdrant
```json
{
  "doc_id": "stb_2023", "source": "stb_2023.pdf", "page": 45,
  "category": "rapport_annuel", "content": "<texte de l'enfant>",
  "societe": "stb", "exercice": 2023, "chunk_type": "text",
  "chunk_index": 118, "parent_content": "<bloc parent de 512 mots>",
  "lang": "fr", "extraction_mode": "native"
}
```

## 5. État d'avancement et reste à construire
- **Implémenté :** parsing, chunking parent-document, tableaux dédiés, payload, embeddings, ingestion Qdrant, recherche dense, BM25, fusion RRF et reranker.
- **PoC hybride disponible :** `app/services/rag_engine.py`, `rag/retrieval.py`, `rag/reranker.py` et `rag_hybrid_poc.py`.
- **À construire :** `backend/` doit exposer les endpoints FastAPI, les schémas Pydantic v2 et le streaming SSE.
- **À construire :** `frontend/` doit fournir la fenêtre de chat, les états idle/loading/error et le Source Drawer.

## 6. Questions probables en démo H3
- **Pourquoi HNSW ?** Graphe multicouche : recherche approchée en O(log n) au lieu d'un balayage complet ; `m` = liens par nœud, `ef_construct` = précision à la construction.
- **Mémoire ?** 1024 dimensions × 4 octets ≈ 4 Ko par vecteur ; 500 000 chunks ≈ 2 Go de vecteurs, plus le graphe et le payload.
- **Pourquoi pas de doublons si on relance ?** IDs déterministes (uuid5).
- **Pourquoi les tableaux à part ?** Un découpage aveugle sépare le chiffre de son libellé.
