# Démarche du projet

Fil rouge du cours : construire un RAG d'entreprise de bout en bout, de la définition du besoin jusqu'à la soutenance.

## Principe directeur
**Mesurer avant d'optimiser.** Chaque choix technique (taille de chunk, modèle, hybride vs dense) est justifié par une métrique sur un jeu de questions annoté, pas "au feeling" (standard « Anti-Vibe-Check » du cours).

## Cadrage
Question posée : *pour qui, pour quel problème, avec quelles données et quelles cibles chiffrées ?*
- Persona : analyste financier d'une société de bourse tunisienne ; problème : retrouver des chiffres dans des rapports de 100–250 pages.
- Livrables : fiche de cadrage, backlog MoSCoW, dépôt Git initialisé, pitch de 3 min.
- Décisions structurantes : Qdrant (hybride natif + filtres), parent-document + tableaux dédiés, cibles Recall@10 ≥ 85 %, Faithfulness ≥ 0,85, TTFT < 800 ms.

## Équipe du projet
| Membre | Responsabilité | Périmètre livré |
| :--- | :--- | :--- |
| Wissal Ait Brahim | Data / Retrieval | Parsing, chunking, embeddings, benchmark, recherche dense/sparse |
| Nour Al Amal Torkhani | Backend / MLOps | Docker Compose, CI, ingestion, base vectorielle |
| Tayssir Amira | Frontend | Interface utilisateur — à développer |

## État vérifié du projet
- **Séance 1 — livrable cadrage :** la fiche de cadrage, le backlog MoSCoW, le pitch de 3 minutes et les règles Git sont présents dans `docs/`.
- **Ingestion et base vectorielle :** implémentés dans `scripts/ingest.py` et `rag/`, avec tests unitaires associés.
- **Retrieval hybride :** le PoC dense + BM25/RRF + reranker est implémenté dans `app/`, `rag/` et `scripts/`.
- **API et interface :** les dossiers `backend/` et `frontend/` restent des emplacements de départ ; aucun endpoint FastAPI ni écran React n'est livré actuellement.

## Ingestion & base vectorielle
Question posée : *comment transformer des PDF bruts en vecteurs interrogeables, de façon reproductible ?*
1. **Socle Docker** : Qdrant + PostgreSQL via `docker compose up -d`, avec volumes persistants et healthchecks.
2. **Ingestion asynchrone par lots** (`scripts/ingest.py`) : lecture des PDF (texte + tableaux, OCR de repli pour les pages scannées) → chunking parent-document → embeddings → upsert Qdrant par lots de 64.
3. **Payload riche** : `doc_id`, `source`, `page`, `category`, `content` (obligatoires) + `societe`, `exercice`, `chunk_type`, `parent_content`, `lang`, `extraction_mode`.
4. **Recherche Top-k filtrée** (`scripts/search_test.py`) pour la démo H3.
5. **Benchmark de chunking** (livrable asynchrone) : 2 tailles de chunk comparées sur 10 questions (Hit@5, MRR) → `docs/benchmark_chunking.md`.

Justification des choix :
| Choix | Pourquoi |
| :--- | :--- |
| Enfant 128 mots / parent 512 mots | Un petit chunk est précis à retrouver ; le parent donne au LLM assez de contexte |
| Tableaux = 1 chunk entier | Découper un tableau sépare un chiffre de son libellé |
| ID de point déterministe (uuid5) | Relancer l'ingestion met à jour au lieu de dupliquer (idempotence) |
| Index de payload (`societe`, `exercice`…) | Filtres rapides : on évite de mélanger deux sociétés ou deux exercices |
| Cosine + HNSW (m=16, ef_construct=100) | Embeddings normalisés ; bon compromis précision / mémoire |
| `asyncio.to_thread` pour parsing et embeddings | Ne bloque jamais l'event loop (standard n°2 du cours) |

## Prochaines étapes
| Domaine | Objectif | Responsable principal |
| :--- | :--- | :--- |
| Retrieval hybride | Dense + BM25, RRF, reranker, évaluation Ragas | Wissal |
| API backend | FastAPI async, Pydantic v2, streaming SSE, PostgreSQL | Nour |
| Interface | React/Next.js, Source Drawer, TTFT | Tayssir |
| Qualité | Tests mockés, Ruff, CI verte, couverture | Nour (+ tous) |
| Livraison | Docker, déploiement et soutenance | Toute l'équipe |
