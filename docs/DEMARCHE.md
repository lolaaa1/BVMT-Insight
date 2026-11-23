# Démarche du projet

Fil rouge du cours : construire en 7 séances un RAG d'entreprise de bout en bout. Chaque séance se termine par un flash-audit noté ; la Séance 7 est la soutenance finale (40 pts).

## Principe directeur
**Mesurer avant d'optimiser.** Chaque choix technique (taille de chunk, modèle, hybride vs dense) est justifié par une métrique sur un jeu de questions annoté, pas "au feeling" (standard « Anti-Vibe-Check » du cours).

## Séance 1 — Cadrage (terminée)
Question posée : *pour qui, pour quel problème, avec quelles données et quelles cibles chiffrées ?*
- Persona : analyste financier d'une société de bourse tunisienne ; problème : retrouver des chiffres dans des rapports de 100–250 pages.
- Livrables : fiche de cadrage, backlog MoSCoW, dépôt Git initialisé, pitch de 3 min.
- Décisions structurantes : Qdrant (hybride natif + filtres), parent-document + tableaux dédiés, cibles Recall@10 ≥ 85 %, Faithfulness ≥ 0,85, TTFT < 800 ms.

## Séance 2 — Ingestion & base vectorielle (terminée)
Question posée : *comment transformer des PDF bruts en vecteurs interrogeables, de façon reproductible ?*
1. **Socle Docker** : Qdrant + PostgreSQL via `docker compose up -d`, avec volumes persistants et healthchecks.
2. **Ingestion asynchrone par lots** (`scripts/ingest.py`) : lecture des PDF (texte + tableaux) → chunking parent-document → embeddings → upsert Qdrant par lots de 64.
3. **Payload riche** : `doc_id`, `source`, `page`, `category`, `content` (obligatoires) + `societe`, `exercice`, `chunk_type`, `parent_content`.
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

## Séances suivantes (à venir)
| Séance | Objectif | Responsable principal |
| :-: | :--- | :--- |
| 3 | Retrieval hybride (dense + BM25, RRF), reranker, évaluation Ragas | Wissal |
| 4 | API FastAPI async, Pydantic v2, streaming SSE, PostgreSQL | Nour |
| 5 | Interface React/Next.js, Source Drawer, TTFT | Tayssir |
| 6 | Tests (mocks), Ruff, CI verte, couverture > 80 % | Nour (+ tous) |
| 7 | Docker multi-stage, K8s, soutenance | Toute l'équipe |
