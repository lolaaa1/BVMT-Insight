# BVMT-Insight

Moteur RAG hybride pour interroger les publications financières des sociétés cotées à la Bourse de Tunis, avec réponses en streaming et citations (document, exercice, page).

> Projet fédérateur AI-BD_BI (M2) — **état actuel : Séance 2 terminée** (ingestion + base vectorielle).

## Équipe & rôles
| Membre | Rôle | Périmètre dans le dépôt |
| :--- | :--- | :--- |
| Wissal Ait Brahim | Retrieval | `rag/`, `scripts/search_test.py`, `scripts/benchmark_chunking.py`, `data/eval/` |
| Nour Al Amal Torkhani | MLOps / Backend | `docker-compose.yml`, `.github/`, `backend/`, `scripts/ingest.py`, `rag/vectorstore.py` |
| Tayssir Amira | Frontend | `frontend/` |

## Démarrage rapide
```bash
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                                   # puis adapter (jamais commité)
docker compose up -d                                   # Qdrant :6333 + PostgreSQL :5432
# Déposer les PDF dans data/raw/<categorie>/<societe>_<annee>.pdf
python scripts/ingest.py
python scripts/search_test.py --query "Quelle est la rentabilité opérationnelle en 2023 ?"
```
Dashboard Qdrant : http://localhost:6333/dashboard

## Structure
```
rag/        briques réutilisables : parsing, chunking, payload, embeddings, vectorstore
scripts/    ingest.py (indexation), search_test.py (Top-k), benchmark_chunking.py
tests/      tests unitaires (sans modèle ni Qdrant)
data/raw/   corpus (non versionné) · data/eval/ questions de test
backend/    API FastAPI (Séance 4) · frontend/ interface (Séance 5)
docs/       démarche, composants, workflow Git, cadrage, backlog, pitch
```

## Documentation
- [`docs/DEMARCHE.md`](docs/DEMARCHE.md) : la démarche, séance par séance
- [`docs/COMPOSANTS_ET_CODE.md`](docs/COMPOSANTS_ET_CODE.md) : explication des composants et du code
- [`docs/GIT_WORKFLOW.md`](docs/GIT_WORKFLOW.md) : branches, commits, revues, premier push
- [`docs/fiche_cadrage_projet.md`](docs/fiche_cadrage_projet.md) · [`docs/matrice_moscow_backlog.md`](docs/matrice_moscow_backlog.md) · [`docs/choix_vector_db.md`](docs/choix_vector_db.md) · [`docs/benchmark_chunking.md`](docs/benchmark_chunking.md)
