# Backlog MoSCoW — BVMT-Insight

## État d'avancement vérifié

| Domaine | État actuel |
| :--- | :--- |
| US-01 / US-02 / ingestion | Implémenté dans `scripts/ingest.py`, `rag/` et Docker Compose |
| US-03 / retrieval hybride | Implémenté en PoC ; les objectifs sur 60 questions ne sont pas encore démontrés |
| US-04 / US-05 | À construire dans `backend/` |
| US-06 | À construire dans `frontend/` |
| US-07 | CI Ruff + Pytest présente ; la protection de branche GitHub doit être vérifiée |
| US-08 | Docker Compose présent ; Dockerfile multi-stage absent |
| US-09 à US-14 | Non implémentés |

## 1. MUST HAVE

| ID | User Story | Critères d'acceptation (DoD) |
| :-: | :--- | :--- |
| **US-01** | **Ingestion & chunking structuré** — En tant que Data Engineer, je veux parser les PDF financiers et les découper avec métadonnées. | - Script Python async avec gestion d'erreurs et OCR de repli.<br>- Métadonnées : `doc_id`, `societe`, `exercice`, `page`, `chunk_index`, `source` ; identifiant de point déterministe `chunk_id`.<br>- Tableaux conservés en chunks dédiés (Markdown), 0 tableau tronqué sur l'échantillon de contrôle. |
| **US-02** | **Indexation vectorielle HNSW (Qdrant)** — En tant que système RAG, je veux insérer vecteurs denses + sparse. | - Qdrant lancé par `docker compose up -d`.<br>- Index HNSW, distance Cosine.<br>- Insertion < 50 ms par batch de 64 chunks. |
| **US-03** | **Retrieval hybride & reranking** — Je veux fusionner dense + BM25 (RRF) puis reranker. | - Top-20 hybride → Cross-Encoder → Top-5.<br>- Recall@5 ≥ 80 % sur le jeu de 60 questions annotées. |
| **US-04** | **API FastAPI & schémas Pydantic v2** — En tant que client, je veux des endpoints typés. | - `QueryRequest` / `QueryResponse` stricts.<br>- HTTP 422 si question vide ou > 1 000 caractères.<br>- Swagger/OpenAPI généré. |
| **US-05** | **Réponse en streaming SSE avec citations** | - Endpoint `/api/v1/chat/stream` (SSE).<br>- Événements : tokens, puis sources (doc, exercice, page, score).<br>- TTFT < 800 ms. |
| **US-06** | **Interface web React** | - États idle / loading / error.<br>- Panneau latéral affichant le texte exact des chunks cités.<br>- Aucun rechargement de page. |
| **US-07** | **Qualité & CI/CD** | - 4 tests Pytest (LLM et Qdrant mockés).<br>- GitHub Actions (Ruff + Pytest) vert, merge bloqué sinon. |
| **US-08** | **Conteneurisation prod multi-stage** | - Dockerfile multi-stage, utilisateur non-root.<br>- Secrets uniquement via variables d'environnement. |

## 2. SHOULD HAVE

| ID | User Story | Critères d'acceptation |
| :-: | :--- | :--- |
| **US-09** | **Tracing Langfuse** | - Latence par étape (embedding, search, rerank, LLM).<br>- Tokens et coût estimé enregistrés. |
| **US-10** | **Cache sémantique Redis** | - Similarité cosinus > 0,95 → réponse < 50 ms.<br>- Invalidation configurable (nouvelle publication). |
| **US-11** | **Évaluation continue Ragas** | - Pipeline calculant Faithfulness, Answer Relevance, Context Recall sur le benchmark de 60 questions. |

## 3. COULD HAVE

| ID | User Story | Critères d'acceptation |
| :-: | :--- | :--- |
| **US-12** | Manifestes Kubernetes | Deployments, Services, ConfigMaps, Ingress, HPA |
| **US-13** | Routage agentique (docs / SQL ratios / calculatrice) | Dispatch automatique selon le type de question (ex. calcul d'un ratio à partir de chiffres extraits) |
| **US-14** | Multimodal (graphiques, tableaux scannés) | Vectorisation de tableaux complexes via modèle de vision |

## 4. WON'T HAVE

- Entraînement ou pré-entraînement from scratch d'un LLM.
- Conseil en investissement / recommandations d'achat-vente.
- Application mobile native (web responsive suffisant).
- Paiement / abonnements SaaS.
