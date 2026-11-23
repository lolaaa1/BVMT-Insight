# Backlog MoSCoW — BVMT-Insight

## 1. MUST HAVE (livraison finale S7)

| ID | User Story | Critères d'acceptation (DoD) | Séance |
| :-: | :--- | :--- | :-: |
| **US-01** | **Ingestion & chunking structuré** — En tant que Data Engineer, je veux parser les PDF financiers et les découper avec métadonnées. | - Script Python async avec gestion d'erreurs et OCR de repli.<br>- Métadonnées : `doc_id`, `societe`, `exercice`, `page_number`, `chunk_id`, `source`.<br>- Tableaux conservés en chunks dédiés (Markdown), 0 tableau tronqué sur l'échantillon de contrôle. | S2 |
| **US-02** | **Indexation vectorielle HNSW (Qdrant)** — En tant que système RAG, je veux insérer vecteurs denses + sparse. | - Qdrant lancé par `docker compose up -d`.<br>- Index HNSW, distance Cosine.<br>- Insertion < 50 ms par batch de 64 chunks. | S2 |
| **US-03** | **Retrieval hybride & reranking** — Je veux fusionner dense + BM25 (RRF) puis reranker. | - Top-20 hybride → Cross-Encoder → Top-5.<br>- Recall@5 ≥ 80 % sur le jeu de 60 questions annotées. | S3 |
| **US-04** | **API FastAPI & schémas Pydantic v2** — En tant que client, je veux des endpoints typés. | - `QueryRequest` / `QueryResponse` stricts.<br>- HTTP 422 si question vide ou > 1 000 caractères.<br>- Swagger/OpenAPI généré. | S4 |
| **US-05** | **Réponse en streaming SSE avec citations** | - Endpoint `/api/v1/chat/stream` (SSE).<br>- Événements : tokens, puis sources (doc, exercice, page, score).<br>- TTFT < 800 ms. | S4/S5 |
| **US-06** | **Interface web React** | - États idle / loading / error.<br>- Panneau latéral affichant le texte exact des chunks cités.<br>- Aucun rechargement de page. | S5 |
| **US-07** | **Qualité & CI/CD** | - 4 tests Pytest (LLM et Qdrant mockés).<br>- GitHub Actions (Ruff + Pytest) vert, merge bloqué sinon. | S6 |
| **US-08** | **Conteneurisation prod multi-stage** | - Dockerfile multi-stage, utilisateur non-root.<br>- Secrets uniquement via variables d'environnement. | S7 |

## 2. SHOULD HAVE

| ID | User Story | Critères d'acceptation | Séance |
| :-: | :--- | :--- | :-: |
| **US-09** | **Tracing Langfuse** | - Latence par étape (embedding, search, rerank, LLM).<br>- Tokens et coût estimé enregistrés. | S3/S4 |
| **US-10** | **Cache sémantique Redis** | - Similarité cosinus > 0,95 → réponse < 50 ms.<br>- Invalidation configurable (nouvelle publication). | S4 |
| **US-11** | **Évaluation continue Ragas** | - Pipeline calculant Faithfulness, Answer Relevance, Context Recall sur le benchmark de 60 questions. | S3 |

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
