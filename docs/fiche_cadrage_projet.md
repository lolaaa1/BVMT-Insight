# Fiche de Cadrage d'Ingénierie — BVMT-Insight
## Moteur RAG hybride sur les publications financières des sociétés cotées (Bourse de Tunis)

---

### 1. Fiche d'Identité du Projet

- **Nom du Projet :** `BVMT-Insight`
- **Membres de l'Équipe :**
  1. *[Nom Prénom — Lead Data / Retrieval]*
  2. *[Nom Prénom — Lead Backend / MLOps]*
  3. *[Nom Prénom — Lead Frontend / Infra]* (si trinôme)
- **Dépôt GitHub :** `https://github.com/<organisation>/bvmt-insight`
- **Branche principale :** `main` (protégée) — branches `feature/*`, Conventional Commits

---

### 2. Cadrage du Problème Métier

#### 2.1 Persona & Contexte
- **Utilisateur visé :** Analyste financier / gérant de portefeuille dans une société de bourse tunisienne.
- **Point de douleur :** Pour comparer 5 à 10 émetteurs, il doit ouvrir à la main des rapports annuels et états financiers de 100 à 250 pages (PDF multi-colonnes) pour retrouver l'endettement net, les engagements hors bilan, les réserves des commissaires aux comptes ou l'évolution du résultat d'exploitation sur 5 exercices. Une comparaison prend plusieurs heures et reste sujette à erreur de lecture.
- **Limite des approches classiques :** Ctrl+F / Elasticsearch seuls échouent sur (a) les synonymes comptables (« endettement net » ≈ « dettes financières nettes »), (b) les tableaux multi-lignes où le chiffre et son libellé sont éloignés, (c) les questions croisées multi-documents / multi-années. Un filtre SQL ne couvre pas le texte non structuré (notes annexes, rapport des CAC).

#### 2.2 Proposition de Valeur
Interface de recherche augmentée en streaming qui répond à une question financière, **cite le document, l'exercice et la page** de chaque chiffre, et refuse de conclure si le corpus ne contient pas l'information (Faithfulness ≥ 0,85).

---

### 3. Données & Volumétrie

- **Format des sources :** `[x] PDF multi-colonnes` `[ ] JSON/CSV` `[ ] Tables SQL` `[ ] Markdown` `[x] Images/Scans` (une partie des PDF est scannée → OCR)
- **Volumétrie initiale (PoC S1–S3) :** ~40 documents (≈ 8 sociétés × 5 exercices) → ≈ 10 000 chunks
- **Volumétrie cible (production) :** ≈ 600 documents → ≈ 500 000 chunks
- **Fréquence de mise à jour :** `[x] Batch quotidien` `[ ] Temps réel` `[ ] Statique` (détection des nouvelles publications)
- **Hypothèse à valider :** disponibilité et conditions d'usage des PDF publics (sites des sociétés, BVMT, CMF) — à vérifier avant S2.

---

### 4. Architecture Technique & Composants RAG

| Brique | Choix | Justification |
| :--- | :--- | :--- |
| Parsing | PyMuPDF + pdfplumber (tables) ; OCR Tesseract si scan | Conserver la structure des tableaux |
| Chunking | `[x] Parent-Document / Hierarchical` — enfant 128 mots (overlap 16), parent 512 mots par page ; **tableaux = chunks dédiés** (Markdown) | Précision de retrieval + contexte riche pour le LLM |
| Embeddings | `BAAI/bge-m3` (dim 1024) | Multilingue FR/AR, dense + sparse, open source |
| Base vectorielle | `[x] Qdrant` | Recherche hybride native (dense + sparse), filtres payload (société, exercice, type), HNSW Cosine, simple en Docker |
| Retrieval | Hybride dense + BM25, fusion RRF → Top-20 | Couvre sémantique **et** termes exacts (chiffres, sigles) |
| Reranker | `BAAI/bge-reranker-v2-m3` (Cross-Encoder) → Top-5 | Gain de précision avant génération |
| LLM | Claude (API) pour le PoC ; Mistral-7B via vLLM en option locale | Qualité FR + citations ; option souveraine |
| API / Front | FastAPI async + Pydantic v2, SSE ; React | Streaming, validation stricte |
| Observabilité | Langfuse (traces par étape) ; Redis (cache sémantique) | Should Have |

---

### 5. Métriques Quantitatives & SLAs

| Métrique | Définition / Outil | Objectif (KPI) |
| :--- | :--- | :---: |
| **Recall@10** | Document de vérité dans le top-10 (jeu de 60 questions annotées) | ≥ 85 % |
| **Recall@5 (post-rerank)** | Idem après reranking | ≥ 80 % |
| **NDCG@10** | Qualité du classement | ≥ 0,70 |
| **Faithfulness (Ragas)** | Absence d'hallucination non sourcée | ≥ 0,85 |
| **Answer Relevance (Ragas)** | Adéquation à la question | ≥ 0,80 |
| **Context Recall (Ragas)** | Contexte récupéré couvre la vérité terrain | ≥ 0,80 |
| **TTFT** | Premier token en streaming | < 800 ms |
| **Latence E2E P95** | Complétion totale | < 3,5 s |

*Valeurs = hypothèses de départ, à recalibrer sur le premier benchmark (S3).*

---

### 6. Risques & Garde-fous

| Risque | Mitigation |
| :--- | :--- |
| Hallucination de chiffres | Prompt strict : « Si l'information n'est pas dans les extraits, répondez que le corpus ne permet pas de conclure » ; citation obligatoire (doc, exercice, page) ; contrôle Faithfulness |
| Erreur d'extraction de tableaux | Chunks tableaux dédiés + échantillon vérifié à la main ; fallback OCR |
| Mélange de sociétés / exercices | Métadonnées + filtres payload (`societe`, `exercice`) |
| Fuite de secrets | `.env` hors Git, `.env.example` seul versionné, `.gitignore` étanche |
| Exposition réseau | Qdrant sur réseau Docker interne, ports liés à `127.0.0.1` |
| Données non publiques / PII | Corpus limité aux documents publics ; filtrage PII avant indexation si besoin |
| Usage comme conseil en investissement | Avertissement UI : outil d'aide à la lecture, pas une recommandation |
