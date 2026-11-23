# Pitch Flash-Audit — 3 minutes + 1 minute de Q&A

**[0:00–1:00] Problème & persona**
« Notre utilisateur est un analyste dans une société de bourse tunisienne. Pour comparer des émetteurs cotés à la BVMT, il ouvre à la main des rapports de 100 à 250 pages, avec des tableaux multi-lignes, pour retrouver l'endettement net ou les engagements hors bilan. Plusieurs heures par comparaison, avec un risque d'erreur. Ctrl+F échoue : les termes comptables varient, et le chiffre est loin de son libellé dans les tableaux. »

**[1:00–2:00] Architecture**
« Pipeline : parsing PDF avec tableaux traités à part, chunking parent-document, embeddings bge-m3, Qdrant en recherche hybride dense + BM25 fusionnée par RRF. Top-20, puis reranker Cross-Encoder pour garder 5 passages. Génération en streaming SSE avec citation obligatoire du document, de l'exercice et de la page. Qdrant car hybride natif et filtres par société et exercice. »

**[2:00–3:00] Métriques & backlog**
« Cibles : Recall@10 ≥ 85 %, Faithfulness Ragas ≥ 0,85, TTFT < 800 ms, P95 < 3,5 s, mesurées sur 60 questions annotées. Must Have : ingestion, Qdrant, retrieval hybride + reranking, API FastAPI Pydantic v2, streaming SSE, interface React, CI GitHub Actions, Docker multi-stage. Garde-fou : si le corpus ne permet pas de conclure, le système le dit. »

**[3:00–4:00] Q&A — réponses prêtes**
- *Pourquoi pas un RAG naïf ?* Les chiffres exacts exigent BM25 + dense, et le reranker réduit le bruit des tableaux.
- *Pourquoi Qdrant ?* Hybride natif + filtres payload, un seul conteneur.
- *Comment mesurez-vous les hallucinations ?* Ragas Faithfulness + citations vérifiables page par page.
- *Risque principal ?* Extraction des tableaux : chunks dédiés + contrôle manuel sur échantillon.
