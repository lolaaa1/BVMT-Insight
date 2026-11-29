# BVMT-Insight: standing rules
Project: hybrid RAG on BVMT (Tunis Stock Exchange) financial PDFs, French + Arabic + scanned. Graded university project (M2 AI-BD_BI); answer the user in French, code and identifiers in English, docs/ in French.

- Windows 11, CPU only. Always use the project venv: .venv\Scripts\python.exe -m ruff check . and .venv\Scripts\python.exe -m pytest -q
- Qdrant server pinned to v1.9.0, qdrant-client==1.9.2: no query_points, no server-side fusion. Hybrid fusion is client-side (rank-bm25 BM25Okapi + RRF k=60).
- Retrieval pipeline (professor's spec): dense Top-20 + BM25 Top-20 -> RRF k=60 -> Top-20 -> CrossEncoder BAAI/bge-reranker-base -> Top-5. Keep class HybridRAGEngine and its method names (dense_search, sparse_search, reciprocal_rank_fusion, rerank, search_hybrid_and_rerank).
- Deliverables: rag_hybrid_poc.py (root), app/services/rag_engine.py, data/benchmark_golden.json (>= 15 human-validated triplets), docs/fiche_evaluation_ia.md (professor's 5-section template).
- Embeddings default paraphrase-multilingual-MiniLM-L12-v2 (switchable to BAAI/bge-m3 via .env). Never hardcode the vector dimension.
- NEVER invent benchmark numbers or sample data. Metrics come from real runs, reported honestly even if below target.
- Never commit .env, secrets or raw PDFs. Do not git push. Small Conventional Commits on feature/* branches from develop.
- Add unit tests with every module (mock LLM, OCR, Qdrant, models).