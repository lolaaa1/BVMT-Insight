# Benchmark retrieval

**Objectif :** comparer dense, sparse/BM25, RRF et reranker sur les questions réellement évaluées.

**Corpus évalué :** bvmt_chunks

**Nombre de questions mesurées :** 15

Ces résultats proviennent d'exécutions réelles.
Les cellules « indisponible » ne représentent aucun chiffre estimé.

## Résultats mesurés

| Collection | Mode | Hit@1 | Hit@5 | MRR@5 | NDCG@5 | Latence moy. ms | P95 ms | État |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| bvmt_chunks | Dense | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 441.11 | 2958.44 | Mesuré |
| bvmt_chunks | Sparse | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.02 | 7.08 | Mesuré |
| bvmt_chunks | Hybrid RRF | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 196.78 | 223.65 | Mesuré |
| bvmt_chunks | Hybrid Reranker | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 37626.40 | 66965.29 | Mesuré |

## Interprétation

Ne comparer que les configurations présentes dans cette table.
Un mode marqué indisponible n'a pas été mesuré.
