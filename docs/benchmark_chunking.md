# Benchmark de chunking (livrable asynchrone Séance 3)

**Objectif :** comparer deux tailles de chunk sur ~10 questions de test.

## Protocole
1. Rédiger 10 questions dans `data/eval/questions.jsonl` (`question`, `expected_doc`, `expected_page`), en vérifiant à la main la bonne page.
2. Ingérer deux fois le corpus :
   ```bash
   python scripts/ingest.py --child-words 128 --overlap 16 --collection bvmt_c128 --recreate
   python scripts/ingest.py --child-words 256 --overlap 32 --collection bvmt_c256 --recreate
   ```
3. Mesurer : `python scripts/benchmark_chunking.py --collections bvmt_c128 bvmt_c256`

## Résultats (à compléter avec les vrais chiffres)
| Configuration | Hit@5 | MRR | Nb de points | Observations |
| :--- | :-: | :-: | :-: | :--- |
| Enfant 128 mots / overlap 16 | _ | _ | _ | |
| Enfant 256 mots / overlap 32 | _ | _ | _ | |

## Conclusion
_Taille retenue et justification (précision vs contexte, impact sur les tableaux)._
