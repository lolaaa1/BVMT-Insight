# Choix de la base vectorielle — Qdrant

| Critère | Qdrant | Milvus | pgvector |
| :--- | :--- | :--- | :--- |
| Hybride dense + sparse natif | Oui | Oui | Partiel (via tsvector, à assembler) |
| Filtres payload (société, exercice) | Excellents, intégrés à HNSW | Bons | SQL, bons mais index moins performant à grande échelle |
| Simplicité Docker (1 conteneur) | Oui | Non (plusieurs services) | Oui |
| Volumétrie cible (≈ 500 k chunks) | Largement suffisant | Surdimensionné | Suffisant |

**Décision : Qdrant.** Hybride natif, filtrage par métadonnées strict, déploiement léger, API gRPC rapide.
**Compromis assumé :** pas de jointures SQL ; les ratios structurés (US-13) passeront par une base relationnelle séparée si besoin.
