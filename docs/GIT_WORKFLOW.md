# Workflow Git de l'équipe

## Branches
- `main` : toujours démontrable, protégée (merge par pull request, CI verte).
- `develop` : intégration continue du travail de l'équipe.
- `feature/<role>-<sujet>` : une branche par tâche, ex. `feature/retrieval-hybrid-rrf`, `feature/mlops-ci`, `feature/front-chat-ui`.

## Commits (Conventional Commits)
`feat:` nouvelle fonction · `fix:` correction · `docs:` documentation · `test:` tests · `chore:` outillage · `ci:` pipeline
Exemples : `feat(ingest): upsert asynchrone par lots de 64` · `fix(chunking): overlap négatif rejeté`

## Pull requests
1. Une PR = une tâche, relue par au moins un autre membre.
2. CI verte obligatoire (Ruff + Pytest).
3. Chaque rôle relit en priorité les PR de son périmètre (voir README).

## Règles de sécurité
- Jamais de `.env`, clé API ou mot de passe dans Git (`.gitignore` déjà configuré).
- Les PDF du corpus ne sont pas versionnés (`data/raw/*` ignoré).

## Premier push (à faire une fois, par Nour — MLOps)
```bash
git init -b main
git add .
git status                  # vérifier : aucun .env, aucun PDF
git commit -m "chore: initial commit — cadrage S1 + ingestion S2"
git remote add origin https://github.com/<organisation>/bvmt-insight.git
git push -u origin main
git checkout -b develop && git push -u origin develop
```
Puis sur GitHub : *Settings → Branches → Branch protection rules* sur `main` : exiger une PR et le check `quality` vert. Ajouter Wissal et Tayssir comme collaboratrices.

## Travail quotidien
```bash
git checkout develop && git pull
git checkout -b feature/retrieval-hybrid-rrf
# ... coder, tester : ruff check . && pytest
git add -p && git commit -m "feat(retrieval): fusion RRF dense + BM25"
git push -u origin feature/retrieval-hybrid-rrf   # puis ouvrir la PR vers develop
```
