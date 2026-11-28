# Mode de travail

## Branches et pull requests

- `main` est toujours fonctionnelle : on ne pousse pas directement dessus.
- Une branche par tâche : `feat/<sujet>`, `fix/<sujet>`, `eval/<sujet>`, `docs/<sujet>`.
- Chaque branche aboutit à une pull request liée à son issue (`Closes #12`), relue par l'autre membre du binôme avant la fusion.
- La CI (tests backend + build frontend) doit être verte avant la fusion.

```bash
git switch main && git pull
git switch -c feat/irt-difficulte
# ... travail ...
git push -u origin feat/irt-difficulte
# puis ouvrir la pull request sur GitHub
```

## Commits

- Messages en impératif, courts et précis : `Add Rasch model for adaptive difficulty`.
- Travail fait à deux sur le même poste : ajouter en dernière ligne du message
  `Co-authored-by: Prénom Nom <email-lié-au-compte-github>`.

## Avant d'ouvrir une pull request

```bash
cd backend && uv run --group dev pytest -q tests
cd frontend && npm run build
```

Si le changement touche le prompt, la récupération ou le modèle, relancer l'évaluation et joindre le tableau de résultats à la pull request :

```bash
cd backend && uv run python -m eval.run_eval --course <course_id>
```

## Secrets

Les clés (Groq, etc.) vont uniquement dans `backend/.env`, qui est ignoré par Git. Ne jamais les committer.
