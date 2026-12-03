# Banc v1 · premier classement des pilotes (E-59)

## Protocole (figé le 2026-12-03, avant le premier classement)

**Question.** Où en sont nos pilotes sur le [banc commun](../../bench.md), avec le score fixé d'avance ? Ce classement sert de point de départ : chaque nouvelle piste se compare ensuite à la référence de son rôle.

**Candidats.**

| Candidat | Source | Courses à faire |
|---|---|---|
| `scripted` | le témoin scripté, référence des chronos | 195 |
| `driver1` | `submission/driver1`, tel que livré | 195 |
| `driver2` | `submission/driver2`, l'ancien modèle | 195 |
| `h1-seed0` à `h1-seed4` | les runs `h1` d'E-57 | aucune : leurs fichiers couvrent déjà le banc v1 |

Les fichiers d'E-60 ne suffisent pas pour les trois premiers : ils n'ont que les 135 courses nominales, sans les 60 courses perturbées de la validation.

**Lecture, fixée d'avance.** Le score de `docs/bench.md`, appliqué tel quel : les arrivées sur les 150 courses inédites, puis le chrono médian rapporté au scripté pour départager deux candidats à 5 points ou moins. Les runs `h1` donnent la référence du rôle de driver2 pour E-70 : la seed la mieux classée devient le candidat `h1` de ce rôle.

**Où.** Sur la station de Léo. Trois candidats sur 195 courses, en CPU, chacun dans son terminal :

```bash
mkdir -p docs/results/bench-v1
uv run python scripts/evaluate_drivers.py --scripted --variants --output docs/results/bench-v1/scripted.json
uv run python scripts/evaluate_drivers.py --submission submission/driver1 --variants --output docs/results/bench-v1/driver1.json
uv run python scripts/evaluate_drivers.py --submission submission/driver2 --variants --output docs/results/bench-v1/driver2.json
```

Puis le classement et la publication :

```bash
uv run python scripts/results_artifact.py fetch docs/results/e-57
cp docs/results/e-57/h1-seed*.json docs/results/bench-v1/
uv run python scripts/leaderboard.py --reference docs/results/bench-v1/scripted.json \
    docs/results/bench-v1/*.json --output docs/results/bench-v1/leaderboard.md --wandb
uv run python scripts/results_artifact.py publish docs/results/bench-v1
```

Committer `SHA256SUMS`, `leaderboard.md` et ce README complété.

## Résultats

À venir.
