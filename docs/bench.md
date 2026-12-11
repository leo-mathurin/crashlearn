# Banc d'évaluation commun et classement des pilotes (E-59)

Quatre pilotes, plusieurs pistes par pilote, deux GPU : sans un banc commun, deux résultats ne se comparent pas, et on ne peut pas dire quelle piste gagne. Ce banc fixe les courses, les indicateurs, le score et la règle d'abandon des pistes. Il est figé **avant** ses premiers résultats (2026-12-03). Un changement crée une nouvelle version du banc (`BENCH_VERSION`), sans jamais réécrire l'ancienne.

## Le banc v1

Chaque candidat court les 195 courses de `evaluate_drivers.py --variants`, seeds 0, 1 et 2 :

| Partition | Circuits | Conditions | Courses | Dans le score |
|---|---|---|---:|---|
| `train` | les 15 circuits d'entraînement | nominal | 45 | non |
| `validation` | les 4 circuits de validation | les 6 conditions ([évaluation](weather.md#évaluation)) | 72 | oui |
| `variant` | les 26 circuits modifiés d'E-60 ([circuits modifiés](tracks.md#circuits-modifiés-e-60)) | nominal | 78 | oui |

Le score ne lit que les **150 courses inédites**. Les circuits d'entraînement récompensent un pilote qui les a appris par cœur, le défaut de l'ancien driver2 (E-18, E-60) : ils restent affichés, à titre indicatif. Le test scellé n'en fait jamais partie.

« Inédites » veut dire : jamais vues **à l'entraînement**. Les 4 circuits de validation ont pourtant pu servir à **choisir** un candidat ou ses réglages : driver1 (ablation de la progression et plafond de 4,75 m/s, memlog du 2026-11-19), et le PBT de driver4 (#39), qui sélectionne ses agents sur les arrivées en validation. Pour ces candidats, le score sur la partition `validation` est optimiste et n'est pas une mesure de généralisation au sens strict. Les circuits modifiés (`variant`) ne servent à aucun entraînement, mais 20 des 26 dérivent des circuits de validation : un réglage choisi sur la validation peut aussi les favoriser. Seuls Norisring et ses variantes échappent à toute sélection ; la vraie mesure reste le test scellé.

À venir : un tournoi interne à plusieurs voitures dès que le champion (driver4) existe. Il entrera dans une version 2 du banc.

## Les indicateurs

| Indicateur | Définition |
|---|---|
| Arrivées inédites | Part des 150 courses inédites finies (`FINISHED`). DNF et TIMEOUT comptent comme des échecs |
| Chrono / scripté | Médiane du temps total du candidat divisé par celui du scripté, sur les courses inédites que **tout son palier** et le témoin scripté ont finies (voir le score). ×0,80 : 20 % plus rapide. Le nombre de courses mesurées est affiché à côté |
| Météo | Arrivées sur les 60 courses perturbées (faible adhérence, bruit LiDAR, forte pluie, météo changeante, marge stricte) |
| Variantes | Arrivées sur les 78 courses des circuits modifiés |
| Abandons | Courses inédites non finies, par circuit (les trois plus fréquents dans le tableau) |

## Le score

**Les arrivées d'abord, puis le temps**, comme le classement d'une course au tournoi.

1. On trie les candidats par taux d'arrivée sur les courses inédites.
2. Le meilleur candidat restant ouvre un palier. Tous ceux à **5 points** d'arrivée ou moins de lui y entrent.
3. Dans un palier, le chrono médian rapporté au scripté départage : le plus rapide passe devant. Ce chrono se mesure sur les mêmes courses pour tous les membres du palier, celles que **tous** ont finies. Sinon, un candidat qui ne finit que les circuits faciles obtiendrait un meilleur ratio : c'est le biais qu'E-18 évitait déjà en comparant deux bras sur leurs courses communes (relecture de #42, 2026-12-08). Seul dans son palier, un candidat garde le chrono de toutes ses courses finies.
4. On recommence avec les candidats restants.

Pourquoi 5 points : sur 150 courses, un taux d'arrivée de 90 % a un écart type d'environ 2,5 points. En dessous de deux écarts types, une différence d'arrivées est du bruit, et la vitesse devient le critère qui compte. Au-delà, la fiabilité l'emporte, quelle que soit la vitesse : un pilote qui abandonne ne marque rien au tournoi.

Un candidat à qui il manque des courses du banc est listé, mais pas classé.

## Classer en une commande

Un fichier de résultats par candidat, nommé comme le candidat. Le témoin scripté sert de référence pour les chronos :

```bash
uv run python scripts/evaluate_drivers.py --scripted --variants --output runs/bench/scripted.json
uv run python scripts/evaluate_drivers.py --submission submission/driver1 --variants --output runs/bench/driver1.json
uv run python scripts/evaluate_drivers.py --run-dir runs/<run> --variants --output runs/bench/<candidat>.json

uv run python scripts/leaderboard.py --reference runs/bench/scripted.json runs/bench/*.json \
    --output runs/bench/leaderboard.md --wandb
```

`leaderboard.py` affiche le classement en Markdown, l'écrit avec `--output`, et l'envoie avec `--wandb` comme table `leaderboard/bench-v1` du projet W&B partagé ([W&B](experiments.md#wb)). Les fichiers bruts se publient comme toute campagne (`results_artifact.py publish`, [résultats bruts](experiments.md#résultats-bruts)).

Un livrable se classe dans sa forme livrée (`--submission`) : c'est l'agent ONNX qui court au tournoi, post-traitements compris.

## La règle d'abandon des pistes

Une piste (une recette d'entraînement, un algorithme, une option) se compare à **la référence de son rôle**, c'est-à-dire le meilleur candidat actuel pour le même pilote. On utilise `compare_arms.py`, avec au moins 3 seeds d'entraînement par bras :

```bash
uv run python scripts/compare_arms.py docs/results/<campagne> --pair <piste> <référence>
```

La règle d'abandon ne lit que les courses **nominales** inédites (le protocole d'E-18, repris par `compare_arms.py`), alors que le score du banc compte aussi la météo. Ce sont deux questions différentes : la règle d'abandon demande si une piste apprend mieux que sa référence, à conditions égales, avec un intervalle de confiance par seed ; le banc demande quel pilote livrer, dans les conditions du tournoi. Une piste qui passe la règle peut donc perdre au banc à cause de la météo : c'est le banc qui décide du livrable.

La colonne « Suite » applique la règle :
- **poursuivre** : la piste est plus fiable (intervalle d'arrivée au-dessus de 0), ou plus rapide sans être moins fiable ;
- **arrêter** : tout autre verdict, y compris « non concluant ». La piste est notée dans le memlog avec ses chiffres, puis abandonnée ;
- **compléter** : moins de 3 seeds, aucune conclusion possible.

Une piste qui passe la règle est ensuite classée sur le banc complet, et devient la nouvelle référence de son rôle si elle prend la tête.
