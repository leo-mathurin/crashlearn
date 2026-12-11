# E-55 — Test d'installation sur machine vierge

## 1. Informations du test

| Information | Valeur |
|---|---|
| Testeur | Tiziano Denaro |
| Date | 27/11/2026 |
| Système d'exploitation | Windows 11|
| Python | 3.11 |
| Version uv |uv 0.13.8|
| Branche testée | main |
| Commit testé | 7e5deac8|

## 2. Tableau de validation

Statuts :
- ⬜ Non testé
- 🟢 Réussi
- 🟠 Réussi avec difficulté
- 🔴 Échoué

| ID  | Tâche                                                     | Commande / Action                                                                                    | Statut | Blocage  | 
|-----|-----------------------------------------------------------|------------------------------------------------------------------------------------------------------|--------|---|
| T01 | Clonage du dépôt                                          | `git clone`                                                                                          | 🟢     |   |         
| T02 | Installation des dépendances                              | `uv sync`                                                                                            | 🟢     |   |         
| T03 | Smoke test du simulateur                                  | `uv run python scripts/smoke_sim.py --map Austin --steps 200`                                        | 🟢     |   |         
| T04 | Vérification Ruff                                         | `uv run ruff check .`                                                                                | 🟢     |   |         
| T05 | Vérification du formatage                                 | `uv run ruff format --check .`                                                                       | 🟢     |   |         
| T06 | Exécution des tests                                       | `uv run pytest`                                                                                      | 🟢     |   |         
| T07 | Tests longs                                               | `uv run pytest -m slow`                                                                              | 🟢     |   |         
| T08 | Installation des hooks Git                                | `uv run pre-commit install`                                                                          | 🟢     |   |         
| T09 | Vérification des hooks                                    | `uv run pre-commit run --all-files`                                                                  | 🟢     |   |         
| T10 | Vérification commitlint                                   | `uv run pre-commit run commitlint --hook-stage commit-msg --commit-msg-filename .git/COMMIT_EDITMSG` | 🟢     |   |         
| T11 | Installation des dépendances d'entraînement               | `uv sync --group train`                                                                              | 🟢     |   |         
| T12 | Installation du groupe inference                          | `uv sync --only-group inference`                                                                     | 🟢     |   |         
| T13 | Vérification des circuits                                 | `uv run python scripts/track_inventory.py`                                                           | 🔴   | `ERROR: Spa: generated fields out of date`. Cause : fins de ligne converties par Git pour Windows, corrigée par #41 (voir section 3) |         
| T14 | Régénération des données des circuits                     | `uv run python scripts/track_inventory.py --write`                                                   | 🟢     | Contournement à ne pas utiliser : il réécrit `tracks.yaml` avec des empreintes fausses |         
| T15 | Vérification du chargement des circuits                   | `uv run python scripts/check_track_loading.py`                                                       | 🟢    |   | 
| T16 | Contrôler le fonctionnement de la simulation de référence | `uv run python scripts/control_race.py`                                                              | 🟢      |   |
| T17 | Contrôler la simulation avec des paramètres personnalisés | `uv run python scripts/control_race.py --map Austin --cars 4 --seed 1 --output runs/austin.json`     | 🟢      |   |
| T18| Enregistrer des replays de démonstration       | `uv run python scripts/record_replay.py --demo`       | 🟢 |   | 
| T19| Lecteur web local de replay | `cd dashboard && bun install && bun start` | ⬜ | `dashboard/` n'existe pas au commit testé : à tester sur `develop` (Bun 1.4 ou plus) |

## 3. Blocages rencontrés

- **T13** : `track_inventory.py` signale que les 23 circuits ne correspondent plus à leur empreinte SHA-256 (le message ne cite que Spa). La cause : Git pour Windows convertit par défaut les fins de ligne des fichiers texte à la récupération du dépôt (`core.autocrlf=true`), donc les fichiers des circuits de `vendor/` ne sont plus identiques octet pour octet. `--write` (T14) fait disparaître l'erreur en réécrivant `tracks.yaml` avec les empreintes de cette machine, ce qui casse la vérification chez tous les autres et dans la CI : il ne faut ni l'utiliser ni commiter le résultat. Correction : #41 ajoute un `.gitattributes` qui livre `vendor/` sans conversion et le reste du dépôt en fins de ligne Unix.

## 4. Bilan

| Indicateur | Résultat |
|---|---|
| Tâches réussies | 17|
| Tâches réussies avec difficulté | 0|
| Tâches échouées | 1 (T13)|
| Tâches non testées | 1 (T19)|
| Blocages rencontrés | 1|
| Blocages corrigés | 1 (#41)|


### Conclusion

- [x] Le README permet de cloner le projet.
- [x] L'installation fonctionne sur une machine vierge.
- [x] Les commandes de vérification fonctionnent.
- [x] Les hooks Git fonctionnent.
- [ ] Les commandes de gestion des circuits fonctionnent (sous Windows, après #41).

**Résultat du test :** T1 à T15 validés sur `main` (7e5deac), sauf T13. T16 à T18 ont tourné après le pull de `develop` du 02/12 : `control_race.py` et `record_replay.py` n'existent pas sur `7e5deac`. T19 n'est pas testé. #41 est fusionnée le 11/12 : tout est à refaire sur `develop`, en reclonant le dépôt, en notant le commit réel, pour valider T13, T16 à T18 et T19.

**Observations finales :** Le readme est clair et complet, l'installation est simple et rapide. Le test a été réalisé sur une machine sous Windows 11 vierge. Toutes les étapes testées passent, sauf T13 : les fins de ligne converties par Git pour Windows, corrigées par #41. T19 reste à tester.

