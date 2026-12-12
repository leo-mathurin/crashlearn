# 8. Ingénierie et reproductibilité

Ce chapitre décrit la chaîne technique qui produit les pilotes : le code, l'environnement d'entraînement, les conventions de qualité, la station de calcul, la traçabilité des résultats, l'export et la remise. Le projet impose de justifier chaque choix par une mesure (section 1.5) : cette exigence n'est tenable que si n'importe quel résultat peut être rejoué et rattaché au code qui l'a produit. La figure 8.1 résume la chaîne.

*Figure 8.1 : chaîne de l'entraînement à la remise.*

```mermaid
flowchart LR
    T["Entraînement<br/>train_ppo.py, GPU"] --> M["Run : manifest,<br/>checkpoints, logs"]
    M --> E["Évaluation<br/>evaluate_drivers.py"]
    E --> R["Résultats bruts<br/>artefact W&B"]
    M --> X["Export ONNX<br/>export_agent.py"]
    X --> S["submission/driverN/"]
    S --> V["Contrôles : vérificateur officiel,<br/>processus partagé, provenance"]
    V --> P["Pull request, CI"]
    P --> G["main (GitHub)"]
    G --> Q["Miroir automatique<br/>dépôt Epitech"]
```

## 8.1 Architecture du dépôt

Le dépôt sépare le simulateur fourni, le code de l'équipe, les points d'entrée en ligne de commande et les livrables (tableau 8.1).

*Tableau 8.1 : organisation du dépôt (`README.md`).*

| Dossier | Contenu |
|---|---|
| `vendor/simulation/` | simulateur officiel, copie unique et non modifiée ; l'origine et le hash de l'archive sont dans `vendor/PROVENANCE.md` |
| `src/crashlearn/` | package de l'équipe : environnement, récompense, features, historique, météo, circuits, pilote scripté, évaluation, suivi des runs, export |
| `scripts/` | points d'entrée : entraînement, évaluation, export, contrôles de livraison, enregistrement de replays |
| `submission/` | livrables : un dossier par pilote (`driver1`, `driver2`, …) avec `agent.py`, `model.onnx`, `model.onnx.data` et `export.json` |
| `tests/` | tests Pytest : contrat du simulateur, environnement, features, historique, export, soumission, circuits |
| `docs/` | documentation technique, memlog, résultats par campagne (`docs/results/`) et le présent dossier |
| `dashboard/` | lecteur web de replays (section 8.8) |
| `docker/` | image d'entraînement GPU (section 8.5) |

Les modules du package se répartissent selon leur rôle (tableau 8.2). Les modules de comparaison de bras, de circuits modifiés et de classement existent sur des branches de travail en attente de fusion au 03/12/2026.

*Tableau 8.2 : modules de `src/crashlearn/`.*

| Module | Rôle |
|---|---|
| `env.py` | environnement `CrashLearnEnv` (section 8.2) |
| `reward.py` | récompense v1 (chapitre 2) |
| `features.py`, `history.py` | observation et mémoire par voiture (section 8.3) |
| `history_env.py` | wrappers `HistoryWrapper` et `FrictionWrapper` |
| `weather.py` | calendrier de météo changeante |
| `map_cache.py` | cache de géométrie des cartes |
| `tracks.py`, `tracks.yaml` | circuits, alias et partitions, source unique |
| `exploits.py`, `exploit_scenarios.json` | catalogue d'exploits et départs de scénario |
| `scripted_driver.py` | pilote scripté de contrôle |
| `evaluation.py` | campagnes de courses et mesures |
| `experiments.py` | manifests, provenance et reprise des runs |
| `export.py` | export ONNX et génération de `agent.py` |
| `variants.py`, `comparison.py`, `leaderboard.py` | circuits modifiés (E-60), comparaison de bras par bootstrap (E-57), classement du banc commun (E-59) |

Les scripts se rangent en quatre familles : entraîner (`train_ppo.py`), évaluer (`evaluate_drivers.py`, `control_race.py`, `confirm_submission.py`), exporter et contrôler (`export_agent.py`, `check_deliverables.py`, `check_shared_process.py`), analyser et archiver (`results_artifact.py`, `reward_scale.py`, `map_exploits.py`, `record_replay.py`).

## 8.2 L'environnement et ses wrappers

`CrashLearnEnv` adapte le simulateur officiel à l'interface **Gymnasium**, la bibliothèque standard d'environnements d'apprentissage par renforcement en Python. Il fixe l'observation, l'action, la récompense et les fins d'épisode décrites au chapitre 2. Il pilote une voiture apprenante (`ego_id`) et fait conduire les autres par une politique d'adversaire. Le simulateur est un singleton du processus : un seul environnement peut être ouvert à la fois, d'où un processus par travailleur à l'entraînement.

Un **wrapper** est une couche qui entoure un environnement pour en modifier le comportement sans toucher à son code. Le projet en utilise plusieurs :

- `HistoryWrapper` empile les quatre dernières observations. Il copie la première observation de l'épisode dans les quatre emplacements, comme le fait `agent.py` au tournoi, au lieu de les remplir de zéros comme `VecFrameStack` de Stable-Baselines3 ;
- `FrictionWrapper` ajoute `friction_current` en entrée, pour une mesure seulement : un tel modèle ne s'exporte pas ;
- `ScenarioStarts` fait partir une part des épisodes d'un scénario du catalogue d'exploits.

Le simulateur du 18/09 fige la friction et le bruit LiDAR. Comme `vendor/` ne change pas, `CrashLearnEnv` applique lui-même la météo : un calendrier de segments constants de 5 à 40 s, tiré par seed, dont la friction et le bruit restent dans les plages du sujet (`docs/weather.md`). Le flux aléatoire de l'évaluation est distinct de celui de l'entraînement, de sorte que les courses d'évaluation à météo changeante ne sont jamais vues à l'entraînement. Le chargement de la géométrie d'une carte coûtait 0,341 s à chaque réinitialisation ; un cache de deux cartes par processus le ramène à environ 0,0003 s, avec des trajectoires identiques bit à bit (memlog du 09/11/2026). Les travailleurs de l'entraînement sont répartis de façon fixe, un circuit par travailleur (`--fixed-map-workers --n-envs 15`).

## 8.3 Features partagées entre l'entraînement et l'inférence

L'observation brute du simulateur est transformée en vecteur de 126 valeurs par une fonction unique (`src/crashlearn/features.py`, `docs/features.md`). Cette fonction est utilisée par l'environnement à l'entraînement, puis recopiée dans chaque `agent.py` livré. Une divergence entre ces deux calculs ferait conduire le réseau sur des entrées qu'il n'a jamais vues, sans erreur visible. Trois dispositions l'évitent :

- le module n'importe que NumPy, car `agent.py` ne peut importer que NumPy, ONNX Runtime et `os` ; un test le vérifie avec la liste de modules du vérificateur officiel ;
- l'export vérifie l'accord entre les sorties du modèle PyTorch et celles du modèle ONNX (section 8.7) ;
- la lecture est tolérante : une clé absente, `None` ou non finie prend une valeur neutre, et un rayon manquant vaut 15 m. Au tournoi, une exception dans `agent.py` vaut un abandon.

L'historique des observations suit la même logique (`docs/history.md`). Il est indexé par la voiture (`agent_id`), jamais stocké sur l'instance d'`Agent`, car le déroulement du tournoi est inconnu : une instance pourrait servir plusieurs voitures. Un nouvel épisode est détecté dès que le compteur de pas n'est pas le suivant de celui de la voiture, ce qui couvre aussi le dry-run du chargeur officiel.

## 8.4 Conventions de développement et intégration continue

Le travail est organisé en branches courtes. Chaque modification passe par une *pull request* vers `develop`, relue et approuvée par un autre membre ; `main` reçoit les jalons validés. Les messages de commit suivent les **Conventional Commits** (`feat:`, `fix:`, `docs:`…), un format normalisé de message vérifié automatiquement, avec un titre de 100 caractères au plus.

L'**intégration continue** (CI) est l'exécution automatique de contrôles à chaque modification proposée. Le workflow `ci.yml` lance trois jobs, **Ruff**, **Pytest** et **Training and ONNX** ; trois autres workflows vérifient les messages de commit, le dashboard et le miroir de remise (tableau 8.3).

*Tableau 8.3 : contrôles automatiques (`.github/workflows/`).*

| Job | Contrôles |
|---|---|
| Ruff | formatage et analyse statique avec Ruff, vérification des types avec ty, dans un environnement léger sans PyTorch |
| Pytest | contrôle de provenance des modèles livrés (`check_deliverables.py`), puis tests, hors tests lents et GPU |
| Training and ONNX | dans l'image CPU du tournoi : vérificateur officiel sur chaque pilote, contrôle en processus partagé, mode Grand Prix, entraînement court, reprise, export et comparaison sur observations réelles |
| Commitlint | titre de la pull request et chaque commit, selon la configuration conventionnelle sans réglage maison |
| Dashboard | lint, formatage, types, tests et construction du lecteur de replays, déclenché par les changements du dossier `dashboard/` |
| Epitech mirror | copie des branches et des tags vers le dépôt de remise (section 8.10) |

Le job « Training and ONNX » est le seul à entraîner, reprendre et exporter un agent : le job Pytest n'a pas PyTorch. Il vérifie aussi que chaque `agent.py` livré est bien le code généré par l'exportateur. Les versions de tous les outils sont épinglées dans `uv.lock`, et la CI échoue si ce fichier n'est plus aligné sur `pyproject.toml`. Les hooks Git locaux (`pre-commit`) rejouent les mêmes commandes que la CI, pour qu'aucune dérive de version ne soit possible entre un poste et le serveur.

## 8.5 Station de calcul et image Docker

Les entraînements longs tournent sur une station Ubuntu Server dotée d'un Ryzen 7 7800X3D, de 32 Go de mémoire et d'une carte NVIDIA RTX 5070 de 12 Go (`docs/station-gpu.md`, contrôle du 28/09/2026). C'est l'unique machine GPU du projet (section 9.1). L'accès se fait par SSH.

L'environnement d'exécution est une image **Docker**, c'est-à-dire un conteneur qui fige le système, les bibliothèques et leurs versions. La construction se fait en deux couches. La première est l'image officielle du simulateur, qui installe PyTorch en version CPU et les versions d'ONNX imposées pour le tournoi. La seconde, `docker/Dockerfile.gpu`, remplace uniquement PyTorch par sa version CUDA (2.13.0) et ajoute Gymnasium, Stable-Baselines3 et W&B à versions exactes. Le build vérifie que les versions d'ONNX (1.22.0) et d'ONNX Runtime (1.29.0) n'ont pas changé : le modèle exporté s'exécute ainsi avec les mêmes outils que ceux du tournoi.

Le choix du GPU repose sur une mesure. Sur un banc d'un million d'interactions du simulateur réel, le débit passe de 3 699 interactions par seconde sur CPU à 6 088 sur CUDA, et le banc CUDA finit déjà trois circuits (memlog du 09/11/2026). Sur un petit PPO d'essai (CartPole), le CPU est environ deux fois plus rapide que le GPU, ce qui montre que l'avantage du GPU dépend de la taille du réseau et de l'environnement. Le budget de la campagne E-18 a été fixé avant son premier run : 5 000 000 d'interactions demandées, 5 007 360 après arrondi par Stable-Baselines3, pour chacun des dix runs.

## 8.6 Runs reprenables, manifests et provenance

Un entraînement de plusieurs heures sur une machine partagée doit survivre à une interruption. Chaque run écrit un **manifest**, un fichier qui enregistre ses paramètres et son déroulement (`docs/experiments.md`, `src/crashlearn/experiments.py`) :

- l'identifiant du run, le commit du code, les empreintes du simulateur, des features, de l'historique et de la récompense, les versions des bibliothèques, la graine et la configuration ;
- les tentatives successives, leurs durées et leurs checkpoints de départ ;
- le hash du modèle final et de chaque checkpoint.

Le manifest est écrit avant le calcul, puis à la fin, y compris après une erreur ou un signal d'arrêt. Une **reprise** recharge les poids et l'optimiseur du dernier checkpoint. Elle refuse tout changement de graine, de prétraitement, de récompense ou de distribution d'entraînement : modifier l'un d'eux impose un nouveau run, pour que la mesure d'une modification ne se mélange pas à une reprise. La reprise ne reproduit pas un run ininterrompu bit à bit, car l'état aléatoire des environnements et le déroulement partiel ne sont pas restaurés. Le projet distingue aussi une **dérivation**, transformation sans interaction supplémentaire d'un modèle appris (masquage de la progression, plafond de vitesse, mise à zéro des poids adversaires), dont le manifest conserve la source et la transformation.

Le contrôle de provenance, `scripts/check_deliverables.py`, relie chaque modèle livré à son origine (`docs/remise.md`). Il lit les hashes dans `export.json` et dans les manifests, sans en fixer aucun, et il échoue si :

- un fichier livré manque, est un pointeur Git LFS ou diffère de son hash ;
- l'export n'est pas propre (`dirty` différent de `false`) ;
- le modèle source ou ses ancêtres n'ont pas de manifest avec commit, configuration et graine ;
- aucune campagne de résultats ne cite le modèle.

Ce contrôle a des limites, que `docs/remise.md` documente. Les 14 manifests existants au 12/11/2026 notent `dirty: null`, car l'image d'entraînement n'avait pas Git : « relié à son commit » signifie alors « relié au commit déclaré ». Le lien avec les résultats est une citation dans un README, non une preuve que les courses brutes appartiennent à ce modèle. Pour vérifier la restauration, `driver1` et `driver2` ont été reconstruits depuis les archives de la station et ré-exportés : `model.onnx` et `model.onnx.data` sont identiques octet par octet aux fichiers livrés. Les pull requests qui livrent un modèle sont fusionnées en *merge commit* plutôt qu'en *squash*, qui effacerait les commits d'entraînement de la branche principale (memlog du 20/11/2026).

## 8.7 Export ONNX et contrôles de livraison

### 8.7.1 Export et parité numérique

**ONNX** est le format ouvert d'échange de réseaux de neurones imposé par le sujet. `scripts/export_agent.py` produit, pour un run, un dossier contenant `agent.py`, `model.onnx`, `model.onnx.data` (les poids, dans un vrai fichier externe) et `export.json` (empreintes et provenance). L'export utilise l'opset 17 et le chemin TorchScript de la version de PyTorch épinglée. L'agent généré embarque les sources NumPy canoniques des features et de l'historique, isole l'historique par voiture et charge le modèle relativement à son propre fichier. Il ne dépend ni de PyTorch ni du dépôt.

La **parité numérique** vérifie que le modèle exporté calcule la même chose que le modèle entraîné : l'export compare les actions normalisées sur 256 entrées à la tolérance de 10⁻⁵, soit environ 6·10⁻⁵ m/s et 4,2·10⁻⁶ rad après conversion. Des essais de course et de prédiction sur des observations réelles complètent ce contrôle.

Un livrable peut aussi borner sa vitesse à la limite du modèle multipliée par `friction_current` puissance k, lu dans `info` (`--friction-exponent`). `driver1` utilise k = 0,5. Seul `agent.py` porte cette borne : le modèle ne change pas.

### 8.7.2 Vérificateur officiel et processus partagé

Le vérificateur fourni par l'école, `verify_submission.py`, charge chaque pilote seul. Il contrôle les imports, la présence du fichier de poids externe et le format des actions. Il ne détecte ni un état global partagé entre deux pilotes, ni une mémoire commune à plusieurs voitures. Au tournoi, tous les `agent.py` sont importés dans un seul processus Python. `scripts/check_shared_process.py` reproduit cette situation : il charge `driver1` à `driver4` avec le chargeur officiel depuis un dossier de travail vide, puis lance trois courses de 600 décisions à quatre voitures sur Austin (E-27). Il vérifie que les fichiers de poids correspondent aux hashes de `export.json`, que les observations et les actions respectent les bornes, et que la mémoire est bien tenue par voiture. Il a été validé en vérifiant qu'il échoue sur un fichier de poids absent, sur un import interdit, sur un état global partagé et sur une mémoire commune. Tant que `driver3` et `driver4` n'existent pas, ils sont remplacés par des copies de `driver1` et `driver2`, et la sortie le signale. Ces courses testent le chargement, non la conduite à plusieurs.

### 8.7.3 Livraison sans Git LFS

Les modèles livrés pèsent moins de 800 Ko : `model.onnx.data` fait 395 296 octets pour `driver1` et 782 352 octets pour `driver2`, et `model.onnx` moins de 3 Ko (mesure du 12/11/2026). Ils sont versionnés directement dans Git, sans **Git LFS**, l'extension qui stocke les gros fichiers hors du dépôt et ne laisse que des pointeurs. Une récupération du rendu qui ne suivrait pas LFS ne trouverait alors que des pointeurs texte à la place des modèles. Le ticket E-36 demandait LFS ; l'intention de ce critère, un modèle intact et prouvable, est tenue par `check_deliverables.py`.

## 8.8 Supervision des entraînements avec Weights & Biases

**Weights & Biases** (W&B) est un service de suivi d'expériences : il enregistre les courbes d'apprentissage et les paramètres de chaque run et permet de les comparer. `train_ppo.py --wandb` y envoie les métriques de Stable-Baselines3. Le mode est hors ligne par défaut : les métriques restent sur la station, et une panne du service n'interrompt pas un run, car les logs CSV sont écrits en parallèle.

Depuis le 12/11/2026, l'équipe dispose d'une entité partagée, `crashlearn`, à laquelle Lucas et Thibaud sont invités, pour comparer les runs à plusieurs sans passer par la station. Les 13 runs hors ligne des campagnes E-18 et E-19 y sont archivés avec leurs identifiants d'origine, sans leurs checkpoints, qui restent sur la station. Le plan académique de W&B est actif depuis le 26/11/2026 (200 Go de stockage).

Les résultats de courses sont tenus à part. Les fichiers bruts de `docs/results/` ne sont pas dans Git : chaque campagne est un **artefact** W&B nommé `results-<campagne>`, c'est-à-dire un ensemble de fichiers versionné par le service. Git garde le README de la campagne, les manifests et un fichier `SHA256SUMS`, qui fixe la version de l'artefact et l'empreinte de chaque fichier. `scripts/results_artifact.py fetch` télécharge un artefact et le vérifie. Ce choix évite de grossir le dépôt de remise avec des données brutes (environ 2 Mo pour E-18 et `driver1`), tout en gardant les résultats vérifiables.

## 8.9 Dashboard 3D de replays

Le dashboard est un lecteur de replays de course, développé en bonus prioritaire (`dashboard/README.md`). Il est écrit en TypeScript avec Three.js pour la scène 3D, rendue par WebGPU si le navigateur l'offre et par WebGL 2 sinon. Bun sert de serveur, de bundler et de lanceur de tests. Il décode dans le navigateur les fichiers `.npz` de l'enregistreur fourni avec le simulateur, dont le format ne change pas. Le bitume vient de la ligne centrale et des largeurs de piste, les murs des pixels occupés de la carte, et la limite d'abandon est calculée comme dans le simulateur : la scène montre ce que le simulateur a vu. Les replays ne sont pas versionnés. `scripts/record_replay.py` les enregistre avec les pilotes de `submission/` et refuse les circuits du test scellé.

Les choix d'interface suivent des mesures. Le flou d'arrière-plan des panneaux a été retiré parce qu'il faisait passer Firefox de 60 à 44 images par seconde. Le décor est placé à au moins 4 m au-delà de la limite d'abandon et dessiné avant la course, pour ne jamais masquer un mur, une voiture ou un rayon LiDAR. Après un essai de Léo, l'interpolation entre les poses du recorder (20 par seconde) est lissée. Les saccades relevées sur sa machine n'ont pas été reproduites sur la station, où le lecteur tient 60 images par seconde : leur cause n'est pas mesurée. Le dashboard a son propre workflow de CI.

## 8.10 Remise sur le dépôt Epitech

La remise est fixée au 7 février 2027 à 23:42 (`docs/remise.md`). Le travail courant reste sur le dépôt GitHub de l'équipe, et le dépôt Epitech en est une copie automatique. Le workflow `mirror-epitech.yml` copie toutes les branches et tous les tags à chaque push, à chaque suppression de branche et toutes les 15 minutes, au moyen d'un secret GitHub contenant un jeton autorisé par l'authentification unique de l'organisation. La copie est atomique et supprime les branches et tags présents seulement sur le dépôt Epitech : ce dernier ne doit jamais être modifié directement. Le jeton expire le 16 février 2027.

L'accès en lecture et en écriture au dépôt a été vérifié pour Lucas (06/10/2026), puis pour Léo et Thibaud (23/10/2026). La procédure du jour de la remise est écrite d'avance : promotion de `develop` vers `main` par pull request et pose d'un tag, vérification de la livraison par `verify_submission.py --grandprix` depuis un clone propre, comparaison de `main` et du tag entre les deux dépôts, puis nouveau clone du dépôt Epitech dans un dossier temporaire et nouvelle vérification, puisque c'est ce que l'équipe pédagogique récupérera.

## 8.11 Synthèse

Le dépôt est organisé autour d'une source unique par savoir : les features, les circuits et leurs partitions et la récompense sont chacun définis une fois, puis réutilisés à l'entraînement et à l'inférence. Les runs sont reprenables, leurs manifests relient chaque modèle livré à son commit, à sa configuration et à ses résultats, et un contrôle automatique refuse une livraison dont la provenance est rompue. L'export ONNX est vérifié par parité numérique, par le vérificateur officiel et par un chargement des quatre pilotes dans un seul processus. Les limites de cette traçabilité sont consignées avec elle, notamment les manifests au statut `dirty` inconnu. La remise s'appuie sur un miroir automatique du dépôt de travail.

---

*Sources : `README.md`, `submission/README.md`, `dashboard/README.md`, `docs/features.md`, `docs/history.md`, `docs/experiments.md`, `docs/station-gpu.md`, `docs/remise.md`, `docs/weather.md`, `docs/bench.md` (branche E-59), `src/crashlearn/` (`env.py`, `history_env.py`, `export.py`, `experiments.py`), `.github/workflows/` (`ci.yml`, `commitlint.yml`, `dashboard.yml`, `mirror-epitech.yml`), `docker/Dockerfile.gpu`, `vendor/PROVENANCE.md`, memlog du 18/09 (CI), du 06/10 (remise sans LFS), du 09/10 (station), du 09/11 (runs reprenables, cache de géométrie, budget), du 12/11 (équipe W&B, résultats bruts, livraison sans LFS, processus partagé, dashboard) et du 20/11/2026 (merge commit).*
