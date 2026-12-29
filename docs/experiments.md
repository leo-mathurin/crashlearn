# Entraînements, suivi et reprise

Chaque run garde son identifiant, le commit, les empreintes du simulateur, des features,
de l'historique et de la reward, les versions, la seed et la configuration. Dans Docker,
passer `GIT_COMMIT` et `TRAIN_IMAGE_ID` pour identifier les sources et l'image exécutées,
et `GIT_DIRTY` (`true` ou `false`) : sans git dans l'image, le manifest note sinon
`dirty: null`, et le commit reste déclaré sans garantie d'arbre propre.

```bash
GIT_DIRTY=$(test -z "$(git status --porcelain --untracked-files=no)" && echo false || echo true)
```

```bash
uv sync --locked --group train
uv run python scripts/train_ppo.py --history-depth 1 --seed 0 --timesteps 1000000 \
  --device cuda --output-dir runs/baseline --wandb --wandb-group baseline
```

Le manifest est écrit avant le calcul, puis à la fin, y compris après une erreur ou SIGTERM.
Il distingue les tentatives, leurs durées et leurs checkpoints de départ. Les logs CSV vont
vers `logs/attempt-NNN/progress.csv`. Les checkpoints sont locaux, tous les 100 000 pas par
défaut ; le modèle final est `model.zip`. Les pas sont des interactions agrégées sur les
environnements. SB3 arrondit le budget au prochain rollout complet.

## W&B

`--wandb` est **hors ligne par défaut** : métriques et checkpoints restent sur la station.
Une panne de W&B ne supprime pas les logs CSV et n'arrête pas le run.

L'équipe partagée (E-20, depuis le 12/11/2026) est l'entité `crashlearn` de
l'organisation `crashlearn-org`. W&B s'appelle désormais CoreWeave Forge ; les URL
`wandb.ai` redirigent.

| Projet | Contenu |
| --- | --- |
| [`crashlearn`](https://wandb.ai/crashlearn/crashlearn) | Runs en ligne et leurs checkpoints (6 versions pour le run de contrôle), artefacts [`results-<campagne>`](#résultats-bruts) |
| [`crashlearn-archive`](https://wandb.ai/crashlearn/crashlearn-archive) | Les 13 runs hors ligne de E-18 et E-19, avec les identifiants de leurs manifests : métriques, configuration, console. Sans checkpoints : `wandb sync` annonce leur envoi, mais l'API n'en trouve aucun. Ils restent sur la station. |

- **Accès** : Lucas et Thibaud sont invités par e-mail ; le plan gratuit ne propose que le
  rôle Admin.
- **Station** : la clé d'API `tour-station-crashlearn` est dans `~/.netrc` (droits 600),
  jamais dans Git. Elle expire au bout de 30 jours : la recréer dans les réglages du
  compte, puis `uv run wandb login --relogin`.
- **Plan** : « Academic plan » en essai gratuit jusqu'au 12/12/2026, 100 Go inclus, sans
  moyen de paiement ni paiement à l'usage. Avant la fin de l'essai, Léo demande le plan
  académique par le lien « Apply for free access » de la page Billing de l'organisation,
  sous « Plan summary ».
- **Quota** : avant une campagne, comparer `du -sh` des checkpoints au stockage restant
  (page Billing). Les 13 runs archivés pèsent 5 Mio hors ligne ; tous les checkpoints de
  la station, 2,3 Gio.

```bash
uv run python scripts/train_ppo.py ... --wandb --wandb-mode online --wandb-entity crashlearn
# Runs hors ligne : une fois chacun (wandb marque *.wandb.synced). Un run créé dans Docker
# se synchronise dans la même image et avec les mêmes montages, sinon ses chemins (/runs/...)
# n'existent pas. Ne jamais supprimer un run synchronisé : W&B refuse ensuite son identifiant.
uv run wandb sync --entity crashlearn --project crashlearn \
  runs/baseline/logs/attempt-001/wandb/offline-run-*
```

La reprise en ligne réutilise l'identifiant W&B. Les tentatives hors ligne ont des fichiers
séparés ; ne synchroniser qu'une fois chaque tentative. Les métriques ont le compteur global
d'interactions SB3. Un retour à un checkpoint antérieur peut rejouer une plage de compteurs.

## Reprise après interruption

Garder le même dossier, la même seed, profondeur et le même nombre d'environnements. Le
checkpoint doit être dans ce dossier et correspondre au hash que le manifest a enregistré
pour lui (`checkpoints` pour les checkpoints périodiques, `model_sha256` pour le modèle
final). Les checkpoints sans hash enregistré, par exemple ceux des runs antérieurs à ce
contrôle, ne peuvent pas reprendre. Une modification du prétraitement, de la reward ou du
simulateur est refusée : démarrer un nouveau run pour mesurer cette modification. Un budget
`--timesteps` inférieur ou égal à l'étape du checkpoint est refusé avant toute tentative,
sans modifier le manifest.

```bash
uv run python scripts/train_ppo.py --history-depth 1 --seed 0 --timesteps 2000000 \
  --device cuda --output-dir runs/baseline \
  --resume runs/baseline/checkpoints/ppo_attempt001_1000000_steps.zip --wandb
```

Le modèle recharge les poids et l'optimiseur. L'état aléatoire des environnements et le
rollout partiel ne sont pas restaurés : la reprise ne reproduit pas un run ininterrompu bit
à bit. Les checkpoints périodiques sont pris pendant les rollouts ; le modèle final est
sauvegardé après la dernière mise à jour PPO. Les anciens logs et erreurs restent conservés.

## Adapter un modèle dans un nouveau run

`--initialize-from <model.zip>` copie seulement les poids compatibles : nouvel
optimiseur, nouvelle seed de run et compteur remis à zéro. `--max-speed` borne
la commande de vitesse ; `--random-start` diversifie les départs solo sur les
circuits train. Une reprise doit conserver ces deux réglages.

```bash
uv run python scripts/train_ppo.py --history-depth 1 --seed 0 --timesteps 2000000 \
  --device cuda --n-envs 15 --fixed-map-workers --max-speed 5 --random-start \
  --initialize-from runs/baseline/model.zip --output-dir runs/adaptation
uv run python scripts/ablate_progress.py \
  --run-dir runs/adaptation --output-dir runs/adaptation-without-progress
```

L'ablation produit un modèle d'inférence réactif sans connexions depuis la
progression et les tours. Son manifest distinct conserve la source et la
transformation. Une dérivation ne peut pas reprendre son entraînement ; utiliser
ses poids avec `--initialize-from` pour un nouveau run. Les bornes d'action
enregistrées dans le modèle sont conservées par l'export ONNX.

Ajouter `--max-speed 4.75` à l'ablation pour abaisser aussi la borne de vitesse
d'inférence. Cette option conserve les poids appris et la configuration du run
d'entraînement ; le manifest dérivé enregistre les deux bornes. Le plafond doit
être positif et au plus égal à celui du modèle source.

`--weather` change la friction et le bruit LiDAR en pleine course, et `--nominal-share`
garde une part d'épisodes aux valeurs officielles ([météo](weather.md)). Une reprise doit
garder ces réglages. `--friction-feature` ajoute `friction_current` en entrée, pour une
mesure seulement : un tel modèle ne s'exporte pas. Commande complète dans
[les résultats E-23](results/e-23/README.md#provenance).

## SAC (driver3, E-24)

`--algo sac` entraîne un SAC de Stable-Baselines3 avec la même chaîne que PPO :
environnement, historique, manifest, checkpoints, reprise, W&B, export et évaluation.

```bash
uv run python scripts/train_ppo.py --algo sac --history-depth 4 --seed 0 \
  --timesteps 1000000 --n-envs 8 --device cuda --random-start --weather --max-speed 5 \
  --output-dir runs/e-24/pilot-sac-h4-seed0
```

- **Réglages** (`SAC_CONFIG`) : réseau `[256, 256]` pour l'acteur et les critiques,
  `lr` 3e-4, lots de 256, `tau` 0,005, `gamma` 0,99, entropie réglée automatiquement.
- **Une mise à jour par interaction** (`train_freq` 1, `gradient_steps` -1) : chaque pas
  vectorisé de `n` environnements donne `n` mises à jour. Le GPU aide donc beaucoup plus
  que pour PPO.
- **Mémoire de rejeu** de 300 000 transitions, soit environ 1,2 Go avec 4 observations de
  126 valeurs, observation suivante comprise. `--learning-starts`, 10 000 par défaut, fixe le
  nombre d'interactions collectées avant la première mise à jour.
- **Algorithme enregistré** : le manifest garde `config.algo` et `driver` (`sac-h4`). Les
  anciens manifests sans `algo` sont des runs PPO. Une reprise ou une initialisation refuse
  un autre algorithme.
- **Reprise.** Elle recharge l'acteur, les critiques et leurs optimiseurs, mais pas la mémoire
  de rejeu, qui repart vide.
- **Export.** SAC écrase son action par tanh dans [-1, 1], puis `predict` la ramène aux bornes
  de l'espace d'action. Avec `--max-speed` sous 10 m/s, la borne haute de la vitesse est sous 1.
  `export.DeterministicPolicy` intègre donc cette remise à l'échelle au graphe ONNX, et la
  parité à 1e-5 est contrôlée comme pour PPO.
- **Pas encore pour SAC** :
  - `--friction-feature`, refusé, car la première couche d'un critique lit aussi l'action ;
  - `--progress-blind` (E-57), refusé, car `blind_progress` ne masque que le réseau de PPO ;
  - `ablate_progress.py` et `zero_opponent_weights.py`, qui ne modifient que le
    `mlp_extractor` de PPO et refusent un run SAC.

  Il faudra les adapter avant de livrer driver3.

### Répétition d'action et sonde du critique (E-24)

À 20 Hz, une consigne tenue un seul pas change à peine la vitesse : de 2,00 à 2,48 m/s
pour une consigne de 5 m/s. Le critique de SAC ne distingue donc pas les vitesses, et le
pilote reste vers 2 m/s (diagnostic du 2026-12-09 dans `docs/memlog.md`).

```bash
uv run python scripts/train_ppo.py --algo sac --action-repeat 4 --n-steps-return 3 \
  --gamma 0.98 --history-depth 4 --seed 0 --timesteps 125000 --checkpoint-every 62500 \
  --n-envs 8 --device cuda --random-start --weather --max-speed 5 --output-dir <run>
uv run python scripts/probe_sac.py --run-dir <run> --output <run>/probe.json
```

- **`--action-repeat k`** (1 par défaut, SAC seulement) : chaque décision est tenue k pas
  de 20 Hz (`history_env.ActionRepeat`), avec les rewards additionnées. L'historique
  garde toutes les frames de 20 Hz. `--timesteps` et `--checkpoint-every` comptent alors
  des décisions, soit environ k pas simulés chacune.
- **Même règle à l'inférence** : `ModelPilot` et l'`agent.py` exporté décident aux pas
  multiples de k et tiennent leur consigne entre deux décisions, voiture par voiture
  (`history_env.holds_decision`). Un trou dans les pas, ou un pas inconnu, fait décider
  tout de suite. `export.json` enregistre `action_repeat` ; à k = 1, `agent.py` est
  identique à celui d'avant l'option.
- **`--n-steps-return`** (retour sur n décisions, `n_steps` de SB3) et **`--gamma`**
  (par décision) : réglages SAC enregistrés dans `config`.
- **`scripts/probe_sac.py`** mesure chaque checkpoint sur les circuits **train** seulement :
  - le critique, sur des états fixes tirés du pilote scripté : (Q à 5 m/s − Q à 2 m/s),
    divisé par l'écart entre ses deux têtes, et la vitesse qu'il préfère ;
  - la conduite : une course déterministe par circuit train, départ officiel, nominal,
    2000 décisions au plus.

## Export et contrôle

```bash
uv run python scripts/export_agent.py --run-dir runs/baseline --output-dir submission/driver1
uv run python vendor/simulation/verify_submission.py --submission submission/driver1
```

Le dossier contient `agent.py`, `model.onnx`, `model.onnx.data` et `export.json`. L'agent
embarque les sources NumPy canoniques, isole l'historique par voiture, et charge le modèle
relativement à son propre fichier. Il ne dépend ni de PyTorch ni du dépôt. L'export vérifie
l'accord des actions normalisées à `1e-5` sur 256 entrées et conserve les empreintes des
fichiers produits. La tolérance correspond à `6e-5` m/s et `4,189e-6` rad après conversion.
Les essais de course et de prédiction sur des observations réelles complètent ce contrôle.

`--friction-exponent k` (E-49) borne en plus la vitesse de l'agent à la limite du modèle
fois `friction_current ** k`, lu dans `info` ; `export.json` enregistre la borne. driver1
utilise k = 0,5 ([résultats](results/e-49/README.md)).

`--checkpoint <fichier>` (E-24) exporte un checkpoint de `checkpoints/` au lieu de
`model.zip`, comme `evaluate_drivers.py --checkpoint`. Le fichier doit avoir le hash que le
manifest a enregistré ; `export.json` le note dans `source_model_sha256`, avec
`source_checkpoint`, et `check_deliverables.py` le relie à son run.

Le modèle ONNX utilise l'opset 17 et le chemin d'export TorchScript explicite de la version
PyTorch épinglée. Il conserve les poids dans un vrai fichier externe, même pour les petits
MLP. Les fichiers des modèles livrés se versionnent sans Git LFS (`docs/remise.md`).

## Évaluer et confirmer

```bash
uv run python scripts/evaluate_drivers.py --run-dir runs/baseline --output runs/baseline.json
uv run python scripts/evaluate_drivers.py --scripted --output runs/scripted.json
uv run python scripts/evaluate_drivers.py --submission submission/driver1 --output runs/d1.json
```

`--submission` fait courir un dossier livré, chargé par le loader officiel : c'est l'agent
ONNX qui court, borne de friction comprise. Sous météo, ses trajectoires divergent de
celles du modèle PyTorch ; confirmer un livrable avec lui.

`evaluate_drivers.py` fait courir un run, ou le témoin scripté, sur les 117 courses de la
campagne : nominal sur train et validation, perturbations sur validation, jamais le test.
`--variants` ajoute les 26 circuits modifiés du banc (E-60, [circuits modifiés](tracks.md#circuits-modifiés-e-60)),
en conditions nominales : c'est le [banc commun](bench.md) (E-59), sur lequel
`leaderboard.py` classe les candidats.
Les DNF et TIMEOUT sont des résultats. Le fichier est réécrit après chaque course. Les
perturbations suivent le sujet v1.3.0 depuis E-23 ([conditions](weather.md#évaluation)) ;
les anciens fichiers de 105 courses gardent leurs valeurs, enregistrées course par course.

`confirm_submission.py` fait courir un dossier de soumission sur les quatre circuits de
validation, dans l'image CPU du tournoi, sans Gymnasium ni PyTorch. Une seed de course y
donne la même seed moteur que dans `CrashLearnEnv`. Exemple dans
[les résultats de driver1](results/driver1/README.md).

L'évaluation, l'export et l'ablation refusent un run inachevé, un `model.zip` modifié, ou
des empreintes de features ou d'historique différentes de celles de l'entraînement, même
si la taille des entrées reste identique. Une erreur de fermeture du logger ou des workers
est enregistrée dans le manifest avant la sortie du run.

La CI `Training and ONNX` exécute un entraînement court, une reprise, l'export, la
comparaison sur observations réelles et le vérificateur officiel dans l'image CPU du
tournoi. Elle installe la pile d'entraînement aux versions de `uv.lock`.

## Résultats bruts

Les courses brutes (`.json` de `docs/results/`) ne sont pas dans Git : chaque campagne
est un artefact W&B `results-<campagne>` du projet `crashlearn` ([W&B](#wb)). Git garde le
README, les manifests et `SHA256SUMS`, qui donne la version de l'artefact et l'empreinte
de chaque fichier. Le `.gitignore` refuse les autres `.json` de `docs/results/`.

```bash
uv run python scripts/results_artifact.py fetch docs/results/e-18     # télécharge et vérifie
uv run python scripts/results_artifact.py publish docs/results/e-23   # nouvelle version
```

`publish` envoie tous les `.json` du dossier hors `manifests/` et réécrit `SHA256SUMS` ;
committer ce fichier avec le README qui cite les résultats. `fetch` échoue si un fichier
diffère de `SHA256SUMS`. L'accès demande un compte de l'équipe `crashlearn`.
