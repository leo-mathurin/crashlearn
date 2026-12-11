# Circuits et partitions d'évaluation

La source unique est [`src/crashlearn/tracks.yaml`](../src/crashlearn/tracks.yaml), exposée par le module `crashlearn.tracks`. Aucune autre liste de cartes ne doit exister dans le dépôt : le code d'entraînement et d'évaluation passe par ce module.

```python
from crashlearn import tracks

tracks.train_tracks()  # 15 circuits
tracks.validation_tracks()  # 4 circuits
tracks.canonical_name("Mexico City")  # "MexicoCity"
tracks.final_retraining_tracks()  # 23 circuits, test compris
tracks.sealed_test_tracks(unseal=True)  # test scellé, voir la règle
```

`final_retraining_tracks()` est réservé au réentraînement final après le gel. Sans `unseal=True`, `sealed_test_tracks()` lève `PermissionError`.

## Inventaire

`vendor/simulation/maps/` contient 24 dossiers : les 23 circuits et `examples/`, la carte par défaut quand `set_map` n'est pas appelé. La première archive (`simulation.zip`, 2026-09-08) contenait en plus le doublon `Mexico City/`, retiré par l'archive du 2026-09-18 (voir plus bas). Chaque circuit fournit :

- `<Nom>_centerline.csv` : `x_m, y_m, w_tr_right_m, w_tr_left_m` ;
- `<Nom>_map.png` et `<Nom>_map.yaml` : grille d'occupation, résolution et origine ;
- `<Nom>_DonkeySim_waypoints.txt` ;
- `<Nom>_raceline.csv`, **sauf Montreal et Shanghai**.

Aucun `<Nom>_config.yaml` n'est fourni : le simulateur prend le premier point de la centerline comme pose de départ.

Depuis l'archive du 2026-09-18, les colonnes `w_tr_right_m` et `w_tr_left_m` sont des demi-largeurs **mesurées** par point (`maps/measure_widths.py`), et non plus `1.1, 1.1` partout. Le couloir moyen va de 1,44 m (Montreal) à 2,60 m (Brands Hatch) et varie peu le long d'un tour. Le simulateur s'en sert pour le DNF de sortie de piste : centre de la voiture au-delà de la demi-largeur locale plus `_OFFTRACK_MARGIN_M` (1,00 m dans le code, 0,50 m annoncé par `INSTRUCTIONS.md`). La géométrie de la centerline, et donc le tableau ci-dessous, n'a pas changé.

Le sha256 de chaque fichier est enregistré dans `tracks.yaml`. Deux commandes le contrôlent :
- `uv run python scripts/track_inventory.py` compare le YAML aux fichiers vendorisés et renvoie le code de sortie 1 s'ils divergent ;
- `--write` régénère uniquement les champs `assets` et `geometry_*`.

| Circuit | Partition | Raceline | Longueur (m) | Cap cumulé (rad) | κ p50 | κ p90 | κ max | Virages serrés |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Austin | train | oui | 421.0 | 33.4 | 0.008 | 0.226 | 1.31 | 11 |
| BrandsHatch | train | oui | 356.3 | 19.0 | 0.014 | 0.147 | 0.52 | 1 |
| Budapest | train | oui | 402.6 | 27.5 | 0.011 | 0.217 | 0.77 | 4 |
| Catalunya | train | oui | 416.8 | 29.3 | 0.012 | 0.189 | 1.05 | 5 |
| Hockenheim | train | oui | 359.8 | 23.7 | 0.011 | 0.226 | 1.10 | 4 |
| IMS | train | oui | 293.1 | 6.4 | 0.003 | 0.058 | 0.07 | 0 |
| Melbourne | train | oui | 474.3 | 25.6 | 0.011 | 0.132 | 1.41 | 8 |
| MexicoCity | train | oui | 356.7 | 26.4 | 0.004 | 0.206 | 1.32 | 13 |
| Monza | train | oui | 446.1 | 17.9 | 0.003 | 0.114 | 1.32 | 6 |
| Nuerburgring | train | oui | 446.1 | 29.1 | 0.010 | 0.227 | 0.84 | 3 |
| Sakhir | train | oui | 441.9 | 24.7 | 0.002 | 0.156 | 1.24 | 9 |
| SaoPaulo | train | oui | 344.7 | 25.8 | 0.026 | 0.214 | 0.86 | 7 |
| Sepang | train | oui | 487.0 | 30.8 | 0.006 | 0.193 | 1.02 | 10 |
| Silverstone | train | oui | 457.9 | 28.7 | 0.014 | 0.189 | 1.05 | 4 |
| Zandvoort | train | oui | 387.9 | 29.0 | 0.031 | 0.233 | 0.90 | 1 |
| Montreal | validation | **non** | 285.0 | 23.1 | 0.012 | 0.264 | 1.32 | 9 |
| Sochi | validation | oui | 463.8 | 28.6 | 0.011 | 0.170 | 1.73 | 13 |
| Spielberg | validation | oui | 343.3 | 17.4 | 0.008 | 0.153 | 1.58 | 4 |
| YasMarina | validation | oui | 398.0 | 33.7 | 0.007 | 0.243 | 1.85 | 18 |
| MoscowRaceway | test | oui | 322.8 | 30.3 | 0.007 | 0.321 | 1.25 | 12 |
| Oschersleben | test | oui | 260.7 | 23.9 | 0.005 | 0.293 | 0.70 | 6 |
| Shanghai | test | **non** | 497.6 | 33.5 | 0.004 | 0.168 | 1.73 | 9 |
| Spa | test | oui | 554.4 | 30.4 | 0.010 | 0.170 | 1.61 | 5 |

Les valeurs κ désignent la courbure absolue, en rad/m. Les chiffres exacts se trouvent dans `tracks.yaml`.

## Doublon `Mexico City`

La première archive contenait `Mexico City/`, un doublon exact de `MexicoCity/` : les 5 fichiers avaient un sha256 identique, seul `Mexico City_DonkeySim_waypoints.txt` changeait de nom. Comme ses fichiers restaient préfixés `MexicoCity_`, `set_map("Mexico City")` échouait (`FileNotFoundError`) et `get_available_maps()` renvoyait 24 noms (défaut D4 de l'audit E-10).

L'archive du 2026-09-18 a supprimé ce dossier : `get_available_maps()` renvoie maintenant les 23 circuits. Le nom canonique reste `MexicoCity`, et `Mexico City` est conservé comme **alias de saisie** dans `tracks.yaml`, sans dossier : `canonical_name("Mexico City")` renvoie `"MexicoCity"`.

## Partitions

Les partitions ont été fixées au cadrage, à partir d'un audit statique, puis confrontées à l'arborescence réelle : **aucun écart**, les 23 noms existent avec la même casse.

- **Train (15)** : Austin, BrandsHatch, Budapest, Catalunya, Hockenheim, IMS, Melbourne, MexicoCity, Monza, Nuerburgring, Sakhir, SaoPaulo, Sepang, Silverstone, Zandvoort.
- **Validation (4)** : Montreal, Sochi, Spielberg, YasMarina.
- **Test scellé (4)** : MoscowRaceway, Oschersleben, Shanghai, Spa.

Les métriques géométriques **décrivent** ce découpage, elles ne le justifient pas.
- La validation mêle :
  - un tracé court et dense (Montreal) ;
  - un tracé long (Sochi) ;
  - un tracé peu sinueux (Spielberg, 4 virages serrés) ;
  - le tracé le plus sinueux de l'inventaire (YasMarina, 18 virages serrés).
- Le test est volontairement exigeant :
  - deux tracés courts et denses (MoscowRaceway et Oschersleben, les deux κ p90 les plus élevés) ;
  - deux tracés longs (Shanghai et Spa, Spa étant le plus long de l'inventaire).

Les listes sont recopiées en dur dans `tests/test_tracks.py`. Toute modification de `tracks.yaml` qui déplace un circuit fait donc échouer la CI : **une partition modifiée après coup invalide la mesure de généralisation**, et ce changement relève d'une décision d'équipe.

## Règle du test scellé

- Le test n'est accessible que par `sealed_test_tracks(unseal=True)`. Aucune fonction par défaut ne le renvoie, sauf `final_retraining_tracks()`, réservée au réentraînement final.
- Il est ouvert **une seule fois**, après le gel du **17/01/2027**, pour mesurer le modèle gelé.
- **Aucun ajustement** (hyperparamètres, features, récompense, choix de checkpoint) ne doit ensuite reposer sur ses résultats.
- Une fois consulté, il perd définitivement son caractère inédit : une seconde mesure ne vaut plus comme mesure de généralisation.
- Ne pas lancer de politique sur ces cartes avant le gel, y compris « pour voir ». Le test de chargement (`check_track_loading.py`) se contente de rouler en ligne droite pendant 1 s, sans politique.

## Disponibilité des assets

Montreal (validation) et Shanghai (test) n'ont **pas de raceline**. Aujourd'hui, **aucun composant n'en dépend** :
- la progression et le simulateur n'utilisent que la centerline (`env_simulation.py`, `sim_recorder.py`) ;
- la raceline n'apparaît que dans les outils `maps/convert.py` et `maps/rename.py`.

Si une récompense, une feature ou le replay venait à utiliser la raceline, il faudrait prévoir un repli sur la centerline pour ces deux circuits.

`INSTRUCTIONS.md` cite Monaco en exemple, mais cette carte **n'est pas fournie**. Aucune configuration ne la référence, et `canonical_name("Monaco")` lève `KeyError`.

Chargement réel : `uv run python scripts/check_track_loading.py` enchaîne `set_map`, `reset(num_cars=1)` et 20 décisions à 20 Hz sur chaque nom. Les 23 circuits se chargent. La version pytest est `uv run pytest -m slow tests/test_tracks.py`. Le chargement par le visualiseur (`viz_replay.py`) n'est pas couvert ici.

## Circuits modifiés (E-60)

Nos 4 circuits de test ne s'ouvrent qu'une fois : pour mesurer la généralisation d'ici le gel, et pour faire varier les circuits à l'entraînement, `crashlearn.variants` dérive des variantes des cartes officielles, sans toucher `vendor/`.

Une variante s'appelle `<Base>@<transformation>[+<transformation>...]`, appliquées de gauche à droite : `Sochi@mirror`, `Montreal@mirror+reverse`. On l'utilise comme un circuit officiel : `CrashLearnEnv(maps="Sochi@mirror")` ou `env.reset(options={"map": "Sochi@narrow"})`.

| Transformation | Ce qui change | Image |
|---|---|---|
| `reverse` | On roule dans l'autre sens. Le départ reste sur le premier point, les côtés droit et gauche s'échangent | Identique |
| `mirror` | Le circuit est retourné de gauche à droite : les virages à gauche deviennent des virages à droite | Retournée, origine recalculée pour que chaque pixel garde sa position |
| `narrow` | Les deux demi-largeurs sont multipliées par `NARROW_FACTOR` (0,75) | Redessinée |
| `bend<graine>` | Un virage tiré au sort est resserré (rayon × 0,55 à 0,85) ou élargi (× 1,3 à 2) autour de son centre de courbure, avec des raccords progressifs | Redessinée |
| `section<graine>` | Un tronçon tiré au sort, de 6 à 16 m, est poussé sur le côté de 0,6 à 1,8 m par une bosse douce, nulle à ses deux bouts | Redessinée |

`bend` et `section` ne déplacent la centerline que dans une fenêtre : la boucle reste fermée, les largeurs ne changent pas, et les 15 premiers et derniers mètres (le départ et la grille) ne bougent jamais. Un tirage n'est gardé que si le couloir reste praticable (`variants.check`) : rayon lissé sur 6 m d'au moins 1 m, bord intérieur qui ne se replie pas, piste dans l'image, et aucun tronçon rapproché d'un autre au point que leurs couloirs se touchent. Sinon on passe au tirage suivant de la même graine. Une graine donne toujours le même circuit : `Sochi@bend3` est reproductible, et `Sochi@bend1` à `Sochi@bend50` donnent 50 circuits différents. IMS, un ovale sans virage serré, n'accepte pas `bend`.

Une carte, ce sont trois fichiers cohérents : la centerline (départ, progression, sortie de piste), l'image (LiDAR et contacts avec les murs) et le YAML (résolution, origine). Chaque variante réécrit les trois.

**Le dessin des murs.** Les cartes officielles sont des murs de 3 pixels (0,28 m) sur fond libre, à la distance de la centerline que donnent les largeurs mesurées. `variants.render` redessine ce couloir à partir de la seule centerline et de ses largeurs. Sur les 19 circuits d'entraînement et de validation, les murs redessinés tombent à moins de 0,1 m des murs officiels pour 95 % des pixels (un pixel vaut 0,09 m), et à 0,18 m au pire (test `test_render_reproduces_every_official_map`).

**Génération.** Les fichiers sont produits au premier usage dans `runs/track_variants/v<GENERATOR_VERSION>/maps/<nom>/` (ignoré par git), en une fraction de seconde, de façon reproductible et atomique (plusieurs workers peuvent demander la même variante). Chaque version du générateur a son propre dossier : changer `GENERATOR_VERSION` régénère les variantes sans jamais supprimer un dossier qu'un autre worker est en train de lire. Les anciennes versions peuvent être effacées à la main quand aucun entraînement ne tourne.

**Chargement.** `env_simulation.set_map` construit ses chemins à partir de `_REPO_ROOT/maps/<nom>` puis ne garde que des chemins absolus. `variants.install()`, appelé à l'import de `crashlearn.env`, enveloppe `set_map` : pour un nom de variante, il pointe `_REPO_ROOT` vers le dossier des variantes le temps de ce seul appel.

**Norisring, un circuit réel que l'école n'a pas repris.** Les 23 cartes viennent de la [TUMFTM racetrack-database](https://github.com/TUMFTM/racetrack-database) : chaque centerline en reprend les points un à un, réduits d'un facteur propre à chaque circuit (0,065 pour Montreal à 0,092 pour Budapest). La base compte deux circuits de plus, Norisring et Suzuka.

- **Norisring** est construit comme l'école a construit les autres : départ en (0, 0), couloir de 2,229 m (la largeur médiane de nos cartes), tracé étalé sur 1 726 pixels d'une image de 2 000, centré. À l'échelle médiane (0,0801), ses deux lignes droites parallèles, à 25,8 m l'une de l'autre en vrai, fusionnent en un seul couloir : on l'agrandit à 0,128, la plus petite échelle qui les sépare, soit 294 m au tour, entre Oschersleben et IMS. Le pilote scripté le termine, ainsi que ses variantes. Il s'utilise par son nom, `Norisring`, et accepte les mêmes transformations (`Norisring@mirror`).
- **Suzuka** n'est pas utilisable : son tracé se croise (un pont en vrai). Le simulateur projette la voiture sur le point de centerline le plus proche, sur tout le tour : au croisement, la progression saute de 41 % d'un tour, et la voiture est déclarée en abandon. C'est sans doute la raison de son absence, et celle de Norisring à l'échelle commune : **ni l'un ni l'autre n'a de bonnes chances d'être au tournoi**. Norisring sert donc à mesurer la généralisation sur un vrai circuit inédit.

**Deux usages séparés.** Ils sont déclarés dans le bloc `variants` de `tracks.yaml`.

- **Le banc de test** (`tracks.variant_test_tracks()`, 26 circuits) : Norisring, et les 4 circuits de validation plus Norisring, chacun en `reverse`, `mirror`, `narrow`, `bend1` et `section1`. Aucun pilote ne s'entraîne dessus. `evaluate_drivers.py --variants` les ajoute à la campagne en partition `variant`, en conditions nominales. Premiers résultats : [`results/e-60`](results/e-60/README.md).
- **La randomisation à l'entraînement** (`CrashLearnEnv(track_variants=p)`, `train_ppo.py --track-variants p`) : une part `p` des épisodes tirés sur un circuit d'entraînement roule sur une variante de ce circuit (`tracks.random_train_variant`), avec une graine de 1 à 1 000 pour `bend` et `section`. Les circuits de validation ne sont jamais randomisés. À `p = 0`, la valeur par défaut, l'environnement ne tire rien de plus : les anciennes seeds rejouent à l'identique. Un tirage impossible (IMS n'a pas de virage) roule sur le circuit d'origine. Ce repli ne vaut que pour la randomisation : une variante demandée par son nom (`maps=` ou `options={"map": ...}`) qui n'a pas de tracé praticable lève `UndrivableVariant`.

**Règle.** Un circuit du test scellé ne sert jamais de base (`PermissionError`) : un Spa en miroir serait déjà un regard sur Spa.

## Métriques géométriques : limites

Les champs `geometry_*` sont des **descripteurs géométriques** calculés à partir de la seule centerline. Ce ne sont **pas des mesures de difficulté** : aucun agent n'a encore roulé.

- **Unités :** mètres du **modèle réduit à l'échelle 1:10**, pas du circuit réel. La courbure est en rad/m.
- **Longueur :** périmètre de la centerline fermée.
- **Cap cumulé :** somme des |Δcap| entre segments consécutifs.
- **Courbure en un point :** |Δcap| divisé par la longueur moyenne des deux segments adjacents. Elle est discrète et non lissée, sur un pas d'environ 0,3 m, donc sensible au bruit du tracé. Les maxima (jusqu'à 1,85 rad/m) correspondent à des rayons d'environ 0,54 m, plus serrés que le rayon de braquage minimal de la voiture (≈ 0,74 m) : ils reflètent probablement ce bruit plutôt qu'un vrai virage.
- **Virages serrés :** nombre de séquences contiguës de points où la courbure est ≥ 0,5 rad/m (rayon ≤ 2 m).
  - Ce **seuil est arbitraire** : environ 2,7 fois le rayon minimal de braquage.
  - Un même virage bruité peut être compté plusieurs fois.
- **Non pris en compte :**
  - la largeur de piste, fixe à 2,20 m sur tous les circuits (1,1 + 1,1) ;
  - la friction, tirée aléatoirement par le simulateur ;
  - les adversaires ;
  - les chicanes enchaînées ;
  - les zones de freinage.
- **Aucune validation :** rien ne garantit que ces métriques prédisent la performance d'une politique. Elles ne servent ni à rééquilibrer les partitions ni à choisir un curriculum.
