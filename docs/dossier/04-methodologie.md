# 4. Méthodologie expérimentale

Ce chapitre décrit comment les pilotes sont évalués et comparés : le témoin de référence, les circuits utilisés, la campagne de courses, les circuits modifiés, la règle statistique de décision, le banc commun et la reproductibilité des résultats. Ces méthodes s'appliquent à tous les résultats des chapitres 5 et 6. Elles répondent à un risque central en apprentissage automatique : conclure à une amélioration qui n'existe pas, soit parce que le pilote a été jugé sur des circuits qui ont servi à le régler, soit parce que l'écart observé relève du hasard.

## 4.1 Le pilote scripté, témoin de référence

Le **pilote scripté** est un pilote sans apprentissage, écrit à la main, que nous avons construit pour servir de témoin (ticket E-11, `docs/scripted_driver.md`). Il n'est pas un livrable : le sujet exige des politiques apprises, et ce pilote n'entre ni dans `submission/` ni dans l'export ONNX.

### 4.1.1 Principe

La stratégie, dite **gap follower** (suiveur d'espace libre), n'utilise que l'observation publique, c'est-à-dire le LiDAR :
1. elle ne garde que les rayons situés à ±100° de l'axe de la voiture ;
2. elle élargit chaque obstacle d'une demi-largeur de voiture plus une marge ;
3. parmi les rayons les plus profonds, elle vise celui qui est le plus proche de l'axe.

Le braquage est proportionnel à l'angle visé. La vitesse dépend de la distance libre devant et diminue quand le braquage augmente, avec un plafond de 7 m/s. Un suivi de trajectoire a été écarté : il exigerait la pose de la voiture, que l'observation ne contient pas, et Montreal et Shanghai n'ont pas de ligne de course. Le pilote est déterministe (aucune source d'aléa) et dispose de trois mécanismes de récupération : marche arrière après un blocage, demi-tour en cas de mauvais sens, et pas de marche arrière juste après la ligne de départ. Ses paramètres ont été réglés à la main sur les circuits d'entraînement : à 7 m/s, les 15 circuits bouclent un tour sans contact avec un mur, alors qu'à 10 m/s seuls 2 circuits sur 15 y parviennent.

### 4.1.2 Ses trois rôles

1. **Diagnostiquer.** Quand une métrique semble aberrante, on rejoue la même course avec ce pilote déterministe. Si elle reste aberrante, la cause est dans le simulateur ou la mesure, non dans la politique apprise. Il a ainsi confirmé les défauts de la première archive du simulateur : les abandons d'IMS, de BrandsHatch et de MexicoCity venaient d'un faux abandon après la ligne d'arrivée, et ils ont disparu à configuration de pilote inchangée (memlog du 30/10/2026).
2. **Fixer une référence de temps.** Tout pilote appris doit au moins égaler ses chronos. Sur 3 tours et la seed 0, il boucle IMS en 132,35 s, BrandsHatch en 163,50 s, MexicoCity en 176,80 s, Budapest en 189,45 s et Austin en 224,30 s.
3. **Servir d'adversaire simple** dans la ligue prévue pour le champion. L'interface est prête, la ligue reste à construire.

### 4.1.3 Ce qu'il a mesuré

Sur l'archive du simulateur du 18/09/2026, il n'a eu ni abandon ni contact avec un mur : 3 tours en solo sur 5 circuits (seeds 0 à 2), 3 tours à 4 voitures sur Austin et Budapest, et 1 tour en solo sur les 10 autres circuits d'entraînement. Dans les campagnes d'évaluation, il termine les 105 courses d'E-18 (`docs/results/e-18/README.md`) et les 135 courses d'E-60 (`docs/results/e-60/README.md`). Une limite est connue : sa trajectoire n'est pas optimisée (centre libre, plafond à 7 m/s). C'est une référence basse, qui n'est pas un objectif de temps.

Le témoin a aussi servi à corriger notre propre outil de mesure. Avec des courses de 1 ou 2 tours, le simulateur laisse une voiture arrivée active sur la piste, et notre script de contrôle lui envoyait une commande nulle : elle s'arrêtait après la ligne et ralentissait les suivantes sans contact. Elle continue désormais d'être conduite, ses mesures restant figées à son arrivée (memlog du 01/11/2026).

## 4.2 Partitions de circuits et règle du test scellé

Le chapitre 1.6 a présenté la partition des 23 circuits, figée le 23/09/2026 (`docs/tracks.md`). Rappel : 15 circuits d'**entraînement**, 4 de **validation**, 4 de **test** scellé. Chaque partition a un usage distinct :

- l'entraînement sert à apprendre ;
- la validation sert à choisir entre pilotes et entre réglages ;
- le test sert à une mesure finale unique.

La source est un fichier unique, `src/crashlearn/tracks.yaml`, et aucune autre liste de circuits n'existe dans le dépôt. Les listes sont aussi écrites dans un test (`tests/test_tracks.py`) : déplacer un circuit de partition fait échouer l'intégration continue, car une partition modifiée après coup invalide la mesure de généralisation.

**Règle du test scellé.** Les quatre circuits de test (MoscowRaceway, Oschersleben, Shanghai, Spa) ne s'obtiennent que par `sealed_test_tracks(unseal=True)`, et le seul chemin qui les renvoie sans cette option est le réentraînement final, après le gel. Le test s'ouvre une seule fois, après le gel du 17/01/2027, pour mesurer le modèle gelé. Aucun hyperparamètre, aucune entrée, aucune récompense ni aucun choix de checkpoint ne doit ensuite reposer sur ses résultats. Une fois consulté, il perd son caractère inédit : une seconde mesure ne vaudrait plus mesure de généralisation. Nous n'y lançons donc aucune politique avant le gel, « pour voir » compris. Le test de chargement des cartes se contente de rouler 1 seconde en ligne droite, sans politique.

**Une précision sur la validation.** Les 4 circuits de validation servent à choisir les pilotes et les réglages. Ils ne mesurent donc pas rigoureusement la généralisation. Le 19/11/2026, nous avons corrigé en ce sens l'interprétation du résultat de driver1 : l'ablation de la progression et le plafond de 4,75 m/s avaient été choisis sur ces circuits, de sorte que son taux de 400/400 décrit des circuits de sélection et non des circuits inédits (memlog du 19/11/2026). La mesure de la généralisation repose sur les circuits modifiés (section 4.4) et, en dernier lieu, sur le test scellé.

## 4.3 La campagne d'évaluation

### 4.3.1 Principe

Le module `src/crashlearn/evaluation.py` fait courir un pilote sur une liste de courses définie à l'avance, et le script `scripts/evaluate_drivers.py` l'applique à un modèle entraîné, à un dossier livré ou au pilote scripté. Une **course** est définie par un quadruplet : partition, circuit, condition et seed. Trois propriétés rendent les résultats comparables :

- **mêmes courses pour tous** : toute l'évaluation passe par `CrashLearnEnv`, seul chemin qui applique l'adhérence et le bruit du LiDAR, et une seed donne la même course à tous les pilotes ;
- **échecs inclus** : un abandon (DNF) et une fin de temps (TIMEOUT) sont des résultats, comptés comme des courses non terminées, jamais retirés. Le script sort avec le code 0 tant que les courses ont eu lieu ;
- **sauvegarde au fil de l'eau** : le fichier de résultats est réécrit de façon atomique après chaque course, donc un plantage au milieu d'une campagne conserve les courses déjà faites, et un fichier existant n'est jamais écrasé.

Le test scellé ne fait jamais partie de la campagne. La politique est évaluée de façon déterministe (3.2.1), sur 3 tours, avec une limite de 8 000 décisions avant TIMEOUT.

### 4.3.2 Les six conditions

*Tableau 4.1 : conditions d'évaluation (`src/crashlearn/evaluation.py`, `docs/weather.md`).*

| Condition | Adhérence | Bruit du LiDAR | Circuits |
|---|---|---|---|
| `nominal` | 1,0 (officielle) | ±0,1 % (officiel) | 15 d'entraînement et 4 de validation |
| `low_friction` (faible adhérence) | 0,7 | officiel | 4 de validation |
| `lidar_noise` (bruit LiDAR) | officielle | ±10 % | 4 de validation |
| `heavy_rain` (forte pluie) | 0,7 | ±10 % | 4 de validation |
| `changing_weather` (météo changeante) | calendrier tiré de la seed de course | calendrier tiré de la seed de course | 4 de validation |
| `strict_margin` (marge stricte) | officielle | officiel | 4 de validation |

Les valeurs de forte pluie sont les bornes annoncées par le sujet v1.3.0 : adhérence de 0,7 à 1,0, bruit de 0,001 à 0,1. Dans `changing_weather`, la météo change en cours de course comme au tournoi : un calendrier de segments constants de 5 à 40 s est tiré à partir de la seed de la course, par un flux aléatoire que l'entraînement n'utilise jamais, de sorte que ces courses restent inédites pour tous les pilotes. La condition `strict_margin` applique la tolérance de sortie de piste de 0,50 m annoncée par `INSTRUCTIONS.md`, au lieu du 1,00 m du code du simulateur. L'équipe pédagogique a indiqué que l'écart pouvait être corrigé avant le tournoi : un pilote ne doit pas dépendre d'une tolérance qui peut changer (memlog du 06/10/2026). On se fie au code pour l'entraînement, et on mesure la robustesse à la marge annoncée.

Les valeurs de ces conditions ont évolué. Dans la première campagne (E-18), la faible adhérence et la forte pluie utilisaient une adhérence de 0,5, plus basse que toute valeur du tournoi, et la météo ne changeait pas pendant la course. Le protocole d'E-23 (12/11/2026) a ramené l'adhérence à 0,7 et ajouté `changing_weather`. Les anciens fichiers de résultats conservent les valeurs enregistrées course par course.

### 4.3.3 Seeds et effectif

Chaque combinaison est jouée avec les **seeds de course** 0, 1 et 2. Elles fixent le bruit du moteur du simulateur, le bruit du LiDAR et le calendrier météo. La campagne compte 117 courses par pilote :

- nominal : 15 circuits d'entraînement × 3 seeds = 45 courses ;
- validation : 4 circuits × 6 conditions × 3 seeds = 72 courses.

Pour les confirmations d'un candidat à livrer, nous utilisons des seeds neuves, fixées avant l'essai : par exemple 200 à 299 en nominal, 300 à 349 pour la météo changeante dans E-23, puis 350 à 449 dans E-49. Ces seeds ne changent que l'aléa du moteur : elles ne rendent pas les circuits inédits.

### 4.3.4 Indicateurs enregistrés

Chaque course produit un enregistrement JSON, dont :

- **le résultat** : statut (`FINISHED`, `DNF` ou `TIMEOUT`), tours bouclés, temps au tour et temps total, nombre de décisions, étape de l'abandon ;
- **les contacts** : pas en contact avec un mur ou une voiture ;
- **la conduite** : distance roulée, pas à l'arrêt (vitesse sous 0,1 m/s), pas en marche arrière, variation moyenne de la commande ;
- **les raccourcis** : nombre de pas où le simulateur crédite plus d'1 m de progression au-delà de la distance roulée, et écart entre la progression créditée et la distance roulée ;
- **la provenance** : commit, empreintes (4.7), seed, condition, calendrier météo.

Les indicateurs agrégés sont le taux d'arrivée et le chrono médian. Le taux d'arrivée se compte course par course (`comparison.py`, `leaderboard.py`) : chaque course pèse autant. Un circuit pèse donc selon son nombre de courses : au banc commun, un circuit de validation, couru dans six conditions sur trois seeds (18 courses), pèse six fois plus qu'un circuit modifié (3 courses). C'est un choix assumé : la validation porte les conditions météo du tournoi. Le premier script d'E-18, qui moyennait par circuit, a été retiré. Le chrono se calcule uniquement sur les courses terminées par tous les pilotes comparés : sinon, un pilote qui échoue sur les circuits difficiles verrait son chrono s'améliorer.

### 4.3.5 Les circuits modifiés ajoutent 78 courses

Avec l'option `--variants`, la campagne ajoute les 26 circuits modifiés du banc (section 4.4), en conditions nominales, soit 26 × 3 = 78 courses et un total de **195 courses** par pilote.

## 4.4 Les circuits modifiés, banc de généralisation (E-60)

### 4.4.1 Le problème

Le tournoi testera sans doute des circuits nouveaux ou modifiés, et nos 4 circuits de test ne s'ouvrent qu'une fois. Il fallait donc un moyen de mesurer la généralisation avant le gel, sans ouvrir le test. Le module `src/crashlearn/variants.py` fabrique des circuits dérivés des cartes officielles, sans toucher `vendor/`.

### 4.4.2 Les transformations

Une variante se nomme `<Circuit>@<transformation>`, par exemple `Sochi@mirror`. Cinq transformations existent :

*Tableau 4.2 : transformations de circuit (`docs/tracks.md`).*

| Transformation | Effet |
|---|---|
| `reverse` | le circuit est parcouru dans l'autre sens |
| `mirror` | retourné de gauche à droite : les virages à gauche deviennent des virages à droite |
| `narrow` | demi-largeurs de la piste multipliées par 0,75 |
| `bend<n>` | un virage tiré au sort est resserré ou élargi |
| `section<n>` | un tronçon de 6 à 16 m est poussé sur le côté d'une bosse douce |

Une graine donne toujours le même circuit, ce qui rend les variantes reproductibles. Chaque variante réécrit les trois fichiers de la carte (ligne centrale, image des murs, paramètres), et un tirage n'est gardé que si le couloir reste praticable. Un circuit du test scellé ne sert jamais de base de variante, car un Spa en miroir serait déjà un regard sur Spa.

À ces transformations s'ajoute **Norisring**, un circuit réel de la base publique dont sont tirées nos cartes mais que l'école n'a pas repris. Nous l'avons construit comme les autres. Suzuka, l'autre circuit absent, se croise lui-même : la progression y saute de 41 % d'un tour, il est inutilisable. Ni l'un ni l'autre n'a de bonnes chances d'être au tournoi, et Norisring sert donc à mesurer la généralisation sur un vrai circuit inédit.

### 4.4.3 Deux usages séparés

- **Le banc de test.** 26 circuits : Norisring non modifié, plus chacun des 4 circuits de validation et Norisring en `reverse`, `mirror`, `narrow`, `bend1` et `section1`. Aucun pilote ne s'y entraîne. Le pilote scripté en termine toutes les courses (135 courses, E-60), preuve que chaque variante est praticable.
- **L'entraînement.** L'option `--track-variants p` fait jouer une part `p` des épisodes sur une variante du circuit d'entraînement. Les circuits de validation ne sont jamais randomisés.

Les résultats mesurés sur ce banc, qui ont montré la faiblesse de driver2 sur les circuits qu'il n'avait pas appris, sont présentés au chapitre 6.

## 4.5 La comparaison statistique

### 4.5.1 Un protocole écrit avant les résultats

Chaque campagne de comparaison a son **protocole figé avant le premier run** : question, bras comparés, budget, métriques et règle de verdict. C'est la mesure contre le biais le plus courant, qui consiste à choisir après coup le critère qui donne raison au résultat obtenu. Le protocole d'E-18 (30/10/2026, complété le 01/11) l'a établi, et ceux d'E-23, d'E-49, d'E-57, d'E-70 et du banc commun l'ont repris. Le résultat est publié même quand il contredit l'hypothèse de départ : E-18 conclut « non concluant », et E-57 écarte une piste.

### 4.5.2 Des seeds d'entraînement appariées

Un entraînement par renforcement est aléatoire : deux runs identiques, de seeds différentes, donnent des pilotes différents. Comparer deux recettes sur un seul run chacun confondrait l'effet de la recette et celui du hasard. Nous entraînons donc chaque recette (un **bras**) avec **5 seeds d'entraînement**, et nous **apparions** les seeds : le run de seed *k* d'un bras est comparé au run de seed *k* de l'autre, avec le même budget et la même configuration hors la recette testée. Chaque seed fournit une différence, et c'est sur ces différences que porte la statistique.

### 4.5.3 Le bootstrap

Avec seulement 5 différences, une moyenne ne dit pas si l'écart est réel. Le **bootstrap** estime l'incertitude de cette moyenne en réutilisant les données elles-mêmes, sans hypothèse sur leur loi : on tire au hasard, avec remise, 5 différences parmi les 5 observées, on calcule leur moyenne, et on répète 10 000 fois. Les 10 000 moyennes forment une distribution. Son 2,5e et son 97,5e centile donnent un **intervalle de confiance à 95 %** (IC) de l'écart moyen. Le calcul est déterministe (graine de calcul 0) et nécessite au moins 3 seeds. Lorsque l'intervalle exclut 0, l'écart est jugé concluant.

### 4.5.4 La règle de verdict

La règle de `src/crashlearn/comparison.py`, fixée avant les campagnes, s'applique dans l'ordre à la différence « premier bras moins second bras », sur les courses nominales des circuits inédits (validation et circuits modifiés, soit 90 courses par run) :

1. si l'intervalle d'arrivée est entièrement au-dessus de 0, le premier bras est **plus fiable** ; s'il est entièrement au-dessous, **moins fiable** ;
2. sinon, on regarde le chrono sur les courses finies par les deux bras : intervalle entièrement au-dessus de 0, **plus lent** ; entièrement au-dessous, **plus rapide** ;
3. sinon, ou avec moins de 3 seeds, **non concluant**.

La fiabilité passe avant la vitesse : un pilote qui n'arrive pas ne marque rien au tournoi.

### 4.5.5 La règle d'abandon des pistes (E-59)

Une **piste** est une recette, un algorithme ou une option à l'essai. Elle se compare à **la référence de son rôle**, le meilleur candidat actuel pour le même pilote, avec au moins 3 seeds d'entraînement par bras (`scripts/compare_arms.py`). La décision est mécanique :

- **poursuivre** : la piste est plus fiable, ou plus rapide sans être moins fiable ;
- **arrêter** : tout autre verdict, « non concluant » compris. La piste est notée dans le memlog avec ses chiffres, puis abandonnée ;
- **compléter** : moins de 3 seeds, aucune conclusion possible.

Cette règle a déjà été appliquée en E-57 : la mémoire de 4 observations (`h4`) ne bat pas le pilote réactif (`h1`) de façon concluante, et le *feature dropout* (mise à zéro aléatoire de capteurs) à 10 % ralentit le pilote de 3,29 s (IC de 1,24 à 5,33 s) ; ce dernier est écarté. Les chiffres complets sont au chapitre 5.

## 4.6 Le banc commun et son score (E-59)

Avec quatre pilotes, plusieurs pistes chacun et deux machines d'entraînement, deux résultats ne se comparent que s'ils portent sur les mêmes courses et se lisent avec la même règle. Le **banc commun v1**, figé le 03/12/2026 avant ses premiers résultats (`docs/bench.md`, sur la branche e-59), fixe ces éléments. Un changement crée une nouvelle version du banc, sans réécrire l'ancienne.

### 4.6.1 Les courses

Le banc compte les 195 courses de `evaluate_drivers.py --variants`.

*Tableau 4.3 : composition du banc commun v1.*

| Partition | Circuits | Conditions | Courses | Dans le score |
|---|---|---|---:|---|
| `train` | 15 circuits d'entraînement | nominal | 45 | non |
| `validation` | 4 circuits de validation | les 6 conditions | 72 | oui |
| `variant` | 26 circuits modifiés | nominal | 78 | oui |

Le score ne lit que les **150 courses inédites** (validation et circuits modifiés). Les circuits d'entraînement restent affichés à titre indicatif : ils récompensent un pilote qui les a appris par cœur, ce qui était le défaut de l'ancien driver2 (E-18, E-60). Le test scellé n'en fait jamais partie. Un tournoi interne à plusieurs voitures est prévu pour une version 2 du banc, dès que le champion existe.

### 4.6.2 Le score

Il suit le principe d'un classement de course : **les arrivées d'abord, puis le temps**.

1. On trie les candidats par taux d'arrivée sur les 150 courses inédites.
2. Le meilleur candidat restant ouvre un **palier** : tous ceux qui sont à 5 points d'arrivée ou moins de lui y entrent.
3. Dans un palier, le chrono départage : on retient la médiane, sur les courses inédites finies par le candidat et par le témoin scripté, du temps du candidat divisé par celui du scripté. Une valeur de 0,80 signifie 20 % plus rapide que le témoin. Le plus rapide passe devant.
4. On recommence avec les candidats restants.

Un candidat qui n'a pas couru toutes les courses du banc est listé mais non classé. Le script `scripts/leaderboard.py` produit le classement en une commande, et peut l'envoyer vers W&B. Un livrable est classé sous sa forme livrée (`--submission`), car c'est l'agent ONNX, post-traitements compris, qui court au tournoi.

*Tableau 4.4 : indicateurs affichés par le classement (`docs/bench.md`).*

| Indicateur | Définition |
|---|---|
| Arrivées inédites | part des 150 courses inédites terminées |
| Chrono / scripté | médiane du rapport au témoin, sur les courses terminées par les deux |
| Météo | arrivées sur les 60 courses perturbées (5 conditions × 4 circuits × 3 seeds) |
| Variantes | arrivées sur les 78 courses de circuits modifiés |
| Abandons | courses inédites non terminées, par circuit |

### 4.6.3 Pourquoi 5 points

Le seuil de 5 points tient à la précision de la mesure. Sur 150 courses, un taux d'arrivée de 90 % a un écart type d'environ 2,5 points (√(0,9 × 0,1 / 150)). En dessous de deux écarts types, une différence d'arrivées ne se distingue pas du bruit, et la vitesse devient le critère qui compte. Au-delà, la fiabilité l'emporte quelle que soit la vitesse.

### 4.6.4 État

Le protocole du premier classement (scripté, driver1, ancien driver2 et les runs `h1` d'E-57) est écrit et figé. Ses résultats seront présentés dans une version ultérieure du dossier, comme ceux de la campagne E-70, dont le protocole est figé et qui n'est pas encore lancée (`docs/results/bench-v1/README.md`, `docs/results/e-70/README.md`).

## 4.7 Reproductibilité des résultats

Un résultat n'a de valeur que si quelqu'un peut le retrouver. Trois mécanismes y contribuent.

**Le manifest de chaque run.** Chaque entraînement écrit, avant le calcul puis à la fin (y compris après une erreur ou un signal d'arrêt), un fichier qui enregistre : le commit, l'état du dépôt (modifié ou non), les empreintes SHA-256 du simulateur, des entrées, de l'historique et de la récompense, les versions des bibliothèques, la seed, la configuration complète, les tentatives successives et leurs checkpoints. Une reprise après interruption refuse tout changement de seed, de prétraitement, de récompense ou de distribution d'entraînement, pour ne pas mélanger deux expériences sous un même nom. Une reprise ne rejoue pas pour autant un run ininterrompu à l'identique : l'état aléatoire des environnements et la collecte en cours ne sont pas restaurés (`docs/experiments.md`).

**La provenance des livrables.** L'export ONNX contrôle l'accord entre le modèle PyTorch et le modèle ONNX à 10⁻⁵ près sur 256 entrées, et conserve les empreintes des fichiers produits. Le script `scripts/check_deliverables.py` vérifie en intégration continue que chaque modèle livré se relie à son manifest (commit, configuration, seed) et à ses résultats. Les modèles sont versionnés sans Git LFS : ils pèsent moins de 800 Ko, et une récupération qui ignorerait LFS ne verrait que des pointeurs (memlog du 12/11/2026).

**Les résultats bruts.** Les fichiers de courses (environ 2 Mo pour E-18 et driver1) ne sont pas dans Git, pour que le dépôt de remise ne grossisse pas. Chaque campagne est un **artefact W&B** (Weights & Biases, l'outil de suivi d'expériences de l'équipe) nommé `results-<campagne>`. Git conserve le README, les manifests et un fichier `SHA256SUMS`, qui donne la version de l'artefact et l'empreinte de chaque fichier. La commande `scripts/results_artifact.py fetch` télécharge les résultats et refuse tout fichier dont l'empreinte diffère. Les fichiers déjà produits ne sont jamais remplacés : `evaluate_drivers.py` refuse d'écrire sur un fichier existant.

Enfin, chaque course enregistre une empreinte de sa trajectoire (`trajectory_sha256`), qui permet de vérifier qu'une exécution en reproduit une autre. Le pilote scripté, déterministe, en fournit la preuve la plus simple : même carte, même seed, même configuration, même empreinte.

## 4.8 Synthèse

La méthode repose sur des règles écrites avant les mesures. Un témoin déterministe, le pilote scripté, sert à diagnostiquer et à fixer le temps de référence. Les circuits sont répartis en trois partitions dont le test est scellé jusqu'au gel du 17/01/2027, et la validation, utilisée pour choisir, est complétée par 26 circuits modifiés pour mesurer la généralisation. La campagne de 117 courses (195 avec les circuits modifiés) compte les abandons comme des résultats, sous six conditions de météo et de marge. Les comparaisons de recettes s'appuient sur des seeds d'entraînement appariées et un bootstrap, avec une règle de verdict et une règle d'abandon fixées d'avance. Le banc commun classe les pilotes par arrivées sur 150 courses inédites, puis par vitesse, avec un seuil de 5 points. Les manifests, les empreintes et les artefacts W&B permettent de retrouver chaque résultat. Les chapitres 5 et 6 appliquent cette méthode aux pilotes.

---

*Sources : `docs/scripted_driver.md`, `src/crashlearn/scripted_driver.py`, `docs/tracks.md` (partitions, test scellé, circuits modifiés E-60), `src/crashlearn/evaluation.py`, `scripts/evaluate_drivers.py`, `docs/weather.md`, `src/crashlearn/comparison.py`, `docs/bench.md` et `src/crashlearn/leaderboard.py` (branche e-59), `docs/experiments.md`, `docs/results/e-18/README.md`, `docs/results/e-57/README.md`, `docs/results/e-60/README.md`, `docs/results/e-70/README.md`, `docs/results/bench-v1/README.md` (branche e-70), `docs/remise.md`, memlog du 23/09 (partitions), du 06/10 (marge de sortie de piste), du 30/10 (témoin, protocole E-18), du 01/11 (témoin, protocole aligné), du 12/11 (protocoles E-23 et E-49, résultats hors Git, modèles sans LFS), du 19/11 (correction du 400/400), du 25/11 (circuits modifiés E-60), du 26/11 (bilan E-57) et du 03/12/2026 (banc commun, E-70).*
