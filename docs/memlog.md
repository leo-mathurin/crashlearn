# Memlog

Journal chronologique du projet : décisions, changements et mesures qui en ont décidé d'autres. Il sert à expliquer le projet en entrevue et à écrire le rapport final (E-42). Le détail reste dans Linear, les PR et `docs/`.

Règles :

- **Ajouter en bas, ne jamais réécrire.** Si une décision change, on ajoute une nouvelle entrée qui renvoie à l'ancienne, et on explique pourquoi.
- Une entrée par décision, changement de reward, d'observation ou de fin d'épisode, résultat d'entraînement marquant ou échange avec la pédagogie.
- Format : `## AAAA-MM-JJ · [Tag] Titre`, puis quelques lignes : quoi, **pourquoi**, lien (issue, PR, doc).
- Tags : `Organisation`, `Simulateur`, `Reward`, `MDP`, `Entraînement`, `Évaluation`, `Pédagogie`, `Outillage`.

---

## 2026-09-14 · [Organisation] Lancement du projet

Équipe E-Hamilton : Léo Mathurin, Lucas Noirie et Thibaud Combaz Deville. Rendu le 07/02/2027 à 23:42. Objectif : trois pilotes solo et un champion multi-agent, avec un dashboard de replays en bonus. Cadrage et backlog dans le projet Linear « Crash & Learn ».

## 2026-09-16 · [MDP] Stack et MDP de départ

Python 3.11 + uv, Gymnasium, Stable-Baselines3 (PPO en baseline, SAC en comparaison), export ONNX. Observation solo : 100 rayons LiDAR, vitesse, braquage, progression et tour. Action normalisée, remappée vers [-2, 10] m/s et ±0,4189 rad. On garde la marche arrière pour se dégager d'un mur. Pourquoi : c'est la chaîne imposée par la soumission (ONNX et NumPy seulement dans `agent.py`), et SB3 couvre PPO et SAC. Doc Linear « Architecture RL, MDP et décisions ».

## 2026-09-16 · [Reward] Reward initiale proposée (v0, non validée)

`1000 × progress_delta`, +100 par tour, +300 à l'arrivée, -100 en cas d'abandon, -5 par contact avec un mur, -10 par contact avec une voiture. Pénalités légères pour la stagnation, le recul inutile et les à-coups d'action. Pourquoi : suivre la progression plutôt que la vitesse brute ou la simple survie. Coefficients à vérifier avant de les fixer (E-15).

## 2026-09-16 · [Simulateur] Import de la première archive, sans modification

`simulation.zip` (08/09) est vendorée dans `vendor/simulation/` (E-8). Pourquoi : une seule copie officielle, pour s'entraîner sur le simulateur du tournoi.

## 2026-09-16 · [Simulateur] Audit de la première archive : six défauts relevés

Friction figée, schémas d'observation incohérents, `Mexico City` inchargeable, `set_map` non atomique, murs traversables par fluage… (E-10, `docs/audit_simulateur.md`). Décision du moment : corriger le minimum localement (E-12).

## 2026-09-18 · [Outillage] CI et conventions

Ruff, Pytest et Commitlint en CI sur les PR vers `develop`. Conventional Commits, merge en squash, relecture croisée (E-6, E-17).

## 2026-09-23 · [Évaluation] Partitions de circuits figées

23 circuits : 15 en train, 4 en validation, 4 en test scellé, ouvert une seule fois après le gel du 17/01/2027 (E-9, `docs/tracks.md`). Pourquoi : mesurer la généralisation à des circuits jamais vus, sans régler nos choix sur le test.

## 2026-09-27 · [Pédagogie] Exploiter les bugs du simulateur, ne pas les corriger

Consigne de l'équipe pédagogique : les bugs du simulateur peuvent être exploités (traverser un mur, se servir des contacts ; il n'y a pas de casse). Conséquences :

- E-12 est annulée et sa PR #7 fermée sans merge : corriger le moteur nous aurait éloignés du simulateur du tournoi (ADR 0002 révisé).
- ADR 0004 : tout comportement que le simulateur officiel récompense est légitime.
- Le format des courses finales est inconnu, et deux de nos voitures ont peu de chances d'être dans la même course : aucune tactique ne repose sur un coéquipier.

## 2026-09-27 · [Simulateur] Nouvelle archive officielle du 18/09

`simulation_20260918.zip` est vendorée sans modification (E-46, PR #8, `vendor/PROVENANCE.md`). Nouvelles règles : DNF si la progression est inférieure à 1 m en 10 s, DNF immédiat en cas de sortie de piste (marge de 1,00 m dans le code, 0,50 m annoncée), rebond en marche arrière sur un mur, largeurs de piste mesurées. Versions du moteur et d'ONNX épinglées sur le Dockerfile officiel.

## 2026-09-27 · [Reward] Pénalités de collision remises en cause

Les pénalités de -5 (mur) et -10 (voiture) de la reward v0 sont suspendues : on ne les garde que si E-47 montre qu'un contact coûte plus qu'il ne rapporte. Pourquoi : ADR 0004. Un contact peut être rentable (mur fin traversé, poussée par l'arrière), et le pénaliser par principe ferait apprendre à l'agent à éviter ce qui paie.

## 2026-09-27 · [Simulateur] Premiers exploits mesurés

Sur Zandvoort, la voiture traverse un mur de 2,66 m en 249 pas : +78 m crédités, et elle reste active. Sur Sochi : +126 m, puis DNF. Poussée par l'arrière sur Spa : +4,5 m en 5 s (E-10, PR #6, `docs/audit_simulateur.md`). Suite du travail dans E-47.

## 2026-09-28 · [MDP] Wrapper Gymnasium et fins d'épisode

`crashlearn.env.CrashLearnEnv` (E-14, PR #9). `terminated` quand la voiture finit ou fait un DNF, tel que décidé par le simulateur ; `truncated` à 8000 pas (400 s). Un contact ne termine jamais l'épisode : sinon l'agent apprendrait à éviter des contacts qui peuvent être rentables, et le simulateur ne les sanctionne pas. Friction et bruit LiDAR réglables de notre côté, sans toucher `vendor/`.

## 2026-09-28 · [Reward] Reward par défaut du wrapper : progression seule (provisoire)

`1000 × progress_delta` seulement, en attendant la calibration d'E-15. Pourquoi : c'est le cœur de la v0, sans les pénalités de collision suspendues ; les bonus de tour et d'arrivée restent à mesurer.

## 2026-09-28 · [Organisation] Création de ce memlog

À l'entrevue, la pédagogie attend qu'on sache expliquer le projet, en particulier les reward functions, leur historique et les raisons de chaque changement (E-48).

## 2026-10-06 · [Pédagogie] Marge de sortie de piste : se fier au code

`env_simulation.py` fixe `_OFFTRACK_MARGIN_M = 1.00` m, alors que `INSTRUCTIONS.md` annonce une tolérance de 0,50 m. Réponse de la pédagogie : le problème est remonté, la doc n'a sans doute pas été mise à jour, et le simulateur peut encore être corrigé d'ici le tournoi. Décisions :

- On se fie au code, mais la marge n'est jamais recopiée en dur : on la lit dans le simulateur.
- `test_offtrack_margin_differs_from_the_instructions` sert d'alarme : il cassera si une nouvelle archive change la marge.
- Les exploits qui reposent sur le recouvrement des couloirs (8 circuits, `docs/audit_simulateur.md`) restent des bonus fragiles, à revérifier à chaque archive. Ils ne doivent pas guider la reward principale.

## 2026-10-06 · [Organisation] Remise sans Git LFS

Accès au dépôt Epitech vérifié (E-7, `docs/remise.md`) : la remise sera un fast-forward de notre `main`. Les modèles ONNX sont versionnés directement, sans Git LFS. Pourquoi : quelques Mo par modèle, loin des limites de GitHub, alors qu'une récupération du rendu qui ne suit pas LFS ne trouverait que des pointeurs à la place des modèles.

## 2026-10-09 · [Infrastructure] Validation de la station et périmètre de la documentation

E-5 / PR #12 : les reprises PPO depuis le checkpoint final et le dernier checkpoint périodique sont validées sur CUDA. La lecture T3 s’exécute sous l’utilisateur non privilégié et les travaux survivant dans une session `closing` restent détectés. Le seuil de charge 0,5 est conservé après une observation courte de 0,16 à 0,34 sans entraînement ni build ; ses limites et la procédure de recalibrage sont décrites dans `docs/station-gpu.md`. L’extinction réelle après une heure n’a pas été testée pendant cette validation.

La documentation versionnée conserve le matériel, les commandes reproductibles et l’exploitation utile au projet. Les notes de migration et de configuration personnelles sont retirées du dépôt de livraison.

## 2026-10-14 · [Reward] Reward v1 : progression en mètres, contacts journalisés sans poids

Remplace la v0 du 16/09 (E-15, `docs/mdp.md`, `src/crashlearn/reward.py`). +1 par mètre de progression signée, +20 par tour, +50 à l'arrivée, -200 en cas d'abandon. Légères pénalités pour la lenteur (-0,1 par pas sous 1 m/s), la marche arrière au-delà de 1 s (-0,1 par pas) et les à-coups d'action (-0,02 × ‖Δa‖²). Contacts mur et voiture à 0 mais journalisés. Pourquoi :

- **Mètres plutôt que `1000 × progress_delta`** : les circuits d'entraînement vont de 293 à 487 m. La v0 payait le même mètre 1,7 fois plus sur IMS que sur Sepang, et le même raccourci valait plus sur un petit circuit.
- **Primes de tour et d'arrivée réduites** (+100 et +300 en v0) : la progression paie déjà le tour. Les primes ne font que marquer l'événement.
- **DNF porté à -200** (-100 en v0) : un raccourci mortel comme celui de Sochi (+126 m puis DNF) doit rester perdant.

Mesuré avec `scripts/reward_scale.py` sur les 15 circuits d'entraînement : un pilote propre à 6 m/s gagne environ +1 330 par course, dont 92 % en progression. Rester à l'arrêt, reculer ou conduire au hasard coûte entre -220 et -255. Coefficients de départ, à ajuster sur les entraînements (E-18, E-19, E-24).

## 2026-10-14 · [MDP] Features uniques : 126 entrées, adversaires masqués aussi en solo

E-16 (`docs/features.md`, `src/crashlearn/features.py`). Une seule source NumPy pour les features, utilisée par l'environnement d'entraînement et recopiée dans les `agent.py`. Aux 105 entrées existantes (LiDAR, vitesse, braquage, phase, tours) s'ajoutent 3 emplacements adversaires de 7 valeurs : masque, position relative, lacet, vitesse et écart de course. Seuls les adversaires en course sont lus, triés du plus proche au plus loin. Une donnée manquante prend une valeur neutre. Pourquoi :

- **Même entrée en solo et pour le champion** : la politique solo se transfère sans changer d'architecture (ADR 0001).
- **Tri par distance** : la politique ne doit pas dépendre du numéro de voiture.
- **Lecture tolérante** : une exception dans l'agent vaut un DNF au tournoi.

L'ancien schéma d'adversaires du loader est abandonné, puisque l'archive du 18/09 n'en a plus qu'un.

## 2026-10-23 · [MDP] Mémoire temporelle par voiture, remise à zéro au moindre écart de pas

E-13 (`docs/history.md`, `src/crashlearn/history.py`). Les pilotes avec historique empilent leurs quatre dernières observations dans une mémoire indexée par `agent_id`, jamais sur l'instance d'`Agent`. Au début d'un épisode, la première observation est recopiée quatre fois. Pourquoi :

- **Par voiture** : rien n'oblige le tournoi à créer une instance par voiture, et `sim_recorder` prévoit d'en recopier une sur toutes les voitures. Avec le loader du 18/09, ce chemin n'est pas atteint, mais le harness du tournoi est inconnu.
- **Nouvel épisode dès que le pas n'est pas le suivant** : ça couvre le recul du compteur, deux épisodes courts qui se suivent au même pas et une mémoire périmée après un trou.
- **Dry-run reconnu** : l'observation factice du loader arrive au pas 0, juste avant le pas 1 de la course. Sans la reconnaître, elle entrerait dans l'historique de la voiture 0.
- **Copie de la première observation plutôt que des zéros** : c'est aussi ce qu'il faudra faire à l'entraînement (pas de `VecFrameStack`), pour que le réseau voie les mêmes débuts d'épisode qu'au tournoi.

Le pilote réactif reste sans état et sert de repli.

## 2026-10-30 · [Évaluation] Témoin déterministe : les 15 cartes d'entraînement sont bouclées

Pilote scripté sans apprentissage, qui vise la direction la plus dégagée du LiDAR (E-11, PR #5, `docs/scripted_driver.md`). Pourquoi : quand une métrique semble aberrante, rejouer la même course avec lui dit si le problème vient du simulateur, de la mesure ou de la politique RL. Sur l'archive du 18/09, aucun DNF ni contact mur : 3 tours seul sur 5 cartes (seeds 0 à 2), 3 tours à 4 voitures sur Austin et Budapest, 1 tour seul sur les 10 autres cartes.

Il a confirmé les défauts de la première archive : les DNF d'IMS, BrandsHatch et MexicoCity venaient du faux DNF après la ligne, et ils ont disparu à configuration de pilote inchangée. Temps de référence sur 3 tours, seed 0 : IMS 132,35 s, BrandsHatch 163,50 s, MexicoCity 176,80 s, Budapest 189,45 s, Austin 224,30 s. Tout agent RL doit au moins faire mieux que ces temps.

## 2026-10-30 · [Évaluation] Protocole E-18 : mesurer la mémoire contre un PPO réactif identique

Chaîne commune créée pour driver2 (E-18, `docs/results/e-18/README.md`) : `HistoryWrapper`, `train_ppo.py`, `evaluate_drivers.py`, `compare_drivers.py`. Le PPO à 4 observations est comparé à un PPO à 1 observation, même code, mêmes hyperparamètres, mêmes 5 seeds et même budget. Le pilote scripté reste un témoin. Pourquoi :

- **PPO réactif en baseline** : comparer un PPO à un script mesurerait l'apprentissage, pas la mémoire.
- **Critère écrit avant les résultats** : un intervalle bootstrap à 95 % par seed d'entraînement doit exclure 0, sinon la conclusion est « non concluant ».
- **Chronos sur les courses finies par les deux pilotes** : sinon, échouer sur les circuits durs améliorerait le chrono.
- **Échecs versionnés** dans `docs/results/e-18/`, puisque `runs/` est ignoré par git.

Conditions de robustesse : friction 0,5 et bruit LiDAR 0,1, bornes « forte pluie » du simulateur, sur les 4 circuits de validation. Budget à fixer après un banc de débit sur la station. `log_std_init = -1` pour les deux profondeurs : avec le défaut, l'écart-type de 1 sature l'action de bruit et la reward d'entraînement baisse sur 200 000 pas. Choix sur une seule seed, sans course finie : une validation sur la station passe avant la campagne.

## 2026-11-01 · [Reward] Reward v1 inchangée après revue : contacts, marche arrière et raccourci de Sochi

Revue de Thibaud sur la PR #14. Aucun coefficient ne change, pour ne pas invalider la campagne E-18 qui attend une reward stable. Trois corrections de l'entrée du 14/10 :

- **Contacts** : avec un poids nul, `wall_contact` et `vehicle_contact` valent toujours 0 dans `reward_terms`, donc ils n'étaient pas journalisés. Les contacts se comptent dans `info["wall_contact"]` et `info["vehicle_contact"]`, ce que fait maintenant `scripts/reward_scale.py`. La poursuite à 6 m/s frotte le mur 21 pas sur 15 circuits (Monza et MexicoCity).
- **Marche arrière** : la seconde de grâce échappe au terme `reverse`, pas à `slow`. Gardé tel quel : reculer d'un mur coûte un peu, ce qui ne gêne pas le dégagement.
- **Sochi** : le -74 ne tenait pas compte de l'actualisation. Le DNF tombe 200 pas après le raccourci, donc à γ = 0,99 il ne pèse plus qu'environ -27. Mesuré par Thibaud, le raccourci reste perdant face à la conduite propre, mais de très peu (+13,5 contre +15,3). À revoir si γ ou le DNF changent.

## 2026-11-01 · [Évaluation] Témoin : une voiture arrivée continue de rouler sur les courses courtes

Avec `--laps 1` ou `2`, le simulateur laisse une voiture arrivée `ACTIVE` sur la piste. `control_race.py` lui envoyait `(0, 0)` : elle s'arrêtait après la ligne et ralentissait les suivantes, même sans contact. Elle continue maintenant d'être conduite, et ses mesures restent figées à son arrivée. Pourquoi : un témoin ne doit pas fausser les temps des autres voitures. Référence Budapest à 1 tour et 2 voitures : voiture 0 64,65 → 64,50 s, voiture 1 inchangée (63,45 s). Les courses de 3 tours ne changent pas : le simulateur y fige la voiture arrivée.

## 2026-11-01 · [Évaluation] Protocole E-18 aligné sur le document d'expériences

Ajouts au protocole du 30/10 (E-18, `docs/results/e-18/README.md`), avant tout résultat. Pourquoi : le document Linear « Expériences, robustesse et évaluation » les demande, et le protocole devait être figé avant la campagne.

- **Condition `strict_margin`** : 4 circuits de validation avec la marge de sortie de piste de 0,50 m annoncée par `INSTRUCTIONS.md`, au lieu du 1,00 m du code. La pédagogie peut encore corriger le simulateur, et un pilote ne doit pas dépendre de cette tolérance. 105 courses par modèle au lieu de 93.
- **Métriques** : taux d'arrivée moyenné par carte, contacts par 100 m, immobilité, marche arrière, variation des commandes, sauts de progression et écart entre progression créditée et distance roulée (raccourcis).
- **Bruit LiDAR gardé à 0,1** (±10 %), au-delà des ±5 % de la plage « Champion » du document : c'est la pire condition annoncée pour le tournoi, alors que la plage du document sert au curriculum (E-23).


## 2026-11-09 · [Outillage] Runs reprenables et agents ONNX autonomes

E-20 / E-25 : chaque tentative garde ses logs CSV et son statut dans le manifest, y compris après une erreur ou SIGTERM. La reprise refuse un changement de seed, de prétraitement, de reward ou de distribution d'entraînement. W&B reste facultatif et hors ligne par défaut. L'export incorpore les features et l'historique canoniques dans un agent autonome, opset 17, poids externes, accord PyTorch/ONNX contrôlé à 10⁻⁵. Pourquoi : dix runs sur une station partagée doivent survivre aux interruptions, et le tournoi n'autorise que NumPy et ONNX Runtime.

## 2026-11-09 · [Entraînement] Cache de géométrie et un circuit par worker

Un reset Austin coûtait 0,341 s, presque tout dans le chargement LiDAR. Un cache de deux cartes par processus le ramène à environ 0,0003 s, avec des trajectoires identiques bit à bit et sans toucher `vendor/`. 15 workers portent chacun un circuit train (`--fixed-map-workers --n-envs 15`). Pourquoi : les interactions sont réparties uniformément par carte, et un changement de carte ne bloque plus tout le `SubprocVecEnv`.

## 2026-11-09 · [Entraînement] Budget de campagne : 5 000 000 interactions sur GPU

Banc d'un million d'interactions : 3 699 interactions/s en CPU, 6 088 en CUDA. Le banc CUDA finit déjà BrandsHatch, Budapest et IMS. La RTX 5070 est retenue. Budget fixé avant le premier run : 5 000 000 interactions demandées, 5 007 360 après arrondi SB3, pour les dix runs. Les bancs sont exclus de la comparaison.

## 2026-11-10 · [Évaluation] Campagne E-18 : apport de la mémoire non concluant

Dix PPO de fin de budget, cinq seeds et deux profondeurs, ont chacun leurs 105 courses d'évaluation ; le témoin ajoute 105 courses. La tentative réactive seed 4 interrompue par un redémarrage est conservée, et une relance à budget identique la remplace. Conclusion nominale appariée : « non concluant ». Les agents livrés sont choisis sur les finitions nominales de validation, puis la plus petite seed : `ppo-h1` seed 0 (7/12) et `ppo-h4` seed 1 (6/12). Résultats : `docs/results/e-18/README.md`.

## 2026-11-10 · [Entraînement] Fiabilité du réactif : adaptation et ablation de la progression

E-19 : aucun plafond de vitesse seul ne fait finir les quatre circuits de validation au réactif. Deux adaptations de deux millions d'interactions, plafond 5 m/s puis départs train diversifiés, finissent 10/12. Masquer les trois entrées de progression et de tours donne 12/12 : une dérivation met à zéro ces seules connexions, sans interaction ajoutée. Confirmation sur 120 courses nouvelles : 118/120, deux DNF à Montreal. Pourquoi : PPO est conservé pour isoler ces changements, et la fiabilité prime sur le chrono (médiane de 120,65 à 203,00 s sur les courses communes).

## 2026-11-10 · [Livraison] driver1 à 400/400 avec un plafond d'inférence de 4,75 m/s

La cible passe à 100 % observés. Les 132 anciennes courses deviennent des cas de sélection, et 400 courses nouvelles, seeds 200 à 299, sont fixées avant la confirmation. Un plafond global de 4,75 m/s corrige les deux DNF, sans réglage par circuit et avec les mêmes poids appris. Le candidat figé finit 400/400. Coût : médiane de 236,17 à 247,57 s sur 118 courses communes. Faible adhérence et forte pluie restent à 6/12 (E-23). Preuves : `docs/results/driver1/README.md`.

## 2026-11-12 · [Livraison] Poids adversaires des pilotes solo à zéro

Préparation de E-28 : les poids d'entrée des colonnes adversaires (105 à 125 de chaque frame) n'avaient jamais été entraînés et décalaient les actions jusqu'à 0,25 avec des voitures adverses. Une dérivation sans interaction les met à zéro dans driver1 et driver2. Seul en piste, rien ne change : 40 courses de driver1 et 20 de driver2 sont identiques, les résultats publiés restent valables. Pourquoi : la course commune doit montrer les pilotes tels qu'ils ont appris, pas un bruit d'initialisation. Preuves : `docs/results/opponent-weights/README.md`.

## 2026-11-12 · [Outillage] Équipe W&B partagée

E-20 : entité W&B `crashlearn` (organisation `crashlearn-org`, plan académique en essai jusqu'au 12/12/2026, 100 Go inclus, aucun moyen de paiement). Lucas et Thibaud sont invités ; la clé d'API de la station est dans `~/.netrc`, hors Git. Les 13 runs hors ligne de E-18 et E-19 sont dans le projet `crashlearn-archive` avec leurs identifiants d'origine, sans leurs checkpoints, qui restent sur la station. Un run en ligne de contrôle (4096 puis 8192 interactions) garde son identifiant W&B à la reprise. Le suivi hors ligne reste le défaut. Pourquoi : comparer les runs à trois sans passer par la station, sans dépendre du réseau pendant un entraînement.

## 2026-11-12 · [Simulateur] Exploits mesurés : raccourcis rarement rentables, contacts gratuits

E-47 : 1 404 traversées de mur sur les 8 circuits à raccourci, aux marges de 1,00 m et 0,50 m, et 180 mesures de contact sur trois circuits d'entraînement. 10 % des traversées sont créditées et finissent en course, 90 % en DNF. Le meilleur raccourci rapporte +8 m face à une poursuite propre à 6 m/s, et aucun ne vaut la conduite propre avec la reward v1 à γ = 0,99. Être poussé par l'arrière rapporte +4 à +8 m en 5 s ; pousser de côté à 6 m/s met la victime en DNF 7 fois sur 18. Décision : garder les poids nuls des contacts, `slow`, le DNF à -200 et la seconde de marche arrière tolérée ; ajouter un pousseur latéral à la ligue (E-31) ; proposer le raccourci de Zandvoort au curriculum (E-23), à faible dose. Pourquoi : les contacts coûtent déjà par la physique, et une pénalité de contact ferait payer la voiture poussée. Le catalogue couvre aussi les circuits de test scellés, car il ne mesure que la géométrie et la physique : aucun scénario n'en est tiré. Détails : `docs/exploits.md` ; mesures brutes dans l'artefact W&B `results-e-47`.

## 2026-11-12 · [Livraison] Modèles livrés sans LFS, provenance contrôlée

E-36 demandait Git LFS pour les modèles livrés. On garde Git simple, comme décidé dans `docs/remise.md` : les fichiers font moins de 800 Ko, et une récupération qui ignore LFS ne verrait que des pointeurs. Pour l'intention du critère, `scripts/check_deliverables.py` vérifie en CI les hashes de `export.json` et relie chaque modèle à son manifest (commit, configuration, seed), à ses ancêtres et à ses résultats. Un clone neuf passe le contrôle, et les deux modèles sont restaurés depuis les archives de la station puis ré-exportés à l'octet près. Pourquoi : la remise doit rester récupérable et prouvable sans outil en plus. Détails : `docs/remise.md`.

## 2026-11-12 · [Évaluation] Protocole E-23 figé avant les résultats

La météo du tournoi change en pleine course (sujet v1.3.0) : friction dans [0,7 ; 1,0] et bruit LiDAR dans [0,001 ; 0,1], ensemble ou séparément. Le wrapper applique un calendrier de segments constants de 5 à 40 s, tiré par seed. Conditions d'évaluation : `low_friction` et `heavy_rain` passent de 0,5 à 0,7, et `changing_weather` tire son calendrier de la seed de course, par un flux que l'entraînement n'utilise jamais. Les anciens fichiers de résultats gardent leurs valeurs, enregistrées course par course.

Campagne fixée avant tout résultat, à partir de `cap5-random-h1-seed0` (source de driver1), 2 000 000 interactions demandées par run, plafond 5 m/s, départs diversifiés, seeds 0, 1 et 2 :

- **A** : météo changeante, 25 % d'épisodes nominaux ;
- **B** : A plus `friction_current` en entrée (mesure seulement) ;
- **C** : même adaptation sans météo, pour séparer l'effet de la météo de celui des interactions ajoutées.

Chaque modèle brut, la source comprise, court les 117 courses de la campagne (train nominal, validation en six conditions). Règle pour la friction en entrée : l'adopter seulement si B finit au moins 10 courses de plus que A sur les 108 courses météo (`low_friction`, `heavy_rain`, `changing_weather`, trois seeds), sans perdre en nominal. Sinon les features restent à 126 colonnes.

Candidat livrable : chaque seed de A passe par la chaîne de driver1 (progression masquée, plafond 4,75 m/s, poids adversaires à zéro), puis la campagne. La seed qui finit le plus de courses de validation, toutes conditions, est retenue (égalité : la plus petite seed). Elle remplace driver1 seulement si elle finit 400/400 sur la confirmation nominale (seeds 200 à 299, image du tournoi) et strictement plus de courses que driver1 sur une confirmation météo neuve : `changing_weather` seeds 300 à 349, `low_friction` et `heavy_rain` seeds 300 à 309, sur les quatre circuits de validation.

## 2026-11-12 · [Livraison] driver1 réentraîné sous météo changeante

E-23, selon le protocole figé : A seed 2 dérivé remplace driver1. Il finit 400/400 en nominal dans l'image du tournoi et 262/280 courses météo neuves, contre 218/280 pour l'ancien ; le gain vient de Montreal. `friction_current` reste hors des features : B ne gagne que 5 courses météo sur 108 face à A, sous le seuil de 10, et perd en nominal. Limite : brut, C (sans météo) finit plus de courses météo que A, 74 contre 61 sur 108 ; la part de la météo dans le gain n'est pas isolée. Pourquoi : la météo du tournoi change en pleine course, et l'ancien driver1 échouait à Montreal sous faible adhérence. Résultats : `docs/results/e-23/README.md`.

## 2026-11-12 · [Outillage] Résultats bruts dans W&B, hors Git

Les courses brutes (`.json` de `docs/results/`, environ 2 Mo pour E-18 et driver1) passent dans des artefacts W&B `results-<campagne>` de l'équipe `crashlearn`. Git garde les README, les manifests de runs et un `SHA256SUMS` par campagne, qui fixe la version de l'artefact et l'empreinte de chaque fichier ; `scripts/results_artifact.py fetch` les récupère et les vérifie. Pourquoi : le dépôt de remise ne doit pas grossir de données brutes, et la provenance des modèles reste vérifiable depuis un simple clone grâce aux manifests.

## 2026-11-12 · [Livraison] Soumission contrôlée dans un processus partagé

E-27 : `scripts/check_shared_process.py` charge les quatre pilotes dans un seul processus, comme au tournoi, puis lance trois courses de 600 décisions à quatre voitures sur Austin. La CI l'exécute dans l'image CPU du tournoi, avec `verify_submission.py` sur chaque pilote et en mode Grand Prix. Pourquoi : le vérificateur officiel charge chaque pilote seul et ne contrôle que la présence de `model.onnx.data`. Un état global partagé, une mémoire commune aux voitures ou des poids lus hors du fichier passeraient sans erreur. Détail des contrôles : `submission/README.md`.

- **driver3 et driver4 manquants** : remplacés par des copies de `driver1` et `driver2`, et la sortie l'indique.
- **Hashes lus dans `export.json`** : jamais écrits dans le code, car les poids vont changer (mise à zéro des entrées adversaires, E-28).
- **Pas de mesure avec adversaires** : ces courses testent le chargement et la mémoire, pas la conduite à plusieurs. Le format des courses finales est inconnu.
- **Preuve** : le contrôle échoue sur un `model.onnx.data` absent, un import de `yaml` dans `Agent()`, un état global partagé et une mémoire commune à toutes les voitures. Il passe sur la livraison actuelle en 20 s.

## 2026-11-12 · [Évaluation] Protocole E-49 figé avant les essais

Objectif : 100 % de courses finies par driver1 sous la météo du tournoi, sans perdre le nominal. Les 280 courses de confirmation E-23 (262 finies) deviennent des cas de sélection. Confirmation fixée avant tout essai, sur courses neuves et sur les 4 circuits de validation : `changing_weather` seeds 350 à 449, `low_friction` et `heavy_rain` seeds 350 à 399 (800 courses), puis les 400 courses nominales (seeds 200 à 299) dans l'image du tournoi. Le résultat publié est celui de la confirmation, même sous 100 %.

Piste 1, sans réentraînement : l'agent borne sa vitesse à 4,75 × μ^k m/s, μ étant `friction_current` de `info`. À μ = 1 la borne vaut le plafond actuel. k = 0,5 vient de la physique (vitesse de virage maximale en √μ) ; on retient le plus petit k parmi 0,5, 0,75 et 1 qui finit les 280 cas de sélection. Si aucun n'y arrive, piste 2 : réentraînement sous faible adhérence, circuits train seulement. Pourquoi : la friction est donnée par le tournoi, et un plafond global a déjà réglé Montreal en nominal.

## 2026-11-12 · [Livraison] driver1 ralentit selon la friction : 800/800 sous météo

E-49 : sur les 280 cas de sélection, la borne 4,75 × μ^k finit tout pour k = 0,5 et k = 0,75 ; k = 0,5 est retenu (plus petit, plus rapide). Confirmation neuve : 800/800 courses météo contre 716/800 sans la borne, et 400/400 courses nominales identiques à E-23. Coût : +5,6 % de temps médian sous météo. Le modèle ne change pas, seul `agent.py`. Pourquoi : le tournoi donne `friction_current`, et ralentir sous la pluie règle Montreal sans réentraîner. Résultats : `docs/results/e-49/README.md`.

## 2026-11-12 · [Outillage] Dashboard de course : scène 3D, Bun et Three.js

E-33, commencé avant le champion à la demande de Léo. Le lecteur de replays est dans `dashboard/` : TypeScript, Three.js avec `WebGPURenderer` (WebGPU si le navigateur l'offre, WebGL 2 sinon), Bun comme serveur, bundler et lanceur de tests. Il décode les `.npz` du recorder dans le navigateur ; le format ne change pas. Sur la piste, tout vient des données : bitume depuis la centerline et les largeurs, murs de 0,25 m depuis les pixels occupés (seuil 128 du simulateur), limite de DNF calculée comme `_is_off_track`. Les replays ne sont pas dans Git : `scripts/record_replay.py` les enregistre avec le recorder fourni et refuse le test scellé. Pourquoi : un replay doit montrer ce que le simulateur a vu, sans alourdir le dépôt de remise. Détails : `dashboard/README.md`.

## 2026-11-12 · [Outillage] Dashboard : Voiture suivie, décor et flou des panneaux

E-51 : quand la Voiture suivie devient inactive, la caméra Poursuite reste 2 s (temps réel) puis suit la voiture active la mieux classée ; si elle est liée à la Voiture sélectionnée, la sélection change avec elle. Une voiture déjà inactive que l'on choisit garde la caméra. E-50 : le décor (arbres, tribunes, portique, ciel) est placé à 4 m au moins au-delà de la limite de DNF et dessiné avant la course, qui est dessinée par-dessus : il ne peut cacher ni mur, ni voiture, ni rayon LiDAR, quelle que soit la caméra. Le flou d'arrière-plan des panneaux est retiré : mesuré, il faisait tomber Firefox de 60 à 44 fps. Pourquoi : le décor est une ambiance, le diagnostic passe d'abord. Mesures : `dashboard/README.md`.

## 2026-11-12 · [Outillage] Dashboard : fluidité, petites fenêtres et déplacement au clavier

Retour de Léo après essai : voitures saccadées, ouverture lente, panneaux qui se chevauchent. Entre deux poses du recorder (20 par seconde), la voiture suit une courbe lisse et non des segments droits. La caméra Poursuite est à distance fixe de la voiture : seule sa direction a du retard. Les programmes du GPU sont compilés à l'ouverture, pas à la première apparition de chaque objet, et la résolution de la scène baisse si le GPU ne tient pas 42 images par seconde. Le HUD est une colonne où aucun panneau ne passe sur un autre. La caméra Libre se déplace avec `Z` `Q` `S` `D`, lues par leur place sur le clavier ; le raccourci du décor passe donc de `D` à `G`. Limite : les saccades n'ont pas été reproduites sur la station (60 fps avant et après) ; la cause sur la machine de Léo n'est pas mesurée. Pourquoi : un replay sert à juger une trajectoire, et une saccade d'affichage se confond avec un défaut du pilote.

## 2026-11-19 · [Évaluation] Le 400/400 de driver1 est une mesure sur les cartes de sélection

Correction de l'entrée du 2026-11-10 sur driver1. Les quatre cartes de validation ont servi à choisir l'ablation de la progression et le plafond de 4,75 m/s ; les seeds 200 à 299 ne changent que le bruit du moteur. Le 400/400 est donc optimiste : il décrit les cartes de sélection, pas la généralisation, qui se jugera sur les circuits test scellés. Pourquoi : remarque de méthode de Thibaud sur #19. Au passage, `--initialize-from` exige désormais un checkpoint enregistré par un run au même prétraitement, comme une reprise. Détails : `docs/results/driver1/README.md`.

## 2026-11-20 · [Pédagogie] Deuxième follow-up : voir le code tourner et un dossier qui raconte le projet

Retour du follow-up du 20/11 (le premier avait eu lieu en octobre) : on avance dans la bonne voie, et la prochaine fois l'intervenante veut voir le code tourner (E-58). Attentes, et ce qu'on en fait :

- **Confrontation des pilotes, puis phase champion avec adversité** (dépassement, collisions) : déjà prévues (E-28, E-26, E-31).
- **Supervision des entraînements** : des courbes et des métriques d'apprentissage. W&B reçoit déjà les métriques de Stable-Baselines3, mais seulement avec `--wandb`, hors ligne par défaut, et sans métrique de course (E-53). L'essai académique W&B est à convertir en plan académique avant la fin de l'essai, le 12/12 (E-54).
- **Documentation sans friction** : un guide unique, à valider par Tiziano sur une machine neuve (E-55).
- **Dossier complet** : il doit permettre de retracer le projet pour évaluer nos compétences et notre compréhension, avec la théorie, la technique, les choix et les alternatives écartées. En storytelling, lisible par un lycéen curieux. Il s'écrit au fil de l'eau à partir de ce memlog (E-42).

## 2026-11-20 · [Organisation] Tiziano rejoint l'équipe : un quatrième pilote

Remplace la composition de l'entrée du 2026-09-14 (équipe de trois). Tiziano Denaro rejoint l'équipe ; le sujet demande un pilote par membre, donc un quatrième pilote, driver4. Au premier follow-up, l'intervenante avait conseillé une technique multi-agents ou génétique, sur de gros GPU, par-dessus le Deep RL : on retient le Population Based Training, une population de PPO qui copie ses meilleurs membres et fait muter leurs hyperparamètres (E-52, Tiziano).

## 2026-11-20 · [Entraînement] Réentraîner plutôt que corriger après coup

Complète les entrées du 2026-11-10 (progression masquée, plafond de 4,75 m/s) et du 2026-11-12 (borne de vitesse 4,75 × μ^0,5) sur driver1. driver1 sera réentraîné sans ces trois corrections faites après l'apprentissage (E-56) : progression retirée dès l'entraînement, météo et départs aléatoires dès le départ, sans plafond fixe. La mise à zéro des poids adversaires (2026-11-12) n'est pas visée par E-56. driver2 recevra les recettes qui ont fiabilisé driver1 (E-57). Pourquoi : notre objectif est le podium national, et les GPU de Léo et de Thibaud permettent de réentraîner au lieu de corriger après coup.

## 2026-11-20 · [Outillage] #19 et #25 mergées en merge commit, par exception au squash

Remplace en partie l'entrée du 2026-09-18 (merge en squash). `check_deliverables.py --git` (#20) exige de trouver dans le clone chaque commit cité par un manifest de run (`commit`), par une dérivation (`derivation.provenance.commit`) ou par l'`export.json` d'un pilote livré. Au 2026-12-11 sur `develop`, il en exige huit : `2e5a751`, `9b3a9cc`, `adf5a5f` et `cef4968`, venus de #19 ; `6e78605`, `9b7bbdd`, `a28cf7c` et `f55c68b`, venus de #25. Un squash effacerait ces commits de `develop` et du dépôt Epitech. #19 et #25 sont donc mergées en merge commit, et les autres PR de la pile en squash. Pourquoi : la provenance des modèles doit rester vérifiable depuis un simple clone.

Règle adoptée avec cette entrée : se merge en merge commit **toute PR qui ajoute un manifest de run, une dérivation ou un export**, livré ou non (les manifests d'E-23 sont contrôlés comme ceux d'un pilote livré), ainsi que la PR de promotion `develop` → `main`. Les autres PR restent en squash. `README.md`, `docs/remise.md` et le workflow Commitlint suivent cette règle.

## 2026-11-20 · [Organisation] Feuille de route d'exploration

Document Linear « Feuille de route d'exploration » et tickets E-59 à E-67. Les règles du tournoi sont secrètes. Hypothèse retenue : la pédagogie testera surtout la généralisation (circuits nouveaux ou modifiés), et un peu les circuits connus. On vise donc un pilote robuste partout, qui gagne du temps sur ce qu'il reconnaît. Méthode commune : un banc d'évaluation unique (E-59), des circuits modifiés pour mesurer la généralisation sans ouvrir le test scellé (E-60), un protocole écrit avant chaque campagne et une règle d'abandon des pistes qui ne battent pas la référence. Pistes : vitesse (E-61), budget (E-62), critique privilégié (E-63), pilote hybride généraliste et spécialiste (E-64), ligue avec exploiteurs et classement Elo (E-65), RL résiduel (E-66), imitation (E-67). Pourquoi : le plan s'en tenait à améliorer l'existant, ce qui ne suffit pas pour viser le podium.

## 2026-11-25 · [Évaluation] Circuits modifiés : un banc de généralisation sans ouvrir le test (E-60)

Le tournoi testera sans doute des circuits nouveaux ou modifiés, et nos 4 circuits de test ne s'ouvrent qu'une fois. `crashlearn.variants` dérive donc des circuits modifiés des cartes officielles, sans toucher `vendor/` : sens inverse, miroir, couloir rétréci, virage resserré ou élargi, tronçon déformé, plus Norisring, un circuit réel de la base TUMFTM que l'école n'a pas repris. Suzuka, l'autre circuit absent, se croise lui-même : la progression du simulateur y saute de 41 % d'un tour, il est inutilisable. Le banc compte 26 circuits tirés de la validation et de Norisring, jamais de l'entraînement ; `--track-variants` randomise les circuits d'entraînement de la même façon. Le témoin scripté finit les 197 variantes essayées, et Norisring.

Première mesure, sur 135 courses par pilote (`docs/results/e-60`) : driver1 finit 93,6 % des variantes, mais perd plus de 10 points en sens inverse et en couloir rétréci ; driver2 finit 52,6 % des variantes et 33 % de la validation, et ses abandons suivent le circuit d'origine, pas la transformation. Pourquoi : mesurer la généralisation avant d'entraîner les nouveaux pilotes, et leur donner de quoi s'y entraîner. Décision : la règle d'abandon des pistes (E-59) jugera aussi sur ce banc.

## 2026-11-25 · [Entraînement] Sans progression dès l'entraînement, et feature dropout (E-57)

Deux options de `train_ppo.py` pour réentraîner driver2 avec les recettes de driver1, sans correction après coup (E-56). `--progress-blind` met à zéro les entrées de progression (sinus, cosinus, tours accomplis) de chaque observation empilée, et leurs poids de première couche à la création : avec une entrée nulle, ces poids ne reçoivent aucun gradient et restent nuls, donc le modèle exporté ignore la vraie progression que `agent.py` reçoit au tournoi. `--feature-dropout p` met à zéro chaque feature de la voiture (rayons LiDAR, vitesse, braquage) avec la probabilité `p` à chaque décision, à l'entraînement seulement. Les deux sont désactivées par défaut. Pourquoi : E-18 et E-60 montrent que driver2 apprend ses circuits par cœur. Protocole figé avant tout run : `docs/results/e-57/README.md`, avec les circuits modifiés (`--track-variants 0.3`) dans la recette.

## 2026-11-26 · [Évaluation] Bilan E-57 sur la mémoire et le dropout

Sur les circuits inédits en nominal, `h4` finit 78,7 % des courses et `h1` 82,9 %. Sur les cinq graines d'entraînement appariées, l'écart de −4,2 points (IC bootstrap à 95 % de −15,8 à +6,7) et l'écart de chrono restent non concluants. Avec le dropout, `h4` finit 56,4 % des courses. L'écart de fiabilité reste incertain, mais le chrono augmente de 3,29 s (IC de 1,24 à 5,33 s) sur les courses terminées par les deux modèles.

La règle fixée avant les runs écarte les pistes qui ne battent pas leur référence. Elle conduit à garder `h1` comme référence de cette campagne et à écarter le dropout à 10 %. [Protocole et résultats](results/e-57/README.md) · [Artefact W&B](https://wandb.ai/crashlearn/crashlearn/artifacts/results/results-e-57/v0)

## 2026-12-03 · [Évaluation] Banc commun et classement des pilotes, figés avant leurs résultats (E-59)

Le banc v1 compte les 195 courses de `evaluate_drivers.py --variants` ; le score ne lit que les 150 courses inédites (validation sous les six conditions, circuits modifiés d'E-60), les circuits d'entraînement restent affichés hors score. Score : les arrivées d'abord ; les candidats à 5 points d'arrivée ou moins du meilleur restant forment un palier, départagé par le chrono médian rapporté au témoin scripté. `leaderboard.py` classe tous les fichiers de résultats en une commande, et envoie la table à W&B avec `--wandb`. Règle d'abandon : une piste comparée à la référence de son rôle par `compare_arms.py`, sur 3 seeds au moins, s'arrête si elle n'est ni plus fiable, ni plus rapide sans être moins fiable ; elle est alors notée ici. Pourquoi : quatre pilotes et plusieurs pistes chacun ne se comparent que sur les mêmes courses et avec une règle fixée d'avance ; 5 points valent environ deux écarts types d'un taux d'arrivée de 90 % sur 150 courses, en dessous la vitesse départage. Détails : `docs/bench.md`.

## 2026-12-03 · [Entraînement] driver2 devient le pilote rapide (E-70)

driver1 est le pilote fiable (93,6 % d'arrivées sur les circuits modifiés), mais 18 à 28 % plus lent que le témoin scripté, bridé par un plafond global de 4,75 m/s ; avec la recette d'E-57, rien ne distingue plus driver2 de driver1. driver2 prend donc le rôle du pilote rapide. Phase 1 : la recette `h1` avec un plafond de 6 puis 7 m/s (la vitesse de pointe du scripté, qui finit tout le banc E-60), cinq seeds par bras, jugée par la règle d'abandon d'E-59 contre les runs `h1` d'E-57. Phase 2 prévue : imiter le scripté avant PPO (E-67). Le premier classement du banc v1 (scripté, driver1, ancien driver2, runs `h1`) est figé en même temps. Pourquoi : le plafond a fiabilisé driver1 quand il récitait ses circuits ; la recette anti-par-cœur pourrait le rendre inutile. Protocoles : `docs/results/e-70/README.md`, `docs/results/bench-v1/README.md`.

## 2026-12-08 · [Entraînement] SAC pour driver3 : support dans la chaîne commune et run pilote (E-24)

`train_ppo.py --algo sac` entraîne driver3 avec la même chaîne que PPO : environnement, historique de 4 observations, reward v1, manifest, reprise, export ONNX et évaluation (`docs/experiments.md`). L'export remet à l'échelle l'action écrasée par tanh, sinon un pilote plafonné sortirait des vitesses fausses. Un premier run pilote, sur le PC de Thibaud (RTX 5060 Laptop), mesure le débit et vérifie que SAC apprend. Il ne conclut rien : le protocole de comparaison avec PPO sera figé ici avant les runs de campagne. Pourquoi : SAC était prévu en comparaison de PPO dès le 16/09, et réutiliser la chaîne garde les runs comparables et leur provenance vérifiable.

## 2026-12-09 · [Évaluation] SAC de driver3 : diagnostic du run 2M et protocole de criblage figé (E-24)

Le run SAC de 2 000 000 interactions (h4, 5 m/s, départs aléatoires, météo, seed 0) finit 0/12 en validation. Évalués sans hasard, aucun de ses checkpoints de 200k à 2M ne finit non plus un circuit train au départ officiel ; le meilleur, 500k, parcourt 0,38 tour sur les 15 circuits train. La consigne de vitesse reste vers 2 m/s sur 5. Le critique est presque plat en vitesse (à 500k, Q −7,0 de 2 à 5 m/s), avec un écart de 2 à 7 entre ses deux têtes. Cause mesurée : à 20 Hz, une consigne de 5 m/s tenue un pas fait passer la voiture de 2,00 à 2,48 m/s, soit environ 0,05 de Q, très en dessous de cet écart. C'est le problème de discrétisation temporelle du Q-learning (Tallec, Blier et Ollivier, 2019). Après 550k, l'argmax du critique dérive vers 0 puis −1 m/s. Pistes jugées avec une seconde revue (Fable) : la répétition d'action, appliquée aussi par l'agent exporté, passe en premier. Le biais tanh, gSDE, TQC et la répétition à l'entraînement seule sont écartés. Le masquage de la progression attend #37.

Protocole figé avant les runs. Socle commun : SAC, h4, seed 0, 8 environnements, GPU, départs aléatoires, météo, 5 m/s, 500 000 pas simulés par config, une mise à jour par décision. C0 est le témoin, soit les checkpoints du run 2M. Les quatre configs testées :

- C1 : k = 4, γ = 0,99 ;
- C2 : k = 2, γ = 0,99 ;
- C3 : k = 4, retour sur 3 décisions ;
- C4 : k = 4, γ = 0,98.

Mesures par `scripts/probe_sac.py` à 250 000 et 500 000 pas simulés, circuits train seulement.

Une config est retenue si, à 500 000 pas :
- (Q 5 m/s − Q 2 m/s) / écart des têtes dépasse 1 ;
- la vitesse que préfère le critique dépasse 4 m/s ;
- la progression moyenne au départ officiel atteint au moins 1,5 fois celle de C0 (0,38 tour, donc 0,57) ;
- cette progression ne baisse pas entre 250 000 et 500 000 pas.

Départage : la plus forte progression, puis la config la plus simple. Une seule seed : c'est un criblage, pas une comparaison. La validation n'est pas utilisée pour choisir. Pourquoi : un critique qui ne voit pas la vitesse rend vaine une campagne plus longue.

## 2026-12-09 · [Évaluation] Criblage SAC de driver3 : aucune config ne passe la règle figée (E-24)

Résultats à 500 000 pas simulés, sur les 15 circuits train au départ officiel, avec 2000 décisions au plus (`runs/e-24/screen-*/probe.json`, hors Git). C0, le témoin, fait 0,38 tour.

| Config | Progression | Fin des courses | (Q5 − Q2) / écart | Vitesse préférée |
|---|---|---|---|---|
| C1 (k = 4) | 0,29 tour | 11 temps écoulés, 4 DNF | −0,92 | 0 m/s |
| C2 (k = 2) | **0,60 tour**, contre 0,14 à 250k | 12 temps écoulés, 3 DNF, consigne médiane 2,5 m/s | −0,23 | 1 m/s |
| C3 (k = 4, n = 3) | 0,22 tour | — | −1,71 | −2 m/s |
| C4 (k = 4, γ = 0,98) | 0,22 tour | 14 DNF | −0,55 | −2 m/s |

C2 est la seule config à passer le critère de conduite. Aucune ne passe le critère du critique, donc aucune n'est retenue.

Deux limites du protocole, constatées après coup :
- À pas simulés égaux, k = 4 fait quatre fois moins de mises à jour que C0 : 125 000 contre 500 000. Elle a aussi tourné quatre fois moins longtemps (12 min contre 45).
- Les états de la sonde du critique viennent du pilote scripté. Il roule plus vite que SAC : ces états ne sont pas ceux où la politique décide, et le critique peut y préférer freiner à raison.

Pourquoi : on consigne le résultat tel quel ; toute suite passe par un nouveau protocole.

## 2026-12-09 · [Évaluation] SAC de driver3 : protocole du run long k = 2, figé avant le run (E-24)

Choix de Thibaud après le criblage : on prolonge C2 seul. Réglages :
- SAC, h4, seed 0, 8 environnements, GPU, départs aléatoires, météo, 5 m/s ;
- k = 2, γ = 0,99, retour sur 1 décision ;
- buffer de 750 000 décisions, environ 3 Go : il couvre la moitié du run ;
- 1 500 000 décisions, soit environ 3 000 000 pas simulés, avec un checkpoint toutes les 125 000 décisions.

Sélection, uniquement sur les circuits train : chaque checkpoint et le modèle final passent par `scripts/probe_sac.py`. On retient la plus forte progression moyenne au départ officiel, puis le moins de DNF, puis le plus tôt. Le critère du critique est publié mais ne sert pas à choisir : ses états viennent du pilote scripté.

Le checkpoint retenu court ensuite une seule fois en validation : 4 circuits, nominal, seeds 0 à 2, 8000 décisions (`evaluate_drivers.py --checkpoint`). Aucun autre choix n'est fait sur la validation. Une seule seed, donc le résultat décrit ce run ; il ne prouve pas que k = 2 est meilleur. Pourquoi : C2 est la seule config qui conduise mieux que le témoin ; un buffer plus grand évite l'oubli observé à 300 000 dans le run 2M.

## 2026-12-11 · [Évaluation] SAC de driver3 : le run long k = 2 finit 7 courses sur 12 en validation (E-24)

Run `sac-h4-k2-seed0-3m-d` (commit `8c14097`, propre), mené au bout selon le protocole du 2026-12-09. Deux essais précédents avaient été arrêtés à la main ; l'un d'eux, relancé à l'identique, a suivi exactement la même courbe jusqu'à 600 000 décisions : à seed égale, le run est reproductible. Récompense moyenne par épisode d'entraînement : −181 à 225 000 décisions, +976 à 600 000, environ +1 240 vers 870 000, puis une baisse jusqu'à +540 à 1 500 000.

Sonde sur les 15 circuits train, au départ officiel, 2000 décisions au plus (`runs/e-24/sac-h4-k2-seed0-3m-d/probe.json`, hors Git) :

| Décisions | Progression | DNF | (Q5 − Q2) / écart | Vitesse préférée |
|---|---|---|---|---|
| 125 000 | 0,14 tour | 15/15 | −0,51 | 0 m/s |
| 250 000 | 0,60 tour | 3/15 | −0,23 | 1 m/s |
| 500 000 | 1,11 tour | 0/15 | 0,22 | 4 m/s |
| 875 000 | 1,22 tour | 0/15 | 0,44 | 5 m/s |
| **1 125 000** | **1,22 tour** | **0/15** | 0,67 | 5 m/s |
| 1 375 000 | 0,87 tour | 7/15 | 0,67 | 5 m/s |
| 1 500 000 (final) | 1,05 tour | 2/15 | 0,74 | 5 m/s |

En 2000 décisions (100 s), 1,22 tour représente environ 480 m, soit près de 4,8 m/s de moyenne pour une limite de 5 m/s. Le critique préfère désormais la vitesse maximale : la répétition d'action a levé le blocage diagnostiqué le 2026-12-09. La règle figée retient le checkpoint de 1 125 000 décisions.

Validation, mesurée une seule fois (4 circuits, nominal, seeds 0 à 2) : **7 courses finies sur 12**, contre 0 sur 12 pour le run 2M.
- Spielberg : 3/3, environ 211 s, tours de 70,3 à 70,6 s ;
- YasMarina : 3/3, environ 246 s, tours de 81,9 à 82,3 s ;
- Sochi : 1/3 en 287 s ; les deux autres sortent de piste vers 0,99 tour ;
- Montreal : 0/3, sortie de piste toujours vers 0,62 tour.

Les échecs ont lieu à des endroits fixes : ce sont des passages que le pilote ne sait pas prendre, pas des sorties au hasard. Après 1 250 000 décisions, la conduite se dégrade, au moment où le buffer de 750 000 décisions est plein, comme dans le run 2M au remplissage de son buffer de 300 000. Ce n'est pas démontré ; un buffer qui couvrirait tout le run demanderait environ 6 Go. Une seule seed : le résultat décrit ce run. `export_agent.py --checkpoint` exporte désormais un checkpoint enregistré, avec son empreinte, que `check_deliverables.py` relie déjà à son manifest. Pourquoi : premier driver3 qui finit des courses ; on consigne le résultat avant toute livraison.

## 2026-12-11 · [Évaluation] SAC de driver3 : l'agent exporté sur les 6 conditions de validation (E-24)

Le checkpoint retenu, exporté par `export_agent.py --checkpoint` (commit `949f103`, propre, écart de parité 5,7e-6, `verify_submission` valide), court sur les 4 circuits de validation, dans les 6 conditions, avec les seeds 0 à 2. Ce n'est pas une sélection : c'est une mesure du modèle déjà choisi. driver1 et driver2, tels qu'ils sont livrés, courent sur le même banc (`runs/e-24/*-validation-all.json`, hors Git).

| Pilote | Courses finies | Temps médian en nominal (s) |
|---|---|---|
| driver1 | 72/72 | Montreal 179,1 ; Sochi 287,2 ; Spielberg 213,3 ; YasMarina 246,7 |
| driver2 | 24/72 | Sochi 181,3 ; Spielberg 119,1 |
| driver3 (SAC) | 51/72 | Sochi 284,9 ; Spielberg 211,3 ; YasMarina 246,2 |

Pour driver3, Spielberg et YasMarina passent dans toutes les conditions (36/36), et Sochi passe 15 fois sur 18. Montreal échoue toujours (0/18) : vers 0,63 tour en nominal, et dès 0,06 tour avec une adhérence de 0,7. Sur les circuits qu'il finit, driver3 va à peu près aussi vite que driver1, qui reste plus fiable. En nominal, l'agent ONNX finit 8 courses sur 12, contre 7 pour le modèle SB3 : une course à Sochi diverge à partir d'un écart d'arrondi. Le décompte de la mesure figée reste 7 sur 12. Pourquoi : savoir où en est driver3 par rapport aux pilotes livrés avant toute livraison.

## 2026-12-11 · [Évaluation] SAC de driver3 : réplication du run long k = 2 à la seed 1, protocole figé avant le run (E-24)

Le 7 sur 12 de la seed 0 repose sur un seul run. On relance la même recette (entrée du 2026-12-09) avec la seed 1 : k = 2, γ = 0,99, buffer de 750 000 décisions, 1 500 000 décisions, un checkpoint toutes les 125 000. La sélection se fait comme pour la seed 0, sur les circuits train seulement : la plus forte progression au départ officiel, puis le moins de DNF, puis le plus tôt. Le checkpoint retenu court ensuite une seule fois en validation (4 circuits, nominal, seeds 0 à 2), puis, exporté, sur le banc des 6 conditions (entrée précédente).

Pour driver3, on gardera celle des deux seeds dont le checkpoint retenu a la meilleure progression sur train. La validation sert à décrire, pas à départager. Pourquoi : savoir si le résultat de la seed 0 tient sans choisir sur la validation.
