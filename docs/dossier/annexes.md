# Annexes

## A. Glossaire

Les termes sont classés par ordre alphabétique. Chacun renvoie, quand c'est utile, au chapitre où il est introduit.

**Ablation.** Expérience qui retire un élément d'un système pour mesurer ce qu'il apporte. Exemple : masquer les entrées de progression d'un pilote pour vérifier qu'il n'en dépend plus.

**Abandon (DNF, *did not finish*).** Élimination d'une voiture : sortie du couloir de piste, ou moins de 1 m de progression en 10 s (chapitre 1).

**Actualisation (facteur γ).** Nombre entre 0 et 1 qui pondère les récompenses futures : une récompense reçue *k* pas plus tard compte γ<sup>k</sup>. Avec γ = 0,99, l'agent privilégie les gains proches (chapitre 2).

**Action.** Commande envoyée au simulateur à chaque décision : ici, une vitesse cible et un angle de braquage.

**Agent.** Entité qui observe un environnement et y agit. Ici, le pilote.

**Artefact (W&B).** Ensemble de fichiers versionné par Weights & Biases. Nos résultats de courses bruts y sont stockés (chapitre 8).

**Banc d'évaluation.** Ensemble fixé de courses, d'indicateurs et de règles de score, qui permet de comparer des pilotes sur les mêmes bases (chapitre 4).

**Bootstrap (intervalle).** Méthode statistique qui estime l'incertitude d'une mesure en la recalculant sur de nombreux rééchantillonnages des données. Un intervalle à 95 % qui contient 0 signifie que l'écart observé n'est pas distinguable du hasard.

**Checkpoint.** Sauvegarde de l'état d'un entraînement (poids, optimiseur) à un instant donné, qui permet de reprendre après une interruption.

**Clonage de comportement (imitation).** Entraînement supervisé d'un réseau à reproduire les actions d'un autre pilote, ici le pilote scripté, avant de continuer par renforcement.

**CI (intégration continue).** Exécution automatique de contrôles (analyse, tests, entraînement court, export) à chaque modification proposée du code (chapitre 8).

**Conventional Commits.** Format normalisé des messages de commit (`feat:`, `fix:`, `docs:`…), vérifié automatiquement.

**DQN (*Deep Q-Network*).** Algorithme de renforcement qui choisit parmi un nombre fini d'actions. Il ne s'applique pas sans discrétiser une commande continue (chapitre 2).

**Dérivation.** Transformation d'un modèle appris sans interaction supplémentaire avec le simulateur, par exemple le masquage de la progression ou la mise à zéro de poids (chapitre 8).

**Docker.** Outil qui exécute un programme dans un conteneur dont le système et les bibliothèques sont figés. L'image du tournoi et notre image GPU garantissent des versions identiques.

**Élo (classement).** Système de notation, issu des échecs, qui attribue à chaque participant un score déduit de ses résultats face aux autres (chapitre 7).

**Environnement.** Ce avec quoi l'agent interagit : le simulateur, le circuit et la météo (chapitre 2). Dans le code, `CrashLearnEnv`.

**Épisode.** Une course complète, du départ à l'arrivée ou à l'abandon (chapitre 2).

**Exploiteur.** Dans une ligue, adversaire construit pour trouver les faiblesses du champion courant (chapitre 7).

**Feature.** Grandeur calculée à partir de l'observation brute et donnée en entrée au réseau. Nos 126 features sont définies une seule fois et partagées entre entraînement et inférence (chapitres 2 et 8).

**Feature dropout.** Technique qui met à zéro au hasard certaines entrées du réseau pendant l'entraînement, pour qu'il ne dépende pas d'une seule d'entre elles. Testée à 10 % dans E-57 et écartée (chapitre 9).

**Généralisation.** Capacité d'un pilote à bien conduire sur des circuits qu'il n'a jamais rencontrés (chapitre 1).

**Gymnasium.** Bibliothèque Python qui définit l'interface standard d'un environnement d'apprentissage par renforcement.

**Hyperparamètre.** Réglage de l'algorithme d'apprentissage, fixé avant l'entraînement et non appris : taux d'apprentissage, taille de lot, γ…

**Interaction (pas d'entraînement).** Une décision de l'agent suivie de la réponse de l'environnement. Les budgets se comptent en interactions : 5 007 360 pour une campagne.

**LiDAR.** Capteur qui émet des faisceaux et mesure la distance du premier obstacle dans chaque direction. Le nôtre compte 100 rayons sur 360° (chapitre 1).

**Ligue.** Ensemble d'adversaires variés contre lesquels le champion s'entraîne et se mesure (chapitre 7).

**Manifest.** Fichier qui enregistre les paramètres, les versions, le commit et le déroulement d'un run d'entraînement (chapitre 8).

**MDP (processus de décision markovien).** Cadre mathématique de l'apprentissage par renforcement : un état, des actions, des transitions et une récompense, où l'état présent suffit à décider (chapitre 2).

**Mémoire (historique d'observations).** Empilement des quatre dernières observations donné en entrée au réseau, pour lui renseigner sur la dynamique récente (chapitre 5).

**Nominal.** Condition d'évaluation aux valeurs officielles de friction et de bruit LiDAR, sans perturbation.

**Observation.** Ce que l'agent perçoit de l'environnement à un instant donné : ici 126 valeurs normalisées.

**ONNX (*Open Neural Network Exchange*).** Format ouvert d'échange de réseaux de neurones, imposé pour la livraison. Nos modèles utilisent l'opset 17, la version de la spécification.

**Opset.** Version du jeu d'opérateurs d'ONNX. Le sujet impose 17 au plus.

**Parité numérique.** Vérification que le modèle exporté calcule les mêmes sorties que le modèle entraîné, à une tolérance donnée (10⁻⁵ pour nous).

**PBT (*Population Based Training*).** Méthode qui entraîne une population de modèles en parallèle : les moins bons copient les meilleurs et perturbent leurs hyperparamètres (Jaderberg et al., 2017). Prévue pour `driver4` (chapitre 7).

**Pilote scripté.** Pilote écrit à la main, sans apprentissage, qui vise la direction la plus dégagée du LiDAR. Il sert de témoin et de référence de temps (chapitre 1).

**Plafond de vitesse.** Borne supérieure imposée à la vitesse commandée par un pilote. Réglée à la main dans nos pilotes (chapitre 9).

**Politique.** Règle par laquelle l'agent choisit son action à partir de son observation, notée π. Ici, un réseau de neurones (chapitre 2).

**PPO (*Proximal Policy Optimization*).** Algorithme de renforcement qui améliore une politique par petits pas, en limitant l'écart entre l'ancienne et la nouvelle (Schulman et al., 2017). Notre algorithme de référence (chapitre 3).

**Récompense.** Nombre réel que l'environnement renvoie après chaque action pour en évaluer l'effet (chapitre 2).

**Recette.** Combinaison de réglages d'entraînement (départs aléatoires, météo changeante, progression masquée, plafond, circuits modifiés) appliquée de façon identique à plusieurs bras d'une expérience.

**Reproductibilité.** Possibilité de rejouer un résultat à partir du code, de la configuration et de la graine qui l'ont produit.

**Retour.** Somme des récompenses futures, pondérées par l'actualisation. C'est ce que l'agent cherche à maximiser (chapitre 2).

**RL (apprentissage par renforcement, *reinforcement learning*).** Apprentissage par interaction avec un environnement, guidé par un signal de récompense éventuellement différé (chapitre 1).

**Run.** Un entraînement, avec sa graine, sa configuration et son manifest.

**SAC (*Soft Actor-Critic*).** Algorithme de renforcement hors politique pour actions continues, qui maximise la récompense tout en encourageant une politique variée (Haarnoja et al., 2018). Prévu pour `driver3` (chapitre 3).

**Seed (graine).** Valeur qui initialise un générateur aléatoire, pour que deux exécutions identiques donnent le même résultat. Nous comparons des pilotes sur plusieurs graines d'entraînement pour tenir compte de la variabilité.

**Stable-Baselines3.** Bibliothèque Python d'implémentations d'algorithmes de renforcement, dont PPO et SAC (Raffin et al., 2021).

**Terminaison et troncature.** Deux façons de finir un épisode : la terminaison (arrivée ou abandon) est un événement de la course, la troncature (limite de 8 000 décisions) est une borne de l'entraînement (chapitre 2).

**Test scellé.** Partition de quatre circuits réservée à la mesure finale, ouverte une seule fois après le gel du 17/01/2027 (chapitre 1).

**W&B (Weights & Biases).** Service de suivi d'expériences : courbes, paramètres, artefacts. Notre équipe y a une entité partagée (chapitre 8).

**Wrapper.** Couche qui entoure un environnement pour en modifier le comportement (historique, friction, scénarios) sans changer son code (chapitre 8).

## B. Chronologie des décisions

*Tableau B.1 : décisions datées, tirées des titres du memlog (`docs/memlog.md` et ses branches de travail au 03/12/2026).*

| Date | Catégorie | Décision |
|---|---|---|
| 14/09/2026 | Organisation | Lancement du projet : trois pilotes solo et un champion, dashboard en bonus |
| 16/09/2026 | MDP | Stack Python, Gymnasium, Stable-Baselines3, ONNX ; PPO en base, SAC en comparaison ; marche arrière conservée |
| 16/09/2026 | Reward | Récompense v0 proposée (progression ×1 000, primes, pénalités de contact) |
| 16/09/2026 | Simulateur | Import de la première archive, sans modification |
| 16/09/2026 | Simulateur | Audit de la première archive : six défauts relevés |
| 18/09/2026 | Outillage | CI (Ruff, Pytest, Commitlint), Conventional Commits, relecture croisée |
| 23/09/2026 | Évaluation | Partitions de circuits figées : 15 entraînement, 4 validation, 4 test scellé |
| 27/09/2026 | Pédagogie | Les défauts du simulateur peuvent être exploités : correction annulée, comportement du simulateur officiel légitime |
| 27/09/2026 | Reward | Pénalités de collision suspendues |
| 27/09/2026 | Simulateur | Nouvelle archive officielle du 18/09 importée sans modification |
| 27/09/2026 | Simulateur | Premiers exploits mesurés (Zandvoort, Sochi, Spa) |
| 28/09/2026 | MDP | Wrapper Gymnasium ; terminaison, troncature à 8 000 pas ; un contact ne termine jamais l'épisode |
| 28/09/2026 | Reward | Récompense provisoire du wrapper : progression seule |
| 28/09/2026 | Organisation | Création du memlog |
| 06/10/2026 | Organisation | Remise sans Git LFS |
| 06/10/2026 | Pédagogie | Marge de sortie de piste : se fier au code, ne jamais la recopier en dur |
| 09/10/2026 | Infrastructure | Station GPU validée ; périmètre de la documentation versionnée |
| 14/10/2026 | MDP | Features uniques de 126 entrées, adversaires masqués aussi en solo |
| 14/10/2026 | Reward | Récompense v1 : progression en mètres, primes réduites, abandon à −200, contacts à poids nul |
| 23/10/2026 | MDP | Mémoire temporelle indexée par voiture, remise à zéro au moindre écart de pas |
| 30/10/2026 | Évaluation | Protocole E-18 : mémoire contre PPO réactif identique |
| 30/10/2026 | Évaluation | Pilote scripté déterministe : les 15 cartes d'entraînement sont bouclées |
| 01/11/2026 | Évaluation | Protocole E-18 aligné sur le document d'expériences |
| 01/11/2026 | Évaluation | Témoin : une voiture arrivée continue de rouler sur les courses courtes |
| 01/11/2026 | Reward | Récompense v1 inchangée après revue (contacts, marche arrière, raccourci de Sochi) |
| 09/11/2026 | Entraînement | Budget de campagne de 5 000 000 d'interactions sur GPU |
| 09/11/2026 | Entraînement | Cache de géométrie des cartes et un circuit par travailleur |
| 09/11/2026 | Outillage | Runs reprenables et agents ONNX autonomes |
| 10/11/2026 | Entraînement | Fiabilité du réactif : adaptation et ablation de la progression |
| 10/11/2026 | Évaluation | Campagne E-18 : apport de la mémoire non concluant |
| 10/11/2026 | Livraison | `driver1` à 400/400 avec un plafond d'inférence de 4,75 m/s |
| 12/11/2026 | Évaluation | Protocole E-23 figé avant les résultats |
| 12/11/2026 | Évaluation | Protocole E-49 figé avant les essais |
| 12/11/2026 | Livraison | `driver1` réentraîné sous météo changeante |
| 12/11/2026 | Livraison | `driver1` ralentit selon la friction : 800/800 sous météo |
| 12/11/2026 | Livraison | Modèles livrés sans LFS, provenance contrôlée |
| 12/11/2026 | Livraison | Poids adversaires des pilotes solo mis à zéro |
| 12/11/2026 | Livraison | Soumission contrôlée dans un processus partagé |
| 12/11/2026 | Outillage | Dashboard de course : scène 3D, Bun et Three.js |
| 12/11/2026 | Outillage | Dashboard : voiture suivie, décor, flou des panneaux retiré |
| 12/11/2026 | Outillage | Dashboard : fluidité, petites fenêtres, déplacement au clavier |
| 12/11/2026 | Outillage | Équipe W&B partagée |
| 12/11/2026 | Outillage | Résultats bruts dans W&B, hors Git |
| 12/11/2026 | Simulateur | Exploits mesurés : raccourcis rarement rentables, contacts gratuits ; pousseur latéral ajouté à la ligue |
| 19/11/2026 | Évaluation | Le 400/400 de `driver1` est une mesure sur les cartes de sélection |
| 20/11/2026 | Organisation | Feuille de route d'exploration (tickets E-59 à E-67) |
| 20/11/2026 | Outillage | Pull requests qui livrent un modèle fusionnées en merge commit |
| 20/11/2026 | Pédagogie | Suivi : voir le code tourner, un pilote par membre, un dossier de projet |
| 25/11/2026 | Entraînement | Progression masquée dès l'entraînement et feature dropout (E-57) |
| 25/11/2026 | Évaluation | Circuits modifiés : banc de généralisation sans ouvrir le test (E-60) |
| 26/11/2026 | Évaluation | Bilan E-57 : mémoire non concluante, dropout à 10 % écarté |
| 03/12/2026 | Entraînement | `driver2` devient le pilote rapide (E-70) |
| 03/12/2026 | Évaluation | Banc commun et classement figés avant leurs résultats (E-59) |

## C. Références

### C.1 Documents du dépôt

- `README.md` et `submission/README.md` : organisation, conventions, livraison ;
- `docs/memlog.md` : journal daté des décisions, source principale du dossier ;
- `docs/mdp.md`, `docs/features.md`, `docs/history.md`, `docs/weather.md` : formalisation du problème et de l'observation ;
- `docs/tracks.md`, `docs/audit_simulateur.md`, `docs/exploits.md`, `docs/scripted_driver.md` : circuits, simulateur, exploits, pilote témoin ;
- `docs/experiments.md`, `docs/station-gpu.md`, `docs/remise.md` : entraînements, station, remise ;
- `docs/bench.md` : banc commun d'évaluation ;
- `docs/results/*/README.md` : protocoles et résultats des campagnes (E-18, E-23, E-47, E-49, E-57, E-60, E-70, `driver1`, `opponent-weights`, `bench-v1`) ;
- `dashboard/README.md` : lecteur de replays ;
- `vendor/simulation/INSTRUCTIONS.md`, `vendor/simulation/env_simulation.py`, `vendor/PROVENANCE.md` : simulateur fourni ;
- `.github/workflows/` : workflows `ci.yml`, `commitlint.yml`, `dashboard.yml` et `mirror-epitech.yml`.

### C.2 Références scientifiques et logicielles

- Haarnoja, T., Zhou, A., Abbeel, P. et Levine, S. (2018). *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor.* Actes de la conférence ICML.
- Jaderberg, M. et al. (2017). *Population Based Training of Neural Networks.* arXiv.
- Raffin, A., Hill, A., Gleave, A., Kanervisto, A., Ernestus, M. et Dormann, N. (2021). *Stable-Baselines3: Reliable Reinforcement Learning Implementations.* Journal of Machine Learning Research, 22(268).
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A. et Klimov, O. (2017). *Proximal Policy Optimization Algorithms.* arXiv.
