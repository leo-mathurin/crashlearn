# 5. Pilotes solo

Ce chapitre retrace la construction des pilotes solo, c'est-à-dire des pilotes entraînés et évalués seuls en piste. Chaque pilote est présenté dans le même ordre : son rôle, la démarche chronologique avec les décisions et leurs raisons, les résultats chiffrés, puis les limites connues. Les algorithmes sont décrits au chapitre 3 et les protocoles d'évaluation (pilote scripté témoin, campagnes, intervalles bootstrap, banc commun) au chapitre 4. Le chapitre 6 reprend le fil transversal de la généralisation et de la robustesse.

Deux termes reviennent dans tout le chapitre. Un pilote **réactif** décide à partir de la seule observation courante (une observation de 126 valeurs, voir le chapitre 2). Un pilote **à mémoire** décide à partir des quatre dernières observations empilées, soit 504 entrées. Un **plafond de vitesse** est une borne imposée à la vitesse cible commandée, inférieure aux 10 m/s permis par le simulateur.

## 5.1 driver1 : le pilote réactif fiable

### 5.1.1 Rôle

driver1 est confié à Léo Mathurin. C'est un pilote PPO réactif (chapitre 3) dont l'objectif est de finir toutes les courses, au prix du chrono. Il est le pilote fiable de l'équipe : il finit 93,6 % des courses sur circuits modifiés (memlog du 03/12/2026), mais il roule plus lentement que le témoin scripté.

### 5.1.2 Démarche

**Point de départ (E-18, E-19).** Le point de départ est le PPO réactif `ppo-h1` de la campagne E-18, seed 0, entraîné sur 5 007 360 interactions. Il finit 7 courses sur 12 sur les quatre circuits de validation en conditions nominales. Les quatre circuits de validation sont Montreal, Sochi, Spielberg et YasMarina.

**Le plafond de vitesse seul échoue.** Une première idée consiste à ralentir le pilote existant sans le réentraîner. Aucun plafond de 10 à 4 m/s ne fait finir les quatre circuits de validation. Le problème ne vient donc pas seulement de la vitesse.

**Adaptation à 5 m/s et départs diversifiés.** Deux adaptations de 2 027 520 interactions chacune, depuis le modèle source et avec un optimiseur neuf, font passer le pilote à 10 courses sur 12 : d'abord avec un plafond d'entraînement de 5 m/s sur les 15 circuits d'entraînement, puis avec des départs diversifiés (point de départ tiré au hasard le long du circuit, décalage latéral de ±0,2 m, cap de ±0,1 rad).

**Ablation de la progression (memlog du 10/11).** Une **ablation** consiste à retirer un élément d'un modèle pour mesurer son rôle. Le script `scripts/ablate_progress.py` met à zéro, dans l'acteur et dans le critique, les poids de première couche qui relient le sinus et le cosinus de la progression et le nombre de tours accomplis (entrées 102 à 104 de l'observation). Aucune interaction n'est ajoutée. Le pilote passe à 12 courses sur 12. L'hypothèse retenue est que la progression, qui part du départ de chaque voiture, permet au pilote de reconnaître sa position sur un circuit d'entraînement et de réciter sa conduite (section 6.1). Elle n'a pas été testée directement ; le memlog et le README de driver1 la présentent comme une hypothèse.

**Plafond d'inférence de 4,75 m/s et 400/400.** Sur une confirmation de 120 courses nouvelles, le modèle ablaté finit 118 courses, avec deux abandons à Montreal. Le plafond d'inférence le plus haut qui corrige ces deux abandons est de 4,75 m/s. Il s'applique globalement, sans réglage par circuit ni par seed, et les 13 tenseurs appris restent identiques. Il est retenu sur les 132 courses de sélection (les 12 cas, les 120 courses de confirmation), qui finissent toutes. L'agent ONNX est ensuite figé par ses empreintes (*hashes*), puis lancé sur 400 courses nouvelles (seeds 200 à 299) dans l'image du tournoi : 400 courses sur 400 sont finies.

**Correction du 19/11.** Une remarque de méthode de Thibaud a conduit à corriger la portée de ce résultat. Les quatre circuits de validation ont servi à choisir l'ablation et le plafond ; les seeds 200 à 299 ne changent que le bruit du moteur. Le 400/400 est donc une mesure optimiste sur les cartes de sélection, et non une estimation hors échantillon. La généralisation se juge sur des circuits que le pilote n'a jamais servi à choisir : les circuits de test, scellés, et le banc de circuits modifiés (chapitre 6).

**Réentraînement sous météo (E-23, memlog du 12/11).** Sous la météo du tournoi (friction qui change en pleine course, section 6.4), l'ancien driver1 échoue surtout à Montreal. Une campagne fixée avant tout résultat compare trois variantes, chacune depuis le modèle source, sur 2 027 520 interactions, avec trois seeds : A (météo changeante, 25 % d'épisodes nominaux), B (A avec la friction courante en entrée du réseau) et C (même adaptation sans météo). Chaque seed de A passe par la chaîne de driver1 : progression masquée, plafond de 4,75 m/s, poids adversaires à zéro. Le candidat retenu est A seed 2 dérivé, qui finit le plus de courses de validation (67 sur 72). Il remplace l'ancien driver1 parce qu'il finit 400/400 en nominal et strictement plus de courses météo neuves. La friction en entrée n'est pas retenue : B finit 5 courses météo de plus que A sur 108, sous le seuil de 10 fixé d'avance, et perd en nominal.

**Borne selon l'adhérence (E-49, memlog du 12/11).** L'agent livré borne sa vitesse à 4,75 × μ^0,5 m/s, où μ est l'adhérence courante lue dans `info["friction_current"]`. À μ = 1, la borne vaut l'ancien plafond ; à μ = 0,7, elle vaut 3,97 m/s. L'exposant 0,5 vient de la physique : la vitesse maximale en virage varie comme la racine de l'adhérence (section 6.4). Le protocole retient le plus petit exposant parmi 0,5, 0,75 et 1 qui finit les 280 cas de sélection ; la borne s'ajoute à l'agent sans modifier le modèle. La confirmation sur 800 courses météo neuves donne 800 sur 800.

**Poids adversaires à zéro (memlog du 12/11).** Les poids d'entrée des colonnes d'adversaires (entrées 105 à 125) n'avaient jamais reçu de gradient en entraînement solo, où ces entrées valent zéro. Leur valeur d'initialisation décalait les actions jusqu'à 0,25 en présence de voitures adverses. Une dérivation sans interaction les met à zéro dans driver1 et driver2. Seul en piste, rien ne change : 40 courses de driver1 et 20 de driver2 sont identiques avant et après.

### 5.1.3 Résultats

*Tableau 5.1 : du réactif E-18 au livrable de la première version de driver1, validation nominale (`docs/results/driver1/README.md`).*

| Étape | Validation nominale | Ce qui change |
|---|---:|---|
| Réactif E-18, seed 0 | 7/12 | point de départ, 5 007 360 interactions |
| Adaptation, plafond 5 m/s | 10/12 | 2 027 520 interactions sur les 15 circuits d'entraînement |
| Départs diversifiés | 10/12 | départ tiré au hasard, décalage latéral et de cap |
| Connexions de progression retirées | 12/12 | poids mis à zéro, sans interaction |
| Même modèle, seeds 100 à 129 | 118/120 | confirmation, 2 abandons à Montreal |
| Plafond d'inférence 4,75 m/s | 132/132 | mêmes tenseurs appris |
| Agent ONNX figé, seeds 200 à 299 | 400/400 | 100 courses sur 100 par circuit |

Le coût en temps du plafond est mesuré : sur les 118 courses finies par les modèles à 5 et à 4,75 m/s, le temps total médian passe de 236,17 s à 247,57 s.

*Tableau 5.2 : confirmation d'E-23 sur les 4 circuits de validation, courses neuves (`docs/results/e-23/README.md`).*

| Confirmation | Ancien driver1 | Nouveau driver1 |
|---|---:|---:|
| Météo changeante, seeds 300 à 349 | 162/200 | 195/200 |
| Adhérence 0,7, seeds 300 à 309 | 28/40 | 34/40 |
| Forte pluie (adhérence 0,7 et bruit 0,1), seeds 300 à 309 | 28/40 | 33/40 |
| Nominal, seeds 200 à 299, agent ONNX figé | 400/400 | 400/400 |

Au total, le nouveau driver1 finit 262 courses météo sur 280, contre 218 pour l'ancien. Le gain vient de Montreal : 15 courses météo finies sur 70 avant, 55 sur 70 après.

*Tableau 5.3 : sélection de l'exposant de la borne d'adhérence sur les 280 cas de sélection d'E-49 (`docs/results/e-49/README.md`).*

| Exposant k | Courses finies | Temps médian des finisseurs |
|---|---:|---:|
| 0 (sans borne) | 260/280 | 247,4 s |
| 0,5 | 280/280 | 256,0 s |
| 0,75 | 280/280 | 276,8 s |
| 1 | 260/280 | 280,5 s |

À k = 1, la voiture devient trop lente à Sochi sous 0,7 et abandonne par stagnation (20 abandons).

*Tableau 5.4 : confirmation d'E-49, courses neuves sur les 4 circuits de validation, agent ONNX (`docs/results/e-49/README.md`).*

| Condition | Avant (E-23) | Après |
|---|---:|---:|
| Météo changeante, seeds 350 à 449 | 389/400 | 400/400 |
| Adhérence 0,7, seeds 350 à 399 | 162/200 | 200/200 |
| Forte pluie, seeds 350 à 399 | 165/200 | 200/200 |
| Nominal, seeds 200 à 299 | 400/400 | 400/400 |

Les 400 courses nominales sont identiques à celles d'E-23 (statut, progression, décisions, temps au tour, contacts), puisque la borne ne joue pas à μ = 1. Le coût est de +5,6 % de temps médian sous météo, de 247,6 s à 261,5 s sur les 716 courses finies par les deux versions.

*Tableau 5.5 : driver1 sur le banc de circuits modifiés (E-60, 135 courses, `docs/results/e-60/README.md`). Le chrono est le temps médian rapporté à celui du témoin scripté sur les mêmes courses.*

| Partition | Arrivées | Chrono relatif au témoin |
|---|---:|---:|
| Entraînement (45 courses) | 93,3 % | ×1,28 |
| Validation (12 courses) | 100 % | ×1,18 |
| Circuits modifiés (78 courses) | 93,6 % | ×1,25 |

Le détail par transformation est au tableau 6.3 du chapitre 6.

### 5.1.4 Limites connues

- **Une mesure de sélection.** Les 400/400 d'E-23 et les 800/800 d'E-49 portent sur les quatre circuits de validation qui ont servi à choisir le plafond et l'exposant. Les seeds de course ne sont pas des entraînements indépendants : l'ensemble provient d'un seul entraînement.
- **Part de la météo non isolée (E-23).** Avant dérivation, la variante C, sans météo, finit 74 courses météo sur 108, contre 61 pour A. Le protocole ne retenait que les A dérivés, et C dérivé n'a pas été évalué. Le gain sur l'ancien driver1 peut venir des interactions ajoutées autant que de la météo.
- **Dépendance à `friction_current` (E-49).** La borne suppose que le tournoi fournit l'adhérence, comme le sujet l'annonce. Absente ou non numérique, elle vaut 1 et l'agent roule comme dans E-23 ; une valeur hors de [0,05 ; 1] est ramenée dans cet intervalle.
- **Lenteur.** Le chrono est de 18 % à 28 % supérieur à celui du témoin scripté selon la partition (tableau 5.5), conséquence du plafond global. Ce constat motive le rôle de driver2 (section 5.2.5).
- **Faiblesses sur circuits modifiés.** Voir le chapitre 6 : sens inverse (YasMarina) et couloir rétréci (Montreal).
- **Anomalies ouvertes.** Un abandon systématique à Hockenheim, circuit d'entraînement, au troisième tour (suivi E-68), et, sur un replay de Hockenheim du 01/12/2026, un braquage qui oscille, des trajectoires éloignées de la ligne idéale et une arrivée au pas 4 465 contre environ 2 600 pour driver2 (suivi E-69). Les deux restent à examiner.
- **Adversaires.** Le comportement avec des voitures adverses n'est pas mesuré.

## 5.2 driver2 : de la mémoire au pilote rapide

### 5.2.1 Rôle

driver2 est confié à Lucas Noirie. Son rôle a changé en cours de projet. Il a d'abord été le pilote à mémoire, destiné à vérifier si l'historique des observations aide la conduite. Depuis le 03/12/2026, il est le **pilote rapide** : il garde la recette qui évite le par-cœur et cherche le meilleur chrono, là où driver1 cherche la fiabilité.

### 5.2.2 La mémoire (E-13, E-18)

**Pourquoi une mémoire.** Une observation isolée ne renseigne ni sur une glissade naissante ni sur la vitesse relative d'un adversaire (chapitre 2). E-13 (memlog du 23/10) construit donc des pilotes qui empilent leurs quatre dernières observations dans une mémoire indexée par voiture, et non par instance de l'agent. Le tournoi n'impose pas une instance par voiture. La mémoire est remise à zéro dès que le pas n'est pas le suivant, et la première observation de l'épisode est recopiée quatre fois, comme à l'entraînement. Le pilote réactif reste sans état et sert de repli.

**Protocole E-18 (figé avant les résultats, memlog du 30/10 et du 01/11).** Le PPO à 4 observations (`ppo-h4`, 504 entrées) est comparé à un PPO réactif identique (`ppo-h1`, 126 entrées). Les deux ont le même code, les mêmes hyperparamètres, les mêmes 5 seeds et 5 007 360 interactions chacun. Comparer un PPO à un script mesurerait l'apprentissage, et non la mémoire. Le critère est écrit d'avance : un intervalle bootstrap à 95 % de la différence `h4 − h1` par seed d'entraînement (chapitre 4) doit exclure 0, sinon la conclusion est « non concluant ». Chaque modèle court 105 courses, en conditions nominales et perturbées (adhérence de 0,5, bruit LiDAR de 0,1, marge de sortie de piste de 0,50 m), sur les circuits d'entraînement et de validation.

*Tableau 5.6 : résultats d'E-18, moyenne sur les 5 seeds (`docs/results/e-18/README.md`).*

| Partition et condition | `ppo-h1` | `ppo-h4` | Conclusion |
|---|---:|---:|---|
| Entraînement, nominal | 76,9 % | 93,8 % | h4 plus fiable |
| Validation, nominal | 41,7 % | 45,0 % | non concluant |
| Validation, adhérence 0,5 | 8,3 % | 11,7 % | non concluant |
| Validation, forte pluie | 6,7 % | 10,0 % | non concluant |

La mémoire aide nettement sur les circuits d'entraînement et pas sur la validation. Un tel profil, où le gain n'existe que sur des circuits déjà vus, est la signature d'un apprentissage par cœur (section 6.1). La conclusion d'E-18 sur la validation est « non concluant » : avec cinq seeds, l'intervalle reste large, ce qui ne prouve pas que la mémoire soit inutile.

L'agent livré alors comme `driver2` est `ppo-h4` seed 1, retenu parce qu'il maximise les finitions nominales de validation (6 sur 12).

### 5.2.3 L'ancien modèle et son par-cœur révélé par E-60

La campagne E-60 (chapitre 6) mesure le driver2 livré sur 135 courses, dont des circuits modifiés qu'aucun pilote n'a jamais vus.

*Tableau 5.7 : ancien driver2 sur le banc E-60 (`docs/results/e-60/README.md`). Le chrono est rapporté au témoin scripté.*

| Partition | Arrivées | Chrono relatif au témoin |
|---|---:|---:|
| Entraînement (45 courses) | 100 % | ×0,72 |
| Validation (12 courses) | 33,3 % | ×0,72 |
| Circuits modifiés (78 courses) | 52,6 % | ×0,72 |

En validation, cette mesure donne 4 courses finies sur 12, contre 6 sur 12 lors de sa sélection dans E-18 (section 5.2.2). E-18 évaluait le modèle d'entraînement, E-60 l'agent livré ; l'écart n'est pas expliqué à ce jour. Le pilote finit tous ses circuits d'entraînement, et il est 28 % plus rapide que le témoin quand il finit. Mais il n'en finit qu'un tiers en validation. Ses abandons suivent le circuit d'origine, modifié ou non : 0 arrivée sur 18 courses pour Montreal et YasMarina, officiels ou modifiés ; 18 sur 18 pour Spielberg et Norisring ; 9 sur 18 pour Sochi. La transformation du circuit n'explique donc pas ses échecs : il échoue déjà sur les circuits de base qu'il n'a pas appris. C'est ce constat, croisé avec E-18, qui lance E-57.

### 5.2.4 Les recettes E-57

**Question et recette.** E-57 (protocole figé le 25/11, avant le premier run) teste si la mémoire sert à s'adapter, à condition que le pilote ne puisse plus apprendre ses circuits par cœur. La recette commune reprend ce qui a fiabilisé driver1, sans correction après coup :
- départs aléatoires ;
- météo changeante ;
- progression retirée dès l'entraînement (`--progress-blind`) ;
- plafond d'entraînement de 5 m/s ;
- circuits modifiés avec une probabilité de 30 % par épisode (`--track-variants 0.3`).

Les mécanismes sont expliqués au chapitre 6. Trois bras de 5 seeds chacun, à 5 007 360 interactions, sont comparés : `h1` (une observation), `h4` (quatre observations) et `h4-dropout` (quatre observations avec un **dropout** de 10 % sur les entrées, section 6.2.4). Les circuits modifiés font partie de la recette : leur effet ne peut donc pas être séparé de celui du reste. L'évaluation compte 195 courses par modèle ; le tableau 5.8 utilise les 90 courses nominales sur circuits inédits, soit 450 par bras.

*Tableau 5.8 : arrivées sur circuits inédits, nominal, 450 courses par bras (`docs/results/e-57/README.md`, branche `feat/e-57-driver2-recipes`).*

| Bras | Arrivées | Taux |
|---|---:|---:|
| `h1` | 373/450 | 82,9 % |
| `h4` | 354/450 | 78,7 % |
| `h4-dropout` | 254/450 | 56,4 % |

*Tableau 5.9 : comparaisons appariées par seed d'entraînement, bootstrap à 95 % sur 5 seeds (10 000 tirages).*

| Comparaison | Écart d'arrivée | Écart de chrono | Verdict |
|---|---|---|---|
| `h4 − h1` | −4,2 points (−15,8 à +6,7) | +0,85 s (−0,64 à +2,15) | non concluant |
| `h4-dropout − h4` | −22,2 points (−59,3 à +5,1) | +3,29 s (+1,24 à +5,33) | dropout plus lent |

**Bilan et décision (memlog du 26/11).** La mémoire n'apporte aucun gain concluant : `h4` finit un peu moins de courses que `h1`, avec un écart dont l'intervalle contient 0. Le dropout à 10 % n'est pas établi comme moins fiable (son intervalle d'arrivée contient 0 ; sur la seed 4, il finit 5 courses sur 90 contre 85 pour `h4`), mais il augmente le chrono de façon concluante sur les courses finies par les deux bras. La règle fixée avant les runs écarte une piste qui ne bat pas sa référence. L'équipe garde donc `h1` comme référence de la campagne et écarte le dropout à 10 %. Le pilote réactif suffit : la mémoire n'est pas retenue pour driver2.

### 5.2.5 Le nouveau rôle : pilote rapide (E-70)

**Raison du changement (memlog du 03/12).** Avec la recette d'E-57, rien ne distingue plus driver2 de driver1 : tous deux sont des PPO réactifs sans progression, entraînés sur circuits modifiés. Or driver1 est fiable mais 18 % à 28 % plus lent que le témoin scripté, bridé par un plafond global de 4,75 m/s. Le témoin règle sa vitesse sur la distance libre devant lui, jusqu'à 7 m/s, et finit tout le banc E-60. driver2 prend donc le rôle du pilote rapide.

**Hypothèse.** Le plafond a fiabilisé driver1 à une époque où le pilote récitait ses circuits. Avec une recette qui empêche le par-cœur, le pilote pourrait apprendre à ralentir là où il le faut, et le plafond pourrait monter.

**Protocole de la phase 1 (figé le 03/12, avant le premier run).** Même recette que le bras `h1` d'E-57, à plafond près : 5 seeds par bras, 5 007 360 interactions, 15 circuits d'entraînement.

*Tableau 5.10 : bras de la campagne E-70 (`docs/results/e-70/README.md`, branche `feature/e-70-rendre-driver2-rapide-lever-le-plafond-de`).*

| Bras | Plafond | Runs | Rôle dans la campagne |
|---|---:|---:|---|
| `h1` | 5 m/s | déjà faits (E-57) | référence du rôle |
| `cap6` | 6 m/s | 5 | pas intermédiaire, pour localiser une perte de fiabilité |
| `cap7` | 7 m/s | 5 | vitesse de pointe du témoin scripté |

On ne va pas au-delà de 7 m/s : rien ne montre qu'une voiture peut finir plus vite que le témoin, et chaque pas coûte cinq runs. La règle d'abandon du banc commun (chapitre 4) décide du sort de chaque bras contre `h1` : un bras est poursuivi s'il est plus fiable, ou plus rapide sans être moins fiable ; sinon il est arrêté et noté dans le memlog. Si les deux sont poursuivis, le plus rapide est gardé et sa meilleure seed devient candidat driver2, exporté avec la borne d'adhérence de driver1, puis classé contre driver1 et l'ancien driver2.

Une phase 2, prévue, imiterait le témoin scripté par clonage de comportement avant de poursuivre en PPO (E-67). Elle n'est pas écrite.

**Résultats.** La campagne est figée, mais elle n'est pas lancée à la date de rédaction. Ses résultats et le premier classement du banc commun seront présentés dans une version ultérieure du dossier.

### 5.2.6 Limites connues

- **Le livrable actuel est l'ancien modèle.** `submission/driver2` est encore `ppo-h4` seed 1 d'E-18. Il termine 33 % de la validation et 52,6 % des circuits modifiés (tableau 5.7). Il reste livrable à ce titre, mais n'est pas le pilote visé.
- **Effets confondus dans E-57.** La recette regroupe cinq changements ; le protocole n'isole pas le rôle de chacun.
- **Mémoire non concluante.** Cinq seeds ne suffisent pas à exclure un petit effet de la mémoire, positif ou négatif. Le choix de `h1` repose sur l'absence de gain mesuré.
- **Effet du plafond non mesuré.** L'effet de plafonds de 6 et 7 m/s sur le chrono et la fiabilité reste à mesurer (E-70).

## 5.3 driver3 : SAC avec historique

driver3 est confié à Thibaud Combaz-Deville. Il utilise l'algorithme SAC (chapitre 3) avec un historique d'observations, pour comparer une autre famille d'algorithmes à PPO, à observations et protocole comparables (ticket E-24). Ce pilote est prévu et n'a pas commencé ; ses résultats seront présentés dans une version ultérieure.

## 5.4 Synthèse comparative

*Tableau 5.11 : état des pilotes solo au 03/12/2026. Le meilleur résultat mesuré est le taux d'arrivée sur les circuits modifiés du banc E-60 (78 courses par pilote), le seul banc commun à ce jour.*

| Pilote | Rôle | Méthode | État | Meilleur résultat mesuré |
|---|---|---|---|---|
| driver1 (Léo) | fiabilité | PPO réactif, progression retirée, plafond 4,75 m/s, borne d'adhérence | livré | 93,6 % sur circuits modifiés (×1,25 du témoin) ; 400/400 nominal et 800/800 météo sur les cartes de sélection |
| driver2 (Lucas), ancien modèle | mémoire | PPO à 4 observations | livré, remplacé en vue | 52,6 % sur circuits modifiés (×0,72 du témoin) |
| driver2 (Lucas), nouveau rôle | vitesse | PPO réactif, recette E-57, plafond 6 à 7 m/s | campagne E-70 figée, non lancée | aucun résultat ; recette `h1` d'E-57 : 82,9 % sur circuits inédits (nominal) |
| driver3 (Thibaud) | comparer une autre famille d'algorithmes | SAC avec historique | prévu, non commencé | aucun |

Trois enseignements se dégagent. Une fiabilité parfaite sur les circuits qui ont servi à choisir un réglage ne dit rien d'un circuit nouveau, ce qui a imposé le banc de circuits modifiés. La mémoire des observations n'a pas montré de gain concluant dès que le pilote ne peut plus réciter ses circuits. Enfin, la fiabilité de driver1 s'est payée en vitesse, ce qui motive la répartition des rôles entre driver1 et driver2.

---

*Sources : `docs/results/driver1/README.md`, `docs/results/e-18/README.md`, `docs/results/e-23/README.md`, `docs/results/e-49/README.md`, `docs/results/e-60/README.md` (branche `feat/e-60-modified-tracks`), `docs/results/e-57/README.md` (branche `feat/e-57-driver2-recipes`), `docs/results/e-70/README.md` et `docs/results/bench-v1/README.md` (branche `feature/e-70-rendre-driver2-rapide-lever-le-plafond-de`), `docs/history.md`, memlog du 23/10 (mémoire par voiture), du 30/10 et du 01/11 (protocole E-18), du 10/11 (campagne E-18, adaptation et ablation, driver1 à 400/400), du 12/11 (poids adversaires, E-23, E-49), du 19/11 (correction du 400/400), du 25/11 (E-60, E-57), du 26/11 (bilan E-57) et du 03/12/2026 (E-59, E-70).*
