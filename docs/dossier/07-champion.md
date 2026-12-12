# 7. Champion et adversité

Les chapitres précédents traitent des pilotes qui roulent seuls. Ce chapitre présente le dernier volet du sujet : un pilote entraîné à courir contre d'autres voitures. Il décrit ce que le sujet attend, le plan retenu et les éléments déjà en place. **Cette partie du projet n'est pas commencée au 03/12/2026 : le chapitre expose un plan et ne contient aucun résultat.**

## 7.1 Ce que le sujet et la pédagogie attendent

Le sujet demande un pilote par membre du groupe et un **champion**, entraîné à courir face à des adversaires (section 1.3). Le tournoi national réunit plusieurs voitures dans une même course, ce qui introduit deux situations absentes de la conduite solo : le **dépassement**, qui consiste à prendre la place d'une voiture plus lente, et la **collision**, un contact entre deux voitures. Le simulateur ne sanctionne pas les contacts (section 2.6), et les défauts du simulateur peuvent être exploités (section 1.6). Un contact peut donc être subi, évité ou recherché, selon ce qui rapporte.

Au premier suivi avec l'équipe pédagogique, l'intervenante a conseillé une technique multi-agents ou génétique, exécutée sur de gros GPU et placée au-dessus de l'apprentissage par renforcement profond. Au second suivi, du 20/11/2026, elle a confirmé que le projet avance dans la bonne voie et elle a demandé de voir le code tourner. Le format des courses du tournoi, le nombre de voitures et les circuits restent inconnus (section 1.2) : aucune tactique ne peut reposer sur un coéquipier, car deux de nos voitures ont peu de chances de se trouver dans la même course.

## 7.2 Plan retenu

Le plan combine quatre éléments. Aucun n'est réalisé.

*Tableau 7.1 : éléments du plan du champion et état au 03/12/2026 (memlog du 12/11 et du 20/11/2026, `docs/mdp.md`, `docs/exploits.md`).*

| Élément | Ticket | Contenu | État |
|---|---|---|---|
| Entraînement de `driver4` | E-52 | population de PPO entraînée par PBT, confiée à Tiziano Denaro | non commencé |
| Ligue d'adversaires | E-31 | pool d'adversaires contre lesquels le champion s'entraîne et se mesure | non commencé |
| Exploiteurs et classement Elo | E-65 | adversaires dédiés et classement des participants de la ligue | non commencé |
| Termes de récompense du champion | E-26 | dépassement confirmé, perte durable d'une place | non commencé |

### 7.2.1 Entraînement par population (PBT)

Le **Population Based Training** (PBT, Jaderberg et al., 2017) entraîne en parallèle une population de modèles. À intervalles réguliers, les membres les moins performants copient les poids et les hyperparamètres des meilleurs, puis perturbent légèrement ces hyperparamètres. La recherche d'hyperparamètres et l'entraînement se font ainsi dans un seul processus, et la population explore plusieurs réglages à la fois. Ici, chaque membre est un PPO (chapitre 3). Ce choix répond au conseil de l'intervenante, car PBT est une technique de type génétique placée au-dessus de l'apprentissage par renforcement profond. Il est retenu pour `driver4`, le pilote de Tiziano Denaro.

### 7.2.2 Ligue d'adversaires

Un champion qui ne rencontre qu'un seul type d'adversaire apprend à le battre sans devenir robuste. Une **ligue** est un ensemble d'adversaires variés, auquel le champion se mesure pendant l'entraînement. Plusieurs composantes sont prévues :

- un **pousseur latéral** (E-31). Les mesures de contact d'E-47 (`docs/exploits.md`) montrent qu'une poussée latérale à 6 m/s met la victime en abandon dans 7 cas sur 18, avec un coût médian de 5,4 m. Le champion doit donc apprendre à ne pas rester à côté d'une voiture rapide près d'un mur ;
- des **exploiteurs** (E-65), c'est-à-dire des adversaires construits pour trouver les faiblesses du champion courant ;
- un **classement Elo**, un système de notation issu des échecs qui attribue à chaque participant un score déduit de ses résultats face aux autres, utilisable pour suivre la progression de la ligue ;
- des métriques de ligue suivies **hors récompense** : abandons subis et causés par contact, contacts pour 100 m.

Le catalogue d'exploits fournit déjà des départs de contact (`rear_push`, `side_push`) rejouables avec un adversaire scripté, ainsi que des consignes d'usage : ne pas chercher à pousser par l'arrière, car celui qui pousse perd 3,4 m en médiane avec deux voitures, et ignorer la poussée à travers un mur (1 abandon sur 54).

### 7.2.3 Termes de récompense du champion

La récompense v1 (section 2.4) ne contient aucun terme de rang. Le rang reste hors de la récompense solo : il ne bouge pas en course seule, et un terme de rang se gagnerait et se perdrait à chaque échange de place. Les termes du champion sont prévus pour E-26 : un **dépassement confirmé** et une **perte durable de place**. L'adjectif « confirmé » vise à écarter les échanges de place éphémères, qui produiraient un signal bruité. Les coefficients de ces termes ne sont pas fixés. Leur choix suivra la méthode appliquée à la récompense solo : un protocole écrit avant les résultats et une mesure d'ordre de grandeur avant tout entraînement (section 2.4.3).

### 7.2.4 Confrontation interne

Avant le champion, les quatre pilotes doivent être confrontés entre eux. Le banc commun d'évaluation (chapitre 4) classe aujourd'hui les pilotes sur des courses où chaque voiture roule seule. Un tournoi interne à plusieurs voitures est prévu dès que `driver4` existe, et il entrera dans une version 2 du banc (`docs/bench.md`). La confrontation des pilotes solo avec des adversaires n'est donc pas mesurée à ce jour (section 9.1).

## 7.3 Ce qui est déjà en place

Plusieurs éléments construits pour les pilotes solo servent directement au champion.

**Observation des adversaires.** L'observation de 126 valeurs (tableau 2.1) réserve trois emplacements d'adversaires de 7 valeurs, soit 21 entrées : masque d'occupation, position relative, cap en sinus et cosinus, vitesse et écart de course. Seuls les adversaires en course sont lus, triés du plus proche au plus loin, afin que la politique n'apprenne pas un numéro de voiture. Ces entrées sont à zéro en course solo. Une politique solo se transfère donc au champion sans changer d'architecture (`docs/features.md`).

**Adversaires dans l'environnement.** `CrashLearnEnv` pilote une voiture apprenante et fait conduire les autres par une politique d'adversaire (`opponent_policy`). Le pilote scripté, qui ajoute les adversaires actifs à son balayage comme des obstacles de 0,35 m de rayon, peut tenir ce rôle (`docs/scripted_driver.md`).

**Poids adversaires mis à zéro pour les pilotes solo.** Les poids de première couche qui lisent les 21 entrées adversaires n'avaient jamais reçu de gradient : une entrée toujours nulle ne produit aucun gradient, et ces poids gardaient leur valeur d'initialisation aléatoire. En présence de voitures adverses, ils décalaient les actions jusqu'à 0,25. Une dérivation sans interaction supplémentaire les a mis à zéro dans `driver1` et `driver2` (memlog du 12/11/2026). Seuls en piste, 40 courses de `driver1` et 20 de `driver2` sont identiques avant et après, et les résultats publiés restent valables. Le même risque pèsera sur le champion s'il part d'un modèle solo. La note sur les features recommande de remettre ces colonnes à zéro au chargement du checkpoint (E-26).

**Contrôle en processus partagé.** `scripts/check_shared_process.py` charge les quatre pilotes dans un seul processus, comme le fera le tournoi, puis lance trois courses de 600 décisions à quatre voitures sur Austin (E-27). Il vérifie notamment qu'aucune mémoire n'est partagée entre voitures. Il teste le chargement et le partage du processus, mais pas la qualité de conduite avec adversaires (chapitre 8).

## 7.4 Calendrier

Le champion dépend de deux échéances (section 1.7). Les pilotes sont gelés le 17/01/2027, date à laquelle le test scellé s'ouvre une seule fois. Un point d'étape avec l'équipe pédagogique a lieu le 8 janvier 2027, et le rendu est fixé au 7 février 2027. Entre le 3 décembre et le gel, `driver4` doit donc être entraîné, confronté aux autres pilotes et exporté au format de livraison (chapitre 8). Le tournoi interne et ses résultats seront présentés dans une version ultérieure de ce dossier.

## 7.5 Synthèse

Le sujet demande un champion capable de dépasser et de composer avec des collisions, et l'équipe pédagogique a orienté le projet vers une technique multi-agents ou génétique. Le plan retient PBT pour `driver4`, une ligue d'adversaires comprenant un pousseur latéral et des exploiteurs, un classement Elo et des termes de récompense de rang propres au champion. L'observation des adversaires, l'environnement multi-voitures, la neutralisation des poids adversaires des pilotes solo et le contrôle en processus partagé sont déjà en place. L'entraînement du champion n'a pas commencé : il est prévu avant le gel du 17/01/2027, et ses résultats ne figurent pas dans cette version du dossier.

---

*Sources : `docs/features.md`, `docs/mdp.md` (section « Rang »), `docs/exploits.md` (section « Ligue (E-31) »), `docs/scripted_driver.md`, `docs/bench.md` (branche E-59), `submission/README.md`, `src/crashlearn/env.py`, memlog du 27/09 (consigne de la pédagogie), du 12/11 (poids adversaires à zéro, contrôle en processus partagé, pousseur latéral) et du 20/11/2026 (suivi, feuille de route E-59 à E-67). Référence : Jaderberg et al., 2017 (annexe C).*
