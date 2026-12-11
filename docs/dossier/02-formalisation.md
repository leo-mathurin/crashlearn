# 2. Formalisation du problème

Ce chapitre traduit la course en un problème d'apprentissage par renforcement. Il définit ce que le pilote observe, les actions dont il dispose, la récompense qu'il cherche à maximiser et les conditions de fin d'une course. Ces choix sont implémentés dans l'environnement `CrashLearnEnv` (`src/crashlearn/env.py`), une couche d'adaptation entre le simulateur officiel et la bibliothèque d'apprentissage.

## 2.1 Le cadre de l'apprentissage par renforcement

L'apprentissage par renforcement décrit un **agent** (ici, le pilote) qui interagit avec un **environnement** (le simulateur, le circuit, la météo). À chaque pas de temps *t* :
1. l'agent reçoit une **observation** *o<sub>t</sub>* de l'état de l'environnement ;
2. il choisit une **action** *a<sub>t</sub>* ;
3. l'environnement évolue et renvoie une **récompense** *r<sub>t</sub>*, un nombre réel qui évalue l'effet de l'action.

Une course complète, du départ à l'arrivée ou à l'abandon, constitue un **épisode**. La règle par laquelle l'agent choisit son action à partir de son observation est sa **politique**, notée π. Dans notre cas, c'est un réseau de neurones.

*Figure 2.1 : boucle d'interaction entre le pilote et le simulateur.*

```mermaid
flowchart LR
    A["Pilote (agent)"] -- "action : vitesse cible, braquage" --> E["Simulateur (environnement)"]
    E -- "observation : 126 valeurs" --> A
    E -- "récompense" --> A
```

L'objectif de l'agent n'est pas de maximiser la récompense immédiate, mais le **retour**, c'est-à-dire la somme des récompenses futures, pondérées par un facteur d'actualisation γ compris entre 0 et 1 :

*G<sub>t</sub> = r<sub>t</sub> + γ r<sub>t+1</sub> + γ² r<sub>t+2</sub> + …*

Formellement, ce cadre est un **processus de décision markovien** (*Markov decision process*, MDP). L'hypothèse markovienne suppose que l'état présent suffit à décider, sans mémoire du passé. Elle n'est qu'approximativement vérifiée ici : une observation isolée ne renseigne ni sur une glissade naissante, ni sur la vitesse relative d'un adversaire. L'ajout d'une mémoire des observations précédentes est étudié au chapitre 5.

La conception d'un MDP revient à fixer quatre éléments : l'observation, l'action, la récompense et les fins d'épisode. Le choix de la récompense est le plus délicat, car l'agent optimise exactement ce qui est récompensé, y compris les comportements non anticipés par le concepteur.

## 2.2 Observation

Le simulateur fournit des grandeurs physiques d'échelles très différentes : des distances jusqu'à 15 m, des angles de l'ordre de 0,4 rad, une position sur le tour entre 0 et 1. Un réseau de neurones apprend mal lorsque ses entrées ont des ordres de grandeur hétérogènes. Chaque grandeur est donc **normalisée** dans l'intervalle [-1, 1].

L'observation compte 126 valeurs (tableau 2.1). Les mêmes calculs sont exécutés à l'entraînement et dans l'`agent.py` livré, et un test vérifie qu'ils restent identiques.

*Tableau 2.1 : composition de l'observation (`docs/mdp.md`, `docs/features.md`).*

| Indices | Contenu | Normalisation |
|---|---|---|
| 0 à 99 | 100 distances du LiDAR | division par 15 m |
| 100 | vitesse signée | division par 10 m/s |
| 101 | angle de braquage | division par 0,4189 rad |
| 102 et 103 | sinus et cosinus de la position sur le tour | aucune |
| 104 | nombre de tours bouclés | division par 3 |
| 105 à 125 | 3 emplacements d'adversaires × 7 valeurs (position relative, cap, vitesse, progression, statut) | voir `docs/features.md` ; à zéro en course solo |

La position sur le tour est encodée par un sinus et un cosinus. Brute, elle passerait de 0,999 à 0 au franchissement de la ligne, une discontinuité que rien ne justifie physiquement. L'encodage circulaire rend ces deux instants voisins.

## 2.3 Action

L'action est un couple de deux réels dans [-1, 1], convertis de façon affine en une vitesse cible dans [-2, 10] m/s et un angle de braquage dans [-0,4189, 0,4189] rad. La marche arrière est conservée : elle permet à une voiture immobilisée contre un mur de se dégager plutôt que d'être éliminée.

L'espace d'action est **continu**. Ce point oriente le choix de l'algorithme : les méthodes qui choisissent parmi un ensemble fini d'actions, comme DQN (*Deep Q-Network*), ne s'appliquent pas sans discrétiser la commande (chapitre 3).

## 2.4 Récompense

La fonction de récompense a connu deux versions. Leur comparaison illustre les écueils de sa conception.

### 2.4.1 Version initiale (v0)

Proposée le 16/09/2026, la v0 combinait une prime de progression proportionnelle à la fraction de tour parcourue (1 000 points par tour), +100 par tour, +300 à l'arrivée, -100 à l'abandon, et des pénalités de contact de -5 (mur) et -10 (voiture). Elle a été abandonnée pour deux raisons.

**Les contacts peuvent être rentables.** L'audit du simulateur a montré qu'une voiture peut traverser certains murs fins et gagner du terrain : +78 m à Zandvoort, en restant en course. L'exploitation de ces défauts étant autorisée, pénaliser tout contact a priori aurait appris au pilote à éviter des comportements potentiellement avantageux. Les pénalités ont été suspendues, puis supprimées après mesure (ticket E-47, plus de 1 400 traversées de mur testées). Les raccourcis rapportent rarement : 90 % se terminent par un abandon. Un contact est déjà coûteux physiquement, puisque la voiture est freinée ou déviée. Et une pénalité sanctionnerait aussi la voiture poussée (`docs/exploits.md`).

**La progression n'avait pas la même valeur selon les circuits.** Exprimée en fraction de tour, elle valorisait davantage un mètre sur un circuit court. Les circuits d'entraînement mesurant de 293 m (Indianapolis) à 487 m (Sepang), un même mètre valait 1,7 fois plus sur le premier que sur le second.

### 2.4.2 Version actuelle (v1)

La v1, en vigueur depuis le 14/10/2026, est décrite dans le tableau 2.2 (`src/crashlearn/reward.py`).

*Tableau 2.2 : termes de la récompense v1.*

| Terme | Valeur | Déclenchement |
|---|---|---|
| Progression | +1 par mètre | progression signée le long de la ligne centrale |
| Tour | +20 | tour enregistré par le simulateur |
| Arrivée | +50 | trois tours bouclés |
| Abandon | -200 | DNF |
| Lenteur | -0,1 par pas | progression inférieure à 1 m/s |
| Marche arrière | -0,1 par pas | au-delà d'une seconde continue |
| Variation de commande | -0,02 × ‖Δa‖² | écart entre deux actions successives |
| Contacts mur et voiture | 0 | voir 2.4.1 |

Chaque terme répond à un risque identifié :
- la **progression signée** rend les allers-retours sans intérêt : reculer d'un mètre retire exactement ce qu'avancer de ce mètre a rapporté ;
- la **progression en mètres** donne la même valeur à une même manœuvre sur tous les circuits ;
- la récompense porte sur la **distance créditée**, et non sur la vitesse : une voiture qui tourne en rond ou roule en travers ne gagne rien ;
- **aucun terme n'est positif sans progression** : une voiture immobile est pénalisée à chaque pas, puis éliminée ;
- les **primes de tour et d'arrivée** restent faibles devant la progression d'un tour (293 à 487 points) : elles marquent l'événement sans le surpondérer ;
- la **pénalité d'abandon** a été doublée par rapport à la v0 pour qu'un raccourci suivi d'un abandon reste perdant (section 2.5).

### 2.4.3 Vérification des ordres de grandeur

Avant tout entraînement, nous avons fait parcourir les 15 circuits d'entraînement à des politiques de référence simples (`scripts/reward_scale.py`). Le tableau 2.3 en résume les résultats.

*Tableau 2.3 : retour moyen par épisode de politiques de référence (15 circuits d'entraînement, seed 0).*

| Politique | Issue | Retour moyen | Part de la progression |
|---|---|---:|---:|
| Suivi de la ligne centrale à 6 m/s | 15 arrivées | +1 327,6 | 92 % |
| Suivi de la ligne centrale à 3 m/s | 7 arrivées, 8 limites de temps | +1 218,4 | 94 % |
| Immobile | 15 abandons | -220,0 | 0 % |
| Marche arrière | 15 abandons | -254,7 | |
| Actions aléatoires | 15 abandons | -222,8 | |

L'écart entre une conduite correcte (environ +1 300) et toute conduite qui ne progresse pas (-220 à -255) est net. Aucune stratégie dégénérée ne rapporte plus que la conduite. Les termes de forme pèsent moins de 0,1 % du retour d'un pilote correct, et la récompense par pas reste de l'ordre de l'unité, une échelle adaptée aux algorithmes utilisés sans renormalisation.

## 2.5 Actualisation et incitation à la vitesse

La récompense ne contient aucun terme de vitesse. L'incitation à aller vite provient de l'**actualisation** : une récompense reçue *k* pas plus tard est pondérée par γ<sup>k</sup>. Avec γ = 0,99 et 20 décisions par seconde, une récompense obtenue 1 s plus tard conserve 82 % de sa valeur, 37 % à 5 s et 13 % à 10 s. Les mêmes mètres parcourus plus tôt rapportent donc davantage. L'horizon effectif de l'agent, de l'ordre de 1/(1-γ) = 100 pas, correspond à environ 5 secondes de course.

L'actualisation a une contrepartie : elle atténue aussi les pénalités lointaines. Le cas de Sochi l'illustre. Un raccourci à travers un mur y fait gagner 126 m, mais la voiture reste bloquée et l'abandon survient environ 200 pas plus tard. Sans actualisation, le bilan est de +126 - 200 = -74. Avec γ = 0,99, la pénalité de -200 n'en pèse plus qu'environ -27 au moment du raccourci. Le tableau 2.4 compare les retours actualisés mesurés depuis le même point du circuit.

*Tableau 2.4 : retour actualisé du raccourci de Sochi et d'une conduite propre (mesure de Thibaud Combaz-Deville, memlog du 01/11/2026).*

| γ | Raccourci | Conduite propre |
|---|---:|---:|
| 0,99 | +13,5 | +15,3 |
| 0,995 | +15,3 | +32,0 |
| 0,999 | -45,3 | +129,8 |

À γ = 0,99, la valeur retenue, le raccourci reste perdant, mais avec une faible marge. Toute modification de γ ou de la pénalité d'abandon impose de refaire cette vérification.

## 2.6 Fins d'épisode

Un épisode se termine de deux façons, que l'algorithme d'apprentissage traite différemment :
- **terminaison** : la voiture a bouclé ses trois tours, ou elle est déclarée en abandon par le simulateur, selon les règles du tournoi ;
- **troncature** : la limite de 8 000 décisions (400 s) est atteinte. Il s'agit d'une borne de l'entraînement, et non d'un échec du pilote.

Un contact avec un mur ou une voiture ne met jamais fin à l'épisode. Le simulateur ne le sanctionne pas, et y mettre fin apprendrait au pilote à éviter des contacts parfois avantageux.

## 2.7 Synthèse

Le problème est formalisé comme suit : un agent observe 126 valeurs normalisées, choisit deux commandes continues, et reçoit une récompense fondée sur la distance parcourue, avec une forte pénalité d'abandon. L'incitation à la vitesse provient de l'actualisation. Le chapitre 3 présente les algorithmes qui permettent d'apprendre une politique à partir de ce seul signal.

---

*Sources : `docs/mdp.md`, `docs/features.md`, `src/crashlearn/reward.py`, `scripts/reward_scale.py`, `docs/exploits.md`, memlog du 16/09 (récompense v0), du 27/09 (pénalités de collision, exploits), du 28/09 (fins d'épisode), du 14/10 (récompense v1) et du 01/11/2026 (raccourci de Sochi).*
