# 1. Introduction

## 1.1 Contexte

Le projet Crash & Learn s'inscrit dans le module d'intelligence artificielle T-AIA-901 d'Epitech. L'école fournit un simulateur de course de voitures miniatures. Chaque groupe doit y entraîner des pilotes autonomes par **apprentissage par renforcement** (*reinforcement learning*, RL). Les pilotes de tous les groupes s'affrontent ensuite dans un tournoi national.

Notre groupe, E-Hamilton, réunit Léo Mathurin, Lucas Noirie, Thibaud Combaz-Deville et, depuis novembre 2026, Tiziano Denaro. Le rendu est fixé au 7 février 2027 et la soutenance au 9 février 2027.

## 1.2 Le simulateur

Le simulateur modélise des voitures à l'échelle 1:10 sur des tracés de circuits réels. Ils sont issus d'une base publiée par l'Université technique de Munich et réduits d'un facteur 11 à 15 selon le circuit. Le tableau 1.1 résume les caractéristiques qui déterminent la difficulté du problème.

*Tableau 1.1 : caractéristiques du simulateur (code de `vendor/simulation/env_simulation.py`).*

| Élément | Valeur |
|---|---|
| Circuits | 23 circuits réels, plus un circuit de démonstration (`example`) que le sujet compte parmi ses « 24 circuits » |
| Voitures | jusqu'à 4 par course |
| Course | 3 tours |
| Fréquence de décision | 20 décisions par seconde |
| Perception | LiDAR de 100 rayons sur 360°, distances de 0,1 à 15 m |
| Commande | vitesse cible de -2 à 10 m/s, braquage de ±0,4189 rad (environ ±24°) |
| Météo | adhérence de 1 (sec) à 0,7 (forte pluie), qui peut changer toutes les 20 s ; bruit de mesure du LiDAR de ±0,1 % (sec) à ±10 % (forte pluie) |
| Abandon (DNF) | sortie du couloir de piste, ou moins de 1 m de progression en 10 s |

Un **LiDAR** est un capteur qui émet des faisceaux et mesure la distance du premier obstacle rencontré dans chaque direction. C'est la seule perception de l'environnement dont dispose un pilote. Il n'a ni caméra, ni carte, ni position absolue.

Trois propriétés rendent le problème difficile. D'abord, **les conditions changent en cours de course** : une vitesse sûre au sec provoque une sortie de piste sous la pluie. Ensuite, **l'abandon est sévère** : une voiture bloquée contre un mur est éliminée au bout de 10 secondes. Enfin, **les conditions du tournoi sont inconnues** : ni les circuits, ni le nombre de voitures, ni le format des courses ne sont communiqués. Il est probable que le tournoi teste des circuits nouveaux ou modifiés. Un pilote doit donc **généraliser**, c'est-à-dire bien conduire sur des circuits qu'il n'a jamais rencontrés.

## 1.3 Le livrable et ses contraintes

Chaque pilote est livré sous la forme d'un dossier contenant :
- `model.onnx` : le réseau de neurones entraîné, au format standard ONNX (*Open Neural Network Exchange*), opset 17 au plus ;
- `agent.py` : une classe `Agent` dont la méthode `predict(obs, info)` reçoit l'observation brute du simulateur et renvoie le couple (vitesse cible, braquage).

À l'exécution, `agent.py` ne peut importer que NumPy, ONNX Runtime et `os`. L'entraînement peut utiliser n'importe quels outils, mais rien de ce qui en dépend n'est disponible au tournoi.

Le sujet demande **un pilote par membre** (`driver1` à `driver4`) et un **champion** entraîné à courir contre des adversaires. La pédagogie attend en outre une supervision des entraînements (courbes et métriques), une documentation d'installation reproductible, et le présent dossier.

## 1.4 Pourquoi l'apprentissage par renforcement

Une première approche consiste à programmer le pilote par des règles explicites : ralentir quand l'espace libre devant diminue, braquer vers la direction la plus dégagée. Nous avons construit un tel pilote, dit **pilote scripté**, pour servir de témoin (`docs/scripted_driver.md`). Il termine toutes les courses de nos campagnes d'évaluation et sert de référence de temps.

Ses limites justifient le recours à l'apprentissage. Chaque règle dépend de seuils réglés à la main, qui fixent un compromis unique entre prudence et vitesse. Le pilote ne s'adapte pas aux situations que son auteur n'a pas prévues, et il ne dépasse jamais la stratégie qu'on lui a écrite.

L'apprentissage **supervisé**, celui qui apprend à partir d'exemples annotés, ne convient pas non plus. Il suppose de connaître la bonne action à chaque instant. Or, en conduite, la qualité d'une décision ne se révèle que plus tard : un freinage se juge au virage suivant, une trajectoire à l'arrivée. L'apprentissage par renforcement traite précisément ce cas. L'agent apprend par interaction avec son environnement, à partir d'un signal de récompense qui peut être différé. Le chapitre 2 formalise ce cadre.

## 1.5 Objectifs

1. Livrer quatre pilotes solo qui terminent leurs courses de façon fiable, y compris sur des circuits inconnus et sous météo changeante.
2. Livrer un champion capable de courir face à des adversaires (dépassements, contacts).
3. Viser le podium du tournoi national.
4. Justifier chaque choix de modélisation et d'entraînement par une mesure, et documenter les alternatives écartées.

## 1.6 Principes méthodologiques

Trois décisions prises dès septembre 2026 encadrent l'ensemble du projet.

**Le simulateur n'est jamais modifié.** Il est conservé tel quel dans `vendor/simulation/`. Notre audit de la première version y a relevé six défauts, dont des murs traversables et une adhérence figée (`docs/audit_simulateur.md`). L'équipe pédagogique ayant précisé que **les défauts du simulateur peuvent être exploités**, nous avons renoncé à les corriger : nos pilotes doivent être entraînés sur le simulateur du tournoi. Tout comportement que le simulateur officiel permet est donc considéré comme légitime.

**Les circuits sont répartis une fois pour toutes** (tableau 1.2). Cette séparation permet de mesurer la généralisation sans biaiser nos choix : un pilote ou un réglage n'est jamais sélectionné sur les circuits qui servent à l'évaluer.

*Tableau 1.2 : partition des 23 circuits, figée le 23/09/2026 (`docs/tracks.md`).*

| Partition | Circuits | Usage |
|---|---:|---|
| Entraînement | 15 | apprentissage des pilotes |
| Validation | 4 | choix entre pilotes et réglages |
| Test | 4 | mesure finale, scellée jusqu'au gel du 17/01/2027 et ouverte une seule fois |

**Chaque décision est tracée.** Le journal des décisions (`docs/memlog.md`) consigne, pour chaque choix, son contexte, ses chiffres et sa justification. Le présent dossier en est tiré.

## 1.7 Organisation et calendrier

Le travail est suivi dans Linear (un ticket par tâche, préfixe `E-`) et versionné sur GitHub. Chaque modification passe par une *pull request* relue par un autre membre, sous intégration continue (analyse statique, tests, entraînement court et export ONNX). Les entraînements longs tournent sur une station équipée d'un GPU, et leurs métriques sont centralisées dans Weights & Biases (W&B). Le chapitre 8 détaille cette chaîne.

*Tableau 1.3 : jalons du projet.*

| Période | Jalon |
|---|---|
| Septembre 2026 | Cadrage, audit du simulateur, formalisation du problème |
| Octobre à novembre 2026 | Premiers pilotes, évaluation, robustesse à la météo |
| Décembre 2026 | Banc d'évaluation commun, nouveaux pilotes solo |
| 8 janvier 2027 | Point d'étape avec l'équipe pédagogique |
| 17 janvier 2027 | Gel des pilotes, ouverture du test |
| 7 février 2027 | Rendu |
| 9 février 2027 | Soutenance |

---

*Sources : `vendor/simulation/INSTRUCTIONS.md`, `vendor/simulation/env_simulation.py`, memlog du 14/09 au 27/09/2026, `docs/tracks.md`, `docs/scripted_driver.md`, `docs/audit_simulateur.md`.*
