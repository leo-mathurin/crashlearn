# 3. Algorithmes

Ce chapitre présente les algorithmes d'apprentissage par renforcement du projet : celui qui a produit les pilotes livrés (PPO), et ceux qui sont prévus pour les deux pilotes restants (SAC et PBT). Il explique le principe de chacun, les réglages réellement utilisés pour PPO et les raisons qui les justifient. Les résultats obtenus avec ces algorithmes sont dans les chapitres 5 et 6.

## 3.1 Pourquoi le RL profond, et quelle famille d'algorithmes

### 3.1.1 Le besoin d'un approximateur

Le chapitre 2 a fixé le problème : une observation de 126 valeurs réelles, une action de 2 valeurs réelles. Un tel espace d'états est trop vaste pour être énuméré. Les méthodes qui stockent une valeur par état, sous forme de tableau, ne s'appliquent donc pas. Il faut une fonction paramétrée qui généralise d'une situation à une situation voisine. Le choix usuel est un **réseau de neurones**, une fonction composée de couches de calculs simples dont les coefficients (les **poids**) sont ajustés par descente de gradient. L'apprentissage par renforcement qui s'appuie sur des réseaux de neurones est dit **profond** (*deep reinforcement learning*). Ce choix a une conséquence directe sur la livraison : le réseau entraîné s'exporte au format ONNX, seul format accepté par le sujet pour le pilote (chapitre 1.3).

### 3.1.2 Deux façons d'apprendre à décider

Deux grandes familles d'algorithmes se distinguent par l'objet que le réseau apprend.

- **Les méthodes fondées sur la valeur** apprennent une **fonction de valeur d'action**, notée *Q(s, a)*, qui estime le retour attendu si l'on prend l'action *a* dans l'état *s* puis que l'on suit la politique. La politique en découle : on choisit l'action dont la valeur est la plus haute. L'algorithme DQN (*Deep Q-Network*) en est l'exemple le plus connu. Il suppose de pouvoir comparer les valeurs de toutes les actions, donc un ensemble fini d'actions.
- **Les méthodes de gradient de politique** apprennent directement la **politique** π, c'est-à-dire la règle qui associe une action à une observation. Le réseau produit la commande, ou la distribution dont elle est tirée, et ses poids sont ajustés pour augmenter le retour espéré.

Les **méthodes acteur-critique** combinent les deux. Un réseau, l'**acteur**, représente la politique. Un second, le **critique**, estime la **fonction de valeur d'état** *V(s)* : le retour attendu à partir de l'état *s* en suivant la politique actuelle. Le critique ne choisit aucune action. Il sert à juger celles de l'acteur, comme on le verra en 3.2.

### 3.1.3 Une action continue écarte DQN

Notre action est un couple de deux réels continus (vitesse cible, braquage), comme l'établit la section 2.3. DQN ne s'y applique qu'après discrétisation de la commande, c'est-à-dire en la remplaçant par une grille de valeurs prédéfinies. Une grille fine multiplie le nombre d'actions à comparer, une grille grossière limite la précision du pilotage, et dans les deux cas le pilote perd la finesse de commande que le simulateur autorise. Les méthodes de gradient de politique et acteur-critique produisent directement des commandes continues. Elles sont retenues, et DQN est écarté.

### 3.1.4 La bibliothèque : Stable-Baselines3

Le 16/09/2026, l'équipe a retenu Stable-Baselines3 (SB3), une bibliothèque Python qui fournit des implémentations éprouvées de PPO et de SAC, au-dessus de PyTorch et de l'interface Gymnasium. Deux raisons figurent au memlog : la chaîne de livraison est imposée (ONNX et NumPy seulement dans `agent.py`), et SB3 couvre à la fois PPO, utilisé comme référence, et SAC, prévu en comparaison. Le chapitre 8 détaille la chaîne de mise en œuvre.

*Tableau 3.1 : algorithmes du projet et état au 03/12/2026.*

| Algorithme | Famille | Pilote concerné | État |
|---|---|---|---|
| PPO | acteur-critique, sur politique | driver1 (Léo), driver2 (Lucas) | utilisé, pilotes livrés |
| SAC | acteur-critique, avec rejeu d'expériences | driver3 (Thibaud, E-24) | prévu, pas encore entraîné |
| PBT | entraînement d'une population de PPO | driver4 / champion (Tiziano, E-52) | prévu, pas commencé |

## 3.2 PPO

**PPO** (*Proximal Policy Optimization*) est un algorithme acteur-critique de gradient de politique. Nous l'utilisons comme algorithme de référence, et il a produit tous les pilotes mesurés à ce jour.

### 3.2.1 Politique stochastique et fonction de valeur

La politique de PPO est **stochastique** : pour une observation *s*, l'acteur ne renvoie pas une action unique mais une distribution de probabilité sur les actions, dont l'action effective est tirée. Pour une action continue, c'est une loi normale (gaussienne) par composante : le réseau produit la **moyenne** de chacune des deux commandes, et un **écart-type** appris, indépendant de l'observation, fixe l'étendue du tirage. Cette stochasticité remplit deux rôles. Elle fait **explorer** l'agent, qui essaie des commandes proches de celles qu'il juge meilleures et découvre ainsi si une variante rapporte plus. Elle permet aussi de calculer la probabilité d'une action, dont l'algorithme a besoin (3.2.4).

À l'évaluation, nos pilotes agissent de façon déterministe : la commande est la moyenne de la distribution (`deterministic=True` dans `scripts/evaluate_drivers.py`), sans tirage.

Le critique est un second réseau, de même forme, qui estime *V(s)*. Dans la bibliothèque, l'acteur et le critique sont deux réseaux séparés qui lisent la même observation, chacun avec les couches décrites en 3.3.

### 3.2.2 L'avantage

Savoir qu'une action a été suivie d'un retour élevé ne dit pas qu'elle était bonne : l'état de départ était peut-être déjà favorable. Pour juger l'action elle-même, PPO calcule son **avantage**, noté *A<sub>t</sub>* : l'écart entre le retour effectivement obtenu après l'action *a<sub>t</sub>* et le retour que le critique prévoyait pour l'état *s<sub>t</sub>*. Un avantage positif signale une action meilleure que prévu, un avantage négatif une action décevante.

Une estimation simple de l'avantage consiste à utiliser le retour sur tout l'épisode, mais elle est très bruitée. Une autre consiste à ne regarder qu'un pas et à s'appuyer sur le critique, qui est alors un estimateur biaisé tant qu'il est mal entraîné. L'**estimation généralisée de l'avantage** (*generalized advantage estimation*, GAE) interpole entre les deux grâce à un paramètre λ compris entre 0 et 1 :

*δ<sub>t</sub> = r<sub>t</sub> + γ V(s<sub>t+1</sub>) - V(s<sub>t</sub>)*

*A<sub>t</sub> = δ<sub>t</sub> + (γλ) δ<sub>t+1</sub> + (γλ)² δ<sub>t+2</sub> + …*

où *δ<sub>t</sub>* est l'erreur de prévision du critique sur un pas et γ le facteur d'actualisation du chapitre 2. Un λ proche de 0 donne une estimation peu bruitée mais biaisée, un λ proche de 1 une estimation fidèle mais bruitée. Nous utilisons γ = 0,99 (section 2.5) et λ = 0,95.

### 3.2.3 Un cycle en deux temps : collecter, puis apprendre

PPO alterne deux phases (figure 3.1).

*Figure 3.1 : cycle d'entraînement de PPO.*

```mermaid
flowchart LR
    C["Collecte : la politique actuelle joue, n_steps pas par environnement"] --> A["Calcul des avantages (GAE)"]
    A --> M["Mises à jour : n_epochs passes, en lots de batch_size"]
    M --> C
```

1. **Collecte.** La politique actuelle joue dans plusieurs environnements en parallèle et enregistre ses trajectoires : observations, actions, récompenses, valeurs prédites par le critique. Chaque environnement fournit *n_steps* pas consécutifs.
2. **Mises à jour.** À partir de ces données, on calcule les avantages, puis on ajuste les poids de l'acteur et du critique par plusieurs passes (*epochs*) de descente de gradient, sur des sous-ensembles (*lots*, ou *minibatches*) de taille fixée.

Les données collectées avec une politique ne servent qu'à cette série de mises à jour, puis sont jetées : PPO est dit **sur politique** (*on-policy*). Une fois la politique modifiée, les trajectoires qu'elle n'aurait plus produites ne reflètent plus son comportement.

### 3.2.4 Le ratio de probabilité et le clipping

Réutiliser les mêmes données pour plusieurs passes de gradient est économique, mais comporte un risque : après quelques pas, la politique a changé, et une mise à jour trop grande peut la dégrader sans possibilité de retour, puisque les données suivantes seront alors collectées avec une politique défaillante. C'est le problème que PPO résout.

Pour mesurer l'écart entre la politique en cours d'ajustement π<sub>θ</sub> et celle qui a collecté les données π<sub>θ<sub>ancien</sub></sub>, on forme le **ratio de probabilité** :

*r<sub>t</sub>(θ) = π<sub>θ</sub>(a<sub>t</sub> | s<sub>t</sub>) / π<sub>θ<sub>ancien</sub></sub>(a<sub>t</sub> | s<sub>t</sub>)*

Il vaut 1 au début des mises à jour. Supérieur à 1, il indique que la nouvelle politique rend l'action *a<sub>t</sub>* plus probable qu'avant. L'objectif de PPO est :

*L<sup>CLIP</sup>(θ) = E<sub>t</sub> [ min( r<sub>t</sub>(θ) A<sub>t</sub> , clip(r<sub>t</sub>(θ), 1 - ε, 1 + ε) A<sub>t</sub> ) ]*

Terme à terme :
- *E<sub>t</sub>* est la moyenne sur les pas collectés ;
- *r<sub>t</sub>(θ) A<sub>t</sub>* est l'objectif de base du gradient de politique : augmenter la probabilité des actions à avantage positif, la diminuer pour celles à avantage négatif ;
- *clip(r, 1 - ε, 1 + ε)* ramène le ratio dans l'intervalle [1 - ε, 1 + ε] ; avec ε = 0,2, le ratio utile reste entre 0,8 et 1,2 ;
- *min(…)* retient la plus pessimiste des deux valeurs. Pour une action à avantage positif, le gain cesse de croître dès que le ratio dépasse 1 + ε : il n'y a plus d'intérêt à rendre l'action encore plus probable. Pour une action à avantage négatif, le gradient s'annule dès que le ratio tombe sous 1 - ε.

C'est ce que « **proximal** » désigne : la nouvelle politique reste proche de l'ancienne, car aucun gradient ne l'en éloigne au-delà de la zone d'écrêtage. Le critique est entraîné en parallèle à prédire les retours, par un terme d'erreur quadratique pondéré par un coefficient *vf_coef*. Un troisième terme optionnel, le **bonus d'entropie**, récompense une politique qui reste étalée et retarde sa convergence vers une action unique. Dans notre configuration, il est inactif : `PPO_CONFIG` ne fixe pas `ent_coef`, dont la valeur par défaut dans SB3 est 0, et `vf_coef` garde son défaut de 0,5. Le niveau d'exploration est réglé autrement, par l'écart-type initial (3.3).

## 3.3 Nos réglages de PPO

Les hyperparamètres sont regroupés dans `PPO_CONFIG` (`scripts/train_ppo.py`). Ils sont identiques pour tous les entraînements du projet : un écart de résultat entre deux runs est donc attribuable à la recette (environnement, mémoire, plafond de vitesse), l'algorithme restant constant.

*Tableau 3.2 : `PPO_CONFIG` et réglages d'entraînement.*

| Réglage | Valeur | Rôle |
|---|---|---|
| `gamma` | 0,99 | facteur d'actualisation (section 2.5) |
| `gae_lambda` | 0,95 | compromis biais-bruit de l'avantage |
| `clip_range` | 0,2 | ε de l'objectif clippé |
| `n_steps` | 2 048 | pas collectés par environnement avant une mise à jour |
| `batch_size` | 512 | taille d'un lot |
| `n_epochs` | 10 | passes de gradient par collecte |
| `learning_rate` | 3·10⁻⁴ | pas de la descente de gradient |
| `net_arch` | [256, 256] | deux couches cachées de 256 neurones |
| `log_std_init` | -1,0 | logarithme de l'écart-type initial de la politique |
| environnements parallèles | 15 (`--n-envs 15`) | un par circuit d'entraînement (`--fixed-map-workers`) |
| budget | 5 007 360 interactions | 5 000 000 demandées, arrondies par SB3 |

Les autres paramètres de PPO (`vf_coef`, `ent_coef`, `max_grad_norm`, normalisation de l'avantage) gardent les valeurs par défaut de SB3. Le réseau utilise lui aussi les défauts de SB3 : fonction d'activation tangente hyperbolique, initialisation orthogonale.

### 3.3.1 Ce que ces valeurs donnent concrètement

Avec 15 environnements et 2 048 pas chacun, une collecte rassemble 30 720 interactions, soit environ 25 minutes de conduite simulée cumulées (20 décisions par seconde) sur les 15 circuits. Un budget de 5 007 360 interactions correspond à exactement 163 collectes. Chaque collecte est suivie de 10 passes sur des lots de 512 : 60 lots par passe, 600 pas de gradient par collecte.

Le budget a été fixé avant le premier run, sur un banc de débit d'un million d'interactions (memlog du 09/11/2026) : 3 699 interactions par seconde sur processeur, 6 088 sur carte graphique (RTX 5070, retenue). Le banc sur carte graphique finissait déjà trois circuits (BrandsHatch, Budapest, IMS). Les 5 000 000 d'interactions demandées sont arrondies par SB3 au prochain rollout complet, d'où 5 007 360. Les bancs de débit sont exclus de toute comparaison. Un run de ce budget représente environ 14 minutes à 6 000 interactions par seconde ; une campagne de 15 runs, environ 3 h 30 (`docs/results/e-57/README.md`).

### 3.3.2 Un circuit par processus

Deux choix d'ingénierie ont réduit le coût de l'entraînement (memlog du 09/11/2026).

- **Cache de géométrie.** Chaque changement de circuit recharge la carte du simulateur, dont la construction des rayons du LiDAR : un reset sur Austin coûtait 0,341 s, presque entièrement dans ce chargement. Un cache de deux cartes par processus le ramène à environ 0,0003 s, avec des trajectoires identiques bit à bit et sans modifier `vendor/`.
- **Un circuit par worker.** Les 15 processus parallèles portent chacun un circuit d'entraînement fixe. Le cache est alors toujours utile, les interactions sont réparties uniformément entre les circuits, et un changement de circuit ne bloque plus l'ensemble des environnements, qui attendent le plus lent.

Les variantes de circuits utilisées à l'entraînement (section 4.4) ne profitent pas de ce cache (`docs/results/e-57/README.md`).

### 3.3.3 L'écart-type initial

L'écart-type de la politique détermine l'ampleur du bruit d'exploration. Le défaut de SB3 vaut 1 : sur des actions normalisées dans [-1, 1], il sature la commande en permanence, et l'on a observé que la récompense d'entraînement baissait sur les 200 000 premières interactions. Nous le fixons à exp(-1), soit environ 0,37, par `log_std_init = -1` (memlog du 30/10/2026). Le choix repose sur une seule seed, sans course finie : il s'agit d'un réglage de départ, qui n'a pas été optimisé.

### 3.3.4 Les options d'environnement des recettes

Au-delà de `PPO_CONFIG`, `scripts/train_ppo.py` expose des options qui modifient les épisodes d'entraînement. Elles servent aux recettes de fiabilité décrites au chapitre 5.

*Tableau 3.3 : options de `train_ppo.py` qui définissent une recette.*

| Option | Effet |
|---|---|
| `--history-depth 1` ou `4` | nombre d'observations empilées (3.6) |
| `--max-speed` | plafond de la commande de vitesse, en m/s |
| `--random-start` | départs solo aléatoires sur le circuit |
| `--weather` | adhérence et bruit du LiDAR qui changent en cours de course (`docs/weather.md`) |
| `--progress-blind` | entrées de progression et de tours mises à zéro, avec leurs poids |
| `--track-variants p` | part `p` des épisodes jouée sur une variante du circuit (section 4.4) |
| `--feature-dropout p` | mise à zéro aléatoire de chaque capteur de la voiture, à l'entraînement seulement |

## 3.4 SAC (prévu pour driver3, E-24)

**SAC** (*Soft Actor-Critic*) est un algorithme acteur-critique à actions continues, d'une autre philosophie que PPO. Il est prévu pour driver3, confié à Thibaud (ticket E-24). Il n'a pas encore été entraîné : cette section présente le principe et la raison du choix.

**Hors politique et rejeu d'expériences.** SAC est un algorithme **hors politique** (*off-policy*). Il range chaque transition (observation, action, récompense, observation suivante) dans une **mémoire de rejeu**, un grand tampon, puis apprend sur des lots tirés au hasard dans cette mémoire, y compris des transitions collectées par des versions anciennes de la politique. Là où PPO jette ses données après une série de mises à jour, SAC les réutilise de nombreuses fois.

**Maximisation de l'entropie.** SAC maximise le retour et, en même temps, l'**entropie** de la politique, mesure de son degré d'étalement. L'agent est donc incité à rester aussi aléatoire que possible tout en réussissant, ce qui entretient l'exploration et évite de se figer trop tôt sur une conduite unique. Le poids de ce terme peut être ajusté automatiquement pendant l'entraînement.

**Pourquoi l'envisager.** Le projet est limité par le coût des simulations (3.3.1), et l'efficacité en échantillons, c'est-à-dire le retour obtenu par interaction avec le simulateur, est son enjeu principal. En réutilisant ses données, SAC est en général plus économe en interactions que PPO, au prix d'un entraînement moins stable et d'une mémoire de rejeu à gérer. Le memlog du 16/09/2026 le place dès l'origine « en comparaison » de PPO. L'hypothèse est à vérifier : aucun résultat de SAC n'existe à ce jour, et la comparaison avec PPO se fera sur le banc commun (section 4.6).

Le driver3 est prévu avec un historique d'observations (3.6) : `docs/history.md` cite E-24 parmi les entraînements qui doivent empiler les observations.

## 3.5 PBT (prévu pour driver4, E-52)

**PBT** (*Population Based Training*) est une méthode d'optimisation des hyperparamètres qui s'applique par-dessus un algorithme d'apprentissage par renforcement, ici PPO. Il est prévu pour driver4, le champion confié à Tiziano (ticket E-52). Il n'est pas commencé.

**Origine du choix.** Lors du premier suivi avec l'équipe pédagogique, l'intervenante a conseillé d'ajouter une technique multi-agents ou génétique par-dessus le Deep RL, sur de gros GPU. Le memlog du 20/11/2026 retient PBT pour y répondre.

**Principe.** Au lieu d'entraîner un seul PPO avec des hyperparamètres choisis à la main, on entraîne en parallèle une **population** de PPO qui diffèrent par leurs hyperparamètres (taux d'apprentissage, ε, etc.). À intervalles réguliers, deux mécanismes s'appliquent :
- **exploitation** : un membre moins performant copie les poids et les hyperparamètres d'un membre mieux classé ;
- **exploration** : les hyperparamètres copiés sont perturbés (mutés) au hasard, pour essayer des variantes.

C'est une analogie avec la sélection génétique : les meilleurs se reproduisent, avec mutation. Contrairement à une recherche d'hyperparamètres classique, qui lance des entraînements indépendants et en retient un, PBT ajuste les hyperparamètres pendant l'entraînement, et la population peut donc suivre un calendrier de réglages qu'aucun réglage fixe ne reproduirait.

L'état de ce pilote, comme celui de driver3, sera présenté dans une version ultérieure du dossier. Le champion doit en outre courir face à des adversaires (dépassements, contacts), ce qui ajoute une difficulté propre.

## 3.6 Variante d'architecture : la mémoire temporelle

La mémoire est une variante de l'entrée du réseau, sans changement d'algorithme. Elle répond à la limite de l'hypothèse markovienne relevée en 2.1 : une observation isolée ne renseigne pas sur une glissade naissante.

Le module `HistoryWrapper` empile les **4 dernières observations** de la voiture. L'entrée du réseau passe de 126 valeurs (pilote réactif, notée `h1`) à 504 valeurs (pilote à mémoire, noté `h4`, soit 4 × 126). Au début d'un épisode, la première observation est recopiée quatre fois. Ce choix, noté au memlog du 23/10/2026, évite de remplir l'historique avec des zéros, que le réseau pourrait prendre pour une vraie observation. Pour la même raison, l'empilement ne passe pas par `VecFrameStack` de SB3, qui initialise avec des zéros alors que l'agent livré recopie la première observation (`docs/history.md`). L'historique est tenu par voiture, jamais par instance d'`Agent`, et remis à zéro dès que le compteur de pas n'est pas le suivant attendu.

Cette mémoire a été mesurée contre le pilote réactif, à algorithme et réglages identiques. Les résultats sont présentés au chapitre 5.

## 3.7 Synthèse

Le problème formalisé au chapitre 2 a des actions continues, ce qui écarte DQN et oriente vers les méthodes acteur-critique. L'équipe a choisi Stable-Baselines3, qui fournit PPO et SAC et s'intègre à la chaîne ONNX imposée. PPO a produit tous les pilotes à ce jour : il collecte des trajectoires, estime l'avantage de chaque action avec un critique, et ajuste la politique par des mises à jour que le clipping garde proches de la politique de collecte. Ses hyperparamètres sont fixes (γ = 0,99, λ = 0,95, ε = 0,2, 2 048 pas, lots de 512, 10 passes, réseau [256, 256]), identiques pour tous les runs, avec 15 processus parallèles et un budget de 5 007 360 interactions dont le coût a été réduit par un cache de géométrie. SAC (driver3) et PBT (driver4) restent à mettre en œuvre ; le premier vise l'économie d'interactions, le second répond à la suggestion de l'équipe pédagogique. La méthode qui permet de comparer ces algorithmes et recettes entre eux fait l'objet du chapitre 4.

---

*Sources : `scripts/train_ppo.py` (`PPO_CONFIG`, options), `src/crashlearn/history_env.py`, `docs/history.md`, `docs/results/e-57/README.md`, `docs/results/e-70/README.md`, code de Stable-Baselines3 (valeurs par défaut de `ent_coef`, `vf_coef`, activation), memlog du 16/09 (pile SB3), du 23/10 (mémoire temporelle), du 30/10 (`log_std_init`), du 09/11 (cache, un circuit par worker, budget) et du 20/11/2026 (conseil de la pédagogie, PBT).*
