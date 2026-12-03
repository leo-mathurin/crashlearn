# 2. Apprendre par essais et erreurs : poser le problème

## Le chien et la friandise

On apprend un tour à un chien sans lui expliquer quoi que ce soit. Il essaie quelque chose ; si c'est ce qu'on voulait, il reçoit une friandise. À force de répétitions, il fait de plus en plus souvent ce qui rapporte.

L'apprentissage par renforcement fonctionne de la même façon, avec un vocabulaire un peu plus précis :
- l'**agent**, c'est celui qui apprend : notre pilote ;
- l'**environnement**, c'est le monde dans lequel il agit : le simulateur, le circuit, la météo ;
- à chaque pas de temps, l'agent reçoit une **observation** (ce qu'il perçoit), choisit une **action**, et l'environnement lui renvoie une **récompense** (*reward*), un nombre positif ou négatif qui dit si c'était bien ;
- un **épisode**, c'est une partie complète : ici, une course, du départ jusqu'à l'arrivée ou l'abandon.

```mermaid
flowchart LR
    A["Pilote (agent)"] -- "action : vitesse, braquage" --> E["Simulateur (environnement)"]
    E -- "observation : 100 rayons, vitesse, braquage…" --> A
    E -- "récompense : +1 par mètre, -200 si abandon…" --> A
```

Au début, le pilote ne sait rien : il donne des coups de volant au hasard et finit dans le mur. Mais certaines actions rapportent un peu plus que d'autres. L'algorithme d'apprentissage (le chapitre 3 dit lequel et comment) ajuste peu à peu le pilote pour qu'il choisisse plus souvent ce qui rapporte. Le comportement du pilote, la règle qui associe une action à chaque observation, s'appelle sa **politique**. Chez nous, c'est un réseau de neurones.

Ce cadre a un nom mathématique : un **processus de décision markovien**, ou **MDP**. « Markovien » veut dire que l'observation présente doit suffire à bien décider, sans avoir à se souvenir de tout le passé. Ce n'est jamais tout à fait vrai pour notre voiture, et on y reviendra.

Poser le problème, c'est donc répondre à quatre questions : que voit le pilote, que peut-il faire, qu'est-ce qu'on récompense, et quand une partie s'arrête-t-elle ? La quatrième est la plus délicate, parce qu'**un pilote apprend exactement ce qu'on récompense, pas ce qu'on voulait dire**.

## Ce que voit le pilote : 126 nombres

Le simulateur donne ses informations dans un format pratique pour un humain : des distances en mètres, une vitesse en m/s, un angle en radians, la position sur le tour en fraction. Un réseau de neurones apprend mal quand ses entrées ont des échelles très différentes. Une distance de 15 m et un angle de 0,4 radian côte à côte, c'est comme mélanger des kilomètres et des millimètres dans un même calcul. On ramène donc tout entre -1 et 1. C'est la **normalisation**.

L'observation de notre pilote compte 126 nombres (`docs/mdp.md`, `docs/features.md`) :

| Entrées | Ce que c'est |
|---|---|
| 100 | les rayons du LiDAR, divisés par 15 m |
| 1 | la vitesse, divisée par 10 m/s |
| 1 | l'angle des roues |
| 3 | où il en est du tour, et combien de tours il a faits |
| 21 | trois emplacements pour les adversaires (position, cap, vitesse…), vides en course solo |

Un détail montre comment on raisonne. La position sur le tour va de 0 à 1 : 0,999 juste avant la ligne, 0 juste après. Pour le réseau, c'est un saut énorme entre deux instants presque identiques. On la donne donc sous forme d'un sinus et d'un cosinus, comme les aiguilles d'une horloge : minuit et 23h59 sont tout proches.

Et c'est là que le « markovien » coince. Une seule photo des rayons ne dit pas si un adversaire se rapproche ou s'éloigne, ni si la voiture commence à glisser. Pour ça, il faut comparer avec l'instant d'avant. D'où l'idée, testée plus tard, de donner au pilote une **mémoire** de ses quatre dernières observations (chapitre 4).

## Ce qu'il peut faire : deux nombres continus

L'action, ce sont deux nombres entre -1 et 1 que l'on convertit en vitesse cible (de -2 à 10 m/s) et en braquage (environ ±24°). On a gardé la marche arrière, pour qu'une voiture plantée contre un mur puisse se dégager au lieu d'attendre l'abandon.

Ces actions sont **continues** : la voiture peut demander 6,37 m/s, pas seulement « lent » ou « rapide ». Ce détail compte pour la suite : certains algorithmes célèbres ne savent choisir que parmi une liste finie de boutons, et ne conviennent donc pas.

## Ce qu'on récompense : l'histoire de notre reward

La récompense est le seul moyen de dire au pilote ce qu'on attend de lui. Elle a eu deux versions, et le passage de l'une à l'autre résume bien notre démarche.

### La première version : de bonnes intentions

En septembre, on propose une première reward, la **v0** : des points pour la progression sur le tour, +100 par tour, +300 à l'arrivée, -100 à l'abandon, et des pénalités à chaque contact avec un mur (-5) ou une voiture (-10). Elle paraît raisonnable : avancer, finir, ne pas toucher.

Deux découvertes l'ont fait tomber.

**Les contacts peuvent rapporter.** Le simulateur a des failles. À Zandvoort, notre audit montre qu'une voiture peut traverser un mur fin et gagner 78 mètres d'un coup, en restant en course. Et l'école autorise à exploiter ces failles. Pénaliser tout contact par principe, ce serait apprendre au pilote à fuir ce qui paie peut-être. On a donc **mis les pénalités de contact à zéro**, en attendant de mesurer si un contact coûte vraiment plus qu'il ne rapporte. Cette mesure (le ticket E-47, plus de 1 400 traversées de mur essayées) a confirmé le choix. Les raccourcis rapportent rarement : 90 % finissent en abandon. Un contact coûte déjà par la physique, puisque la voiture est freinée ou déviée. Et une pénalité ferait aussi payer la voiture qui se fait pousser (`docs/exploits.md`).

**Le même mètre ne valait pas la même chose partout.** La v0 payait la progression en fraction de tour (1 000 points par tour). Or nos circuits d'entraînement vont de 293 m (Indianapolis) à 487 m (Sepang) : un mètre rapportait 1,7 fois plus sur le petit circuit que sur le grand. Le pilote aurait appris qu'une même manœuvre vaut plus ou moins selon le circuit, ce qui n'a aucun sens.

### La version actuelle : payer les mètres

La **v1**, en vigueur depuis le 14 octobre (`src/crashlearn/reward.py`) :

| Terme | Valeur | Rôle |
|---|---|---|
| Progression | +1 par mètre | le cœur : avancer le long de la piste |
| Tour bouclé | +20 | marquer l'événement |
| Arrivée (3 tours) | +50 | idem |
| Abandon | -200 | rendre l'échec très coûteux |
| Trop lent (moins de 1 m/s) | -0,1 par pas | ne pas rester planté |
| Marche arrière au-delà d'une seconde | -0,1 par pas | se dégager, pas rouler à l'envers |
| À-coups de commande | petite pénalité | conduire sans trembler |
| Contacts | 0 | voir plus haut |

Chaque ligne répond à un piège précis.

- **La progression est signée.** Reculer d'un mètre reprend exactement le point gagné en l'avançant. Faire des allers-retours ne rapporte rien.
- **On paie les mètres, pas la vitesse.** Une voiture qui tourne en rond très vite ne gagne rien, parce qu'elle n'avance pas le long de la piste.
- **Rien n'est gagné sans avancer.** Une voiture à l'arrêt perd un peu à chaque pas, puis prend le -200 au bout de dix secondes. Pas de prime à la survie.
- **Les primes restent petites.** Un tour rapporte déjà 293 à 487 points en progression : les +20 et +50 ne font que marquer le moment.

On a vérifié les ordres de grandeur avant tout entraînement, en faisant rouler des pilotes simples sur les 15 circuits (`scripts/reward_scale.py`). Un pilote propre qui suit la piste à 6 m/s gagne environ **+1 330 points par course**, dont 92 % en progression. Rester à l'arrêt, reculer ou conduire au hasard coûte entre **-220 et -255**. L'écart est net : il n'y a pas de façon de « tricher » qui rapporte plus que bien conduire.

## Pourquoi aller vite, si on ne paie pas la vitesse ?

C'est la question la plus intéressante, et la réponse tient dans un seul paramètre : **γ** (gamma), le facteur d'**actualisation**.

Un pilote ne cherche pas à maximiser la récompense du pas présent, mais la somme de toutes celles à venir, qu'on appelle le **retour**. Seulement, une récompense lointaine compte moins qu'une récompense proche : chaque pas plus tard, elle est multipliée par γ. Avec notre γ = 0,99 :
- une récompense dans 1 seconde (20 pas) compte pour 82 % de sa valeur ;
- dans 5 secondes (100 pas), pour 37 % ;
- dans 10 secondes (200 pas), pour 13 %.

Conséquence : les mêmes mètres, gagnés plus tôt, valent plus. Le pilote est poussé à aller vite **sans qu'on paie la vitesse**, et donc sans l'encourager à foncer n'importe où. γ fixe aussi son horizon : à 0,99, le pilote « voit » à environ 5 secondes devant lui.

### Le raccourci de Sochi

γ a un revers, et on l'a découvert sur un cas réel. À Sochi, une voiture peut couper à travers un mur et gagner **126 mètres** d'un coup. Mais elle se retrouve coincée, et l'abandon tombe environ 200 pas (10 secondes) plus tard.

Sans actualisation, le compte est simple : +126 - 200 = -74, le raccourci est perdant. Mais avec γ = 0,99, le -200 arrive dans 10 secondes et ne pèse plus que 13 % de sa valeur, soit environ -27. Le raccourci devient presque rentable.

Thibaud a rejoué la situation depuis le même point du circuit, en comparant le raccourci et une conduite propre :

| γ | Retour du raccourci | Retour de la conduite propre |
|---|---|---|
| 0,99 | +13,5 | +15,3 |
| 0,995 | +15,3 | +32,0 |
| 0,999 | -45,3 | +129,8 |

À γ = 0,99, la valeur qu'on utilise, le raccourci mortel reste perdant, mais de très peu. C'est noté dans le memlog : si on change γ ou la pénalité d'abandon, il faudra revérifier. C'est le genre de détail qu'un pilote finit toujours par trouver.

## Quand une course s'arrête

Dernière question : quand un épisode se termine-t-il ?
- **la voiture a fini** ses trois tours, ou **elle a abandonné** (sortie de piste, ou moins d'un mètre en dix secondes). C'est le simulateur qui en décide, comme au tournoi ;
- **le temps est écoulé** : 8 000 décisions, soit 400 secondes. Ce n'est pas un échec du pilote, juste une limite pour l'entraînement, et l'algorithme les distingue.

Un contact avec un mur ou une voiture **ne termine jamais** la course. Sinon, le pilote apprendrait à fuir des contacts que le simulateur ne sanctionne pas, et qui peuvent rapporter.

## Ce qu'il faut retenir

On a posé le problème : un pilote qui voit 126 nombres, répond par deux, et reçoit +1 par mètre parcouru, avec un abandon très coûteux. Rien ne lui dit comment conduire. Il ne sait que ce qui rapporte. Reste à savoir comment, à partir de ces seuls points, un réseau de neurones devient un pilote. C'est le rôle de l'algorithme, PPO, au chapitre 3.

---

*Sources : `docs/mdp.md`, `docs/features.md`, `src/crashlearn/reward.py`, memlog du 16/09 (reward v0), du 27/09 (pénalités de collision, exploits), du 28/09 (fins d'épisode), du 14/10 (reward v1) et du 01/11 (revue, raccourci de Sochi), `docs/exploits.md` (E-47).*
