# 6. Généralisation et robustesse

Ce chapitre suit un fil unique : nos premiers pilotes réussissaient les circuits sur lesquels ils s'étaient entraînés et échouaient ailleurs, et l'un d'eux était fragile dès que l'adhérence baissait. Les chapitres 3 et 4 décrivent les algorithmes et les protocoles d'évaluation ; le chapitre 5 présente chaque pilote. Ce chapitre rassemble ce qui concerne les deux faiblesses : le **par-cœur**, c'est-à-dire un pilote qui récite les circuits qu'il a vus au lieu de conduire d'après ce que son LiDAR perçoit, et la **fragilité sous la pluie**.

La **généralisation** est la capacité à bien conduire sur des circuits jamais rencontrés. La **robustesse** est la capacité à conserver ses performances quand les conditions changent (adhérence, bruit du capteur).

## 6.1 Le constat du par-cœur

### 6.1.1 Un écart entre entraînement et validation

La campagne E-18 compare, pour cinq seeds d'entraînement, un PPO réactif (`ppo-h1`) et un PPO à mémoire de quatre observations (`ppo-h4`). Le tableau 6.1 reprend ses taux d'arrivée en conditions nominales.

*Tableau 6.1 : taux d'arrivée d'E-18, nominal, moyenne sur 5 seeds (`docs/results/e-18/README.md`).*

| Pilote | Circuits d'entraînement (225 courses) | Circuits de validation (60 courses) | Écart |
|---|---:|---:|---:|
| `ppo-h1` | 76,9 % | 41,7 % | 35,2 points |
| `ppo-h4` | 93,8 % | 45,0 % | 48,8 points |
| Témoin scripté | 100 % | 100 % | 0 |

Le témoin scripté, qui n'apprend rien, finit toutes ses courses : les circuits de validation sont donc praticables. L'écart des pilotes appris est massif et il croît avec la capacité de mémoire. Le gain de la mémoire (+16,9 points) n'existe que sur les circuits d'entraînement ; sur la validation, il est de +3,3 points et son intervalle contient 0. Le pilote a donc surtout appris à réciter les circuits d'entraînement.

La campagne E-60 confirme ce diagnostic sur le driver2 livré. Il finit 100 % de ses circuits d'entraînement et 33,3 % de la validation, et ses abandons suivent le circuit d'origine, qu'il soit modifié ou non (section 6.3.4).

### 6.1.2 Pourquoi la progression permet de réciter

L'observation contient trois entrées de progression : le sinus et le cosinus de la position sur le tour, et le nombre de tours accomplis (entrées 102 à 104, chapitre 2). Le simulateur compte la progression à partir du départ de chaque voiture. Au départ officiel, ces entrées indiquent donc exactement où se trouve la voiture sur un circuit dont l'ordre des virages est fixe. Un pilote qui connaît sa position sur un circuit déjà vu peut associer à chaque position une action apprise, sans lire le LiDAR.

Cette explication est une hypothèse. Le README de driver1 la présente comme telle, et aucune mesure ne l'isole des autres changements. Les mesures de la section 6.2 s'y accordent : retirer la progression fait passer driver1 de 10 à 12 courses sur 12 en validation, sans interaction d'entraînement ajoutée.

## 6.2 Les réponses à l'entraînement

Quatre moyens ont été utilisés, seuls ou combinés.

### 6.2.1 Départs aléatoires

Au lieu de toujours partir de la ligne, la voiture démarre sur un point de départ tiré au hasard le long du circuit, avec un décalage latéral de ±0,2 m et un cap de ±0,1 rad (option `--random-start`). La progression ne donne plus alors la position sur la piste : le sinus et le cosinus changent d'un épisode à l'autre pour un même endroit. Cette mesure seule laisse driver1 à 10 courses sur 12 (tableau 5.1 du chapitre 5). Elle prépare le retrait de la progression, sans le remplacer.

### 6.2.2 Retrait de la progression par dérivation

Pour driver1, les poids de première couche qui relient les trois entrées de progression sont mis à zéro après l'entraînement, dans l'acteur et dans le critique (`scripts/ablate_progress.py`). Aucune interaction n'est ajoutée, et un contrôle sur 256 entrées compare le modèle dérivé au modèle source dont ces entrées seraient masquées. La mesure est nette : le pilote passe de 10 à 12 courses finies sur 12 en validation, puis finit 118 courses sur 120 (chapitre 5). Cette correction après coup a un inconvénient : elle laisse le modèle apprendre avec la progression, puis la lui retire.

### 6.2.3 Retrait de la progression dès l'entraînement

L'option `--progress-blind` (E-57, memlog du 25/11) met à zéro les trois entrées de progression de chaque observation empilée, et leurs poids de première couche dès la création du réseau. Le raisonnement tient au gradient. Le gradient d'un poids de première couche est le produit de l'entrée qu'il pondère par l'erreur propagée depuis la sortie. Avec une entrée nulle, ce produit est nul : le poids ne reçoit aucune mise à jour et reste à zéro pendant tout l'entraînement. Le modèle exporté ignore donc la vraie progression que `agent.py` reçoit au tournoi, sans que cette propriété repose sur une manipulation après coup. Le pilote ne peut plus réciter, car l'information qui l'aurait permis ne le traverse pas.

### 6.2.4 Feature dropout

Le **feature dropout** (`--feature-dropout p`) met à zéro chaque entrée de la voiture (rayons LiDAR, vitesse, braquage) avec la probabilité `p` à chaque décision, à l'entraînement seulement. L'idée est de forcer le pilote à ne pas dépendre d'une entrée précise. Il a été testé à `p = 0,1` sur le pilote à mémoire (E-57). Le coût apparaît : le taux d'arrivée sur circuits inédits tombe à 56,4 % contre 78,7 % pour le même pilote sans dropout, avec un écart d'arrivée dont l'intervalle de confiance contient 0 (−22,2 points, de −59,3 à +5,1) et un chrono plus lent de 3,29 s sur les courses finies par les deux (intervalle de +1,24 à +5,33 s). La règle fixée avant les runs a écarté le dropout à 10 %.

### 6.2.5 Circuits modifiés à l'entraînement

L'option `--track-variants p` fait rouler une part `p` des épisodes sur une variante du circuit d'entraînement tiré : sens inverse, miroir, couloir rétréci, virage ou tronçon modifié, à parts égales. Les circuits de validation ne sont jamais randomisés. À `p = 0`, valeur par défaut, l'environnement ne tire rien de plus et les anciennes seeds rejouent à l'identique. E-57 utilise `p = 0,3`. Ce taux est un taux de tirage : un tirage sans tracé praticable roule sur le circuit d'origine. IMS, un ovale sans virage serré, n'accepte pas la transformation de virage, et ne roule donc qu'au plus 24 % de variantes (30 % × 4/5).

Les circuits modifiés font partie de la recette complète d'E-57 (départs aléatoires, météo changeante, progression retirée, plafond de 5 m/s, variantes à 30 %). L'effet de chaque élément n'est pas isolé. Le bras `h1` de cette recette finit 82,9 % des courses nominales sur circuits inédits (373 sur 450), contre 33,3 % pour l'ancien driver2 sur la validation et 52,6 % sur les circuits modifiés. Ces chiffres viennent de mesures différentes (campagnes, modèles et seeds différents) ; ils situent l'ordre de grandeur sans prouver la part de chaque élément.

## 6.3 Mesurer sans ouvrir le test

### 6.3.1 Le problème

Les quatre circuits de test sont scellés jusqu'au gel du 17/01/2027 et ne s'ouvrent qu'une fois (chapitre 1). Or le tournoi testera sans doute des circuits nouveaux ou modifiés. Il faut donc un moyen de mesurer la généralisation d'ici là, et de faire varier les circuits à l'entraînement, sans consulter le test. Le module `crashlearn.variants` dérive des circuits modifiés à partir des cartes officielles, sans toucher à `vendor/` (E-60, memlog du 25/11).

### 6.3.2 Génération des circuits modifiés

Une variante se nomme `<Base>@<transformation>` et s'utilise comme un circuit officiel. Le tableau 6.2 décrit les transformations.

*Tableau 6.2 : transformations de circuit (`docs/tracks.md`, section « Circuits modifiés (E-60) », branche `feat/e-60-modified-tracks`).*

| Transformation | Ce qui change |
|---|---|
| `reverse` | le sens de parcours est inversé ; le départ reste sur le premier point |
| `mirror` | le circuit est retourné de gauche à droite : les virages à gauche deviennent des virages à droite |
| `narrow` | les deux demi-largeurs sont multipliées par 0,75 |
| `bend<graine>` | un virage tiré au sort est resserré (rayon multiplié par 0,55 à 0,85) ou élargi (par 1,3 à 2), avec des raccords progressifs |
| `section<graine>` | un tronçon de 6 à 16 m est poussé sur le côté de 0,6 à 1,8 m par une bosse douce, nulle à ses deux bouts |

Un circuit est constitué de trois fichiers cohérents : la ligne centrale (départ, progression, sortie de piste), l'image (LiDAR et contacts avec les murs) et le fichier de paramètres (résolution, origine). Chaque variante réécrit les trois. Les murs sont redessinés à partir de la seule ligne centrale et des largeurs. Sur les 19 circuits d'entraînement et de validation, les murs redessinés tombent à moins de 0,1 m des murs officiels pour 95 % des pixels (un pixel vaut 0,09 m), et à 0,18 m au pire.

Les transformations `bend` et `section` ne déplacent la ligne centrale que dans une fenêtre : la boucle reste fermée, les largeurs ne changent pas, et les 15 premiers et derniers mètres, où se trouvent le départ et la grille, ne bougent jamais. Un tirage n'est gardé que si le couloir reste praticable (`variants.check`) : rayon lissé sur 6 m d'au moins 1 m, bord intérieur qui ne se replie pas, piste dans l'image, et aucun tronçon rapproché d'un autre au point que leurs couloirs se touchent. Une graine donne toujours le même circuit, ce qui rend les variantes reproductibles.

**Garde-fou du témoin scripté.** Un circuit dérivé n'a de valeur que s'il est praticable. Le pilote scripté (chapitre 4) sert de contrôle de praticabilité : il finit les 197 variantes essayées, ainsi que Norisring.

**Règle de scellé.** Un circuit du test scellé ne sert jamais de base de variante : le code lève une erreur (`PermissionError`). Un Spa en miroir serait déjà un regard sur Spa.

**Norisring et Suzuka.** La base de circuits de l'Université technique de Munich compte deux circuits que l'école n'a pas repris, Norisring et Suzuka.
- Norisring a été construit comme les autres circuits de l'école (couloir de 2,229 m, la largeur médiane de nos cartes). À l'échelle médiane, ses deux lignes droites parallèles fusionnent en un seul couloir ; l'échelle a donc été portée à 0,128, la plus petite qui les sépare, soit 294 m au tour. Le pilote scripté le termine, ainsi que ses variantes. Il sert à mesurer la généralisation sur un vrai circuit inédit.
- Suzuka est inutilisable : son tracé se croise (un pont en vrai). Le simulateur projette la voiture sur le point de ligne centrale le plus proche sur tout le tour ; au croisement, la progression saute de 41 % d'un tour et la voiture est déclarée en abandon. L'équipe en déduit que ni Suzuka ni Norisring n'ont de bonnes chances d'être au tournoi.

**Le banc de test.** Il compte 26 circuits : Norisring, plus chacun des quatre circuits de validation et Norisring en `reverse`, `mirror`, `narrow`, `bend1` et `section1`. Aucun pilote ne s'entraîne dessus. Les circuits d'entraînement et ceux du test scellé n'y figurent pas.

### 6.3.3 Protocole de la mesure

Le protocole d'E-60 est figé avant les résultats. Trois pilotes sont mesurés tels qu'ils sont livrés (le témoin scripté, driver1 et driver2), sur 135 courses chacun : 45 sur les circuits d'entraînement, 12 sur la validation et 78 sur les circuits modifiés, seeds 0 à 2, conditions nominales. L'écart de généralisation d'un pilote est son taux d'arrivée en validation moins son taux sur les circuits modifiés. Une transformation qui fait perdre plus de 10 points par rapport à la validation est une faiblesse à corriger à l'entraînement. Avec 15 courses par transformation, un écart de une ou deux courses reste du bruit : on lit les tendances, pas les décimales.

### 6.3.4 Résultats par transformation

*Tableau 6.3 : taux d'arrivée par partition et par transformation, et chrono médian rapporté au témoin scripté entre parenthèses (`docs/results/e-60/README.md`).*

| Partition | Témoin scripté | driver1 | driver2 (ancien) |
|---|---|---|---|
| Entraînement (45) | 100 % | 93,3 % (×1,28) | 100 % (×0,72) |
| Validation (12) | 100 % | 100 % (×1,18) | 33,3 % (×0,72) |
| Circuits modifiés (78) | 100 % | 93,6 % (×1,25) | 52,6 % (×0,72) |
| `reverse` (15) | 100 % | 86,7 % | 60,0 % |
| `mirror` (15) | 100 % | 100 % | 60,0 % |
| `narrow` (15) | 100 % | 80,0 % | 46,7 % |
| `bend1` (15) | 100 % | 100 % | 46,7 % |
| `section1` (15) | 100 % | 100 % | 40,0 % |
| Norisring (3) | 100 % | 100 % | 100 % |

Le témoin finit les 135 courses, ce qui confirme que chaque variante du banc est praticable.

### 6.3.5 Lecture

**driver1 généralise bien, avec deux faiblesses.** Il finit tous les miroirs, virages et tronçons modifiés, ainsi que Norisring. Par la règle fixée d'avance, il perd plus de 10 points sur deux transformations. En `narrow`, ses trois abandons sont tous sur Montreal, le couloir le plus étroit du banc (1,08 m), vers 90 % du premier tour, après plus de 100 pas de contact avec les murs. En `reverse`, deux abandons sur trois se produisent sur YasMarina, au même endroit (73 % du premier tour). Il reste de 18 % à 28 % plus lent que le témoin selon la partition.

**driver2 ne perd rien sur les variantes parce qu'il échoue déjà sur les circuits de base.** Ses abandons suivent le circuit d'origine, pas la transformation (section 5.2.3). Quand il finit, il est 28 % plus rapide que le témoin.

**Une anomalie hors sujet.** driver1 abandonne Hockenheim, circuit d'entraînement, sur les trois seeds, au même endroit du troisième tour (progression 2,46, pas 3 866 à 3 871), dont une fois sans aucun contact avec un mur. L'équipe l'a isolée pour un examen à part (E-68).

**Suite.** Le protocole d'E-60 proposait, pour driver1, d'entraîner avec `--track-variants` puis de mesurer à nouveau `narrow` et `reverse` (pas encore fait), et pour driver2, d'appliquer les recettes de driver1 avec la randomisation des circuits (fait dans E-57, section 6.2.5). Le banc de 26 circuits est repris par le banc commun du chapitre 4 : la règle d'abandon d'E-59 juge aussi sur ce banc.

## 6.4 La robustesse à la météo

### 6.4.1 Les conditions du tournoi

Le sujet (version 1.3.0) fixe deux plages : une adhérence dans [0,7 ; 1,0], où 0,7 correspond à une forte pluie, et un bruit relatif du LiDAR dans [0,001 ; 0,1], tiré à chaque pas. Les deux changent pendant la course, ensemble ou séparément, à des moments et pour des durées inconnus. L'adhérence courante est fournie dans `info["friction_current"]` ; le niveau de bruit n'est pas observable. Le tournoi utilise sa propre copie du simulateur.

Notre copie officielle du 18/09 fige les deux valeurs : la mise à jour de l'adhérence construit les paramètres sans les appliquer, et le bruit reste à 0,001. Comme `vendor/` ne change pas, c'est notre environnement `CrashLearnEnv` qui applique la météo (`docs/weather.md`).

### 6.4.2 Un pilote fragile sous la pluie

Avant d'entraîner sous météo, E-18 mesure les pilotes à une adhérence constante de 0,5, plus basse que la borne de 0,7 du sujet actuel. Les taux d'arrivée s'effondrent : en validation, `ppo-h1` passe de 41,7 % à 8,3 % (adhérence de 0,5) et à 6,7 % (forte pluie, avec bruit de 0,1), et `ppo-h4` de 45,0 % à 11,7 % et 10,0 %. Le témoin scripté reste à 100 % dans toutes ces conditions. L'ancien driver1 finit 6 courses sur 12 à l'adhérence de 0,5 (campagne de 105 cas) et 9 sur 12 à 0,7, où Montreal échoue sur ses trois seeds.

### 6.4.3 Le calendrier météo à l'entraînement (E-23)

`crashlearn.weather.schedule` tire, une fois par épisode, une suite de segments constants :
- le premier segment commence au pas 0, avec une adhérence et un bruit uniformes dans les plages du tournoi ;
- la durée de chaque segment est uniforme entre 5 et 40 s de course ;
- à chaque changement, l'adhérence seule, le bruit seul ou les deux changent, un tiers des cas chacun.

À l'entraînement, le calendrier est tiré de la seed de l'épisode ; à l'évaluation, de la seed de course, dans un flux séparé, de sorte que les courses de météo changeante sont les mêmes pour tous les pilotes et jamais vues à l'entraînement. Rafales et pertes de rayons LiDAR ne font pas partie des conditions du tournoi et ne sont pas simulées. Les plages d'entraînement sont celles du tournoi ; rien n'indique qu'il faille les élargir.

*Tableau 6.4 : distribution mesurée sur 2 000 épisodes d'entraînement de 8 000 pas, avec 25 % d'épisodes nominaux (`docs/weather.md`).*

| Mesure | Valeur |
|---|---|
| Épisodes nominaux (adhérence 1,0, bruit 0,001) | 23,5 % |
| Segments par épisode non nominal | médiane 18 (13 à 25) |
| Changements d'adhérence seule, de bruit seul, des deux | 8 856, 8 823, 8 886 |
| Adhérence pondérée par le temps, 250 premières secondes (déciles 10, 50, 90) | 0,73 ; 0,85 ; 0,97 |
| Part du temps sous 0,8 d'adhérence | 34 % |
| Bruit pondéré par le temps (déciles 10, 50, 90) | 0,01 ; 0,05 ; 0,09 |

La campagne E-23 réentraîne driver1 avec ce calendrier (variante A, section 5.1.2) et le compare à l'ancien driver1 sur des courses neuves : 262 courses finies sur 280, contre 218. Le gain vient de Montreal. Les tableaux 5.2 et suivants du chapitre 5 donnent le détail. La limite est que la part de la météo dans ce gain n'est pas isolée.

### 6.4.4 La borne de vitesse selon l'adhérence (E-49)

Après E-23, 18 courses restent perdues à Montreal et à YasMarina sur 280. Le protocole d'E-49 teste une correction sans réentraînement : l'agent borne sa vitesse à 4,75 × μ^k m/s, avec μ l'adhérence courante.

La justification est physique. Une voiture qui prend un virage de rayon *R* à vitesse *v* a besoin d'une force centripète *m v² / R*, que la route ne fournit que jusqu'à *μ m g*. La vitesse maximale en virage est donc *v* = √(μ g R), proportionnelle à √μ. Réduire la vitesse comme μ^0,5 revient à conserver la même marge de sécurité dans les virages quand l'adhérence baisse. Cette justification est celle du memlog du 12/11 ; elle ne garantit pas que le simulateur suive ce modèle, et l'exposant a donc été retenu sur des mesures plutôt que déduit de la seule physique.

Le protocole retient le plus petit exposant parmi 0,5, 0,75 et 1 qui finit les 280 cas de sélection. Le tableau 5.3 du chapitre 5 donne les résultats : k = 0,5 finit 280 courses sur 280, contre 260 sans borne. La confirmation sur courses neuves donne 800 sur 800 en météo (contre 716 sur 800 sans la borne) et 400 sur 400 en nominal, identique à E-23. Le coût est de +5,6 % de temps médian sous météo.

### 6.4.5 Lecture et limites

La combinaison de l'entraînement sous météo et de la borne règle les échecs observés sur les quatre circuits de validation. Trois limites s'appliquent. Les circuits de validation ont servi à choisir l'exposant : la mesure est optimiste. La borne suppose que le tournoi fournit `friction_current`, comme le sujet l'annonce. Enfin, la mesure est faite seul en piste.

## 6.5 Les exploits du simulateur

La consigne autorise l'exploitation des défauts du simulateur (chapitre 1). La campagne E-47 mesure ce qui rapporte réellement, pour que la récompense ne pénalise pas ce qui est autorisé (`docs/exploits.md`). Elle éclaire la robustesse sur trois points.

- **Les raccourcis par un mur fin sont rarement rentables.** Sur 1 404 traversées de mur testées sur 8 circuits, 141 (10 %) sont créditées et finissent en course, 1 263 (90 %) finissent en abandon, presque tous par stagnation. Le meilleur raccourci rapporte +8 m face à une conduite propre à 6 m/s (Sochi), et aucun ne bat un pilote propre plus rapide que 6,4 m/s. Avec la récompense v1 à γ = 0,99, aucun ne vaut la conduite propre : le crédit arrive 5,5 à 8,9 s plus tard et l'actualisation l'écrase. Un pilote robuste n'a donc pas intérêt à chercher ces raccourcis, et la récompense ne les encourage pas.
- **Les contacts sont gratuits en soi.** Être poussé par l'arrière rapporte +4 à +8 m en 5 s. Pousser de côté à 6 m/s met la victime en abandon 7 fois sur 18, l'attaquant jamais. Cela justifie l'absence de pénalité de contact, mais expose un pilote à des adversaires qui exploiteraient ces mécanismes. E-47 recommande d'ajouter un pousseur latéral à la ligue d'entraînement du champion.
- **La précision exigée d'une traversée est étroite.** À 4 m/s commandés, un raccourci réussit au plus 8 % du temps (sauf Shanghai à marge de 0,50 m), et l'angle d'attaque doit être juste à quelques degrés près sur une carte précise.

Le catalogue couvre les 23 circuits, y compris les quatre circuits de test scellés, mais ne mesure que la géométrie et la physique : aucun pilote n'est entraîné, réglé ni choisi dessus, et aucun scénario n'est tiré d'un circuit de test.

## 6.6 Ce qui reste ouvert

- **Les adversaires.** Toutes les mesures de ce chapitre sont faites seul en piste. La confrontation avec des adversaires n'est pas mesurée pour les pilotes solo. Les contrôles de soumission lancent des courses à quatre voitures, mais testent le chargement et la mémoire, pas la conduite à plusieurs.
- **Les circuits du tournoi.** Ils sont inconnus. Le banc de circuits modifiés ne les remplace pas : il vérifie un ensemble de transformations plausibles, choisies par l'équipe.
- **Les circuits de test scellés.** Ils ne s'ouvrent qu'une fois, après le gel du 17/01/2027. Aucun résultat présenté ici ne les concerne.
- **Les faiblesses de driver1** sur `narrow` (Montreal) et `reverse` (YasMarina), et l'abandon de Hockenheim, restent à corriger.
- **Les pilotes à venir.** Le pilote rapide (E-70), driver3 et le champion seront évalués sur le banc commun. Leurs résultats seront présentés dans une version ultérieure.

## 6.7 Synthèse

Les premiers pilotes appris finissaient leurs circuits d'entraînement et échouaient sur la validation : à E-18, l'écart atteint 35 à 49 points, alors que le témoin scripté finit tout. La progression de la voiture sur le tour permet de réciter un circuit connu. Les réponses combinent des départs aléatoires, le retrait de la progression (par dérivation puis dès l'entraînement, où le gradient nul maintient les poids à zéro), des circuits modifiés à l'entraînement et, sans succès, un dropout des entrées. Un banc de 26 circuits dérivés, jamais utilisés à l'entraînement, mesure la généralisation sans ouvrir le test : driver1 y finit 93,6 % des courses, avec deux faiblesses localisées, tandis que l'ancien driver2 en finit 52,6 %. Sous la pluie, un entraînement sous météo changeante et une borne de vitesse en μ^0,5 amènent driver1 à finir toutes les courses de confirmation sur les circuits de validation. Les adversaires et les circuits du tournoi restent les inconnues.

---

*Sources : `docs/results/e-18/README.md`, `docs/results/driver1/README.md`, `docs/results/e-23/README.md`, `docs/results/e-49/README.md`, `docs/weather.md`, `docs/exploits.md`, `docs/tracks.md` section « Circuits modifiés (E-60) » et `docs/results/e-60/README.md` (branche `feat/e-60-modified-tracks`), `docs/results/e-57/README.md` (branche `feat/e-57-driver2-recipes`), `docs/results/e-70/README.md` (branche `feature/e-70-rendre-driver2-rapide-lever-le-plafond-de`), memlog du 10/11 (adaptation et ablation de la progression), du 12/11 (E-23, E-49, exploits E-47), du 19/11 (correction du 400/400), du 25/11 (E-60, E-57), du 26/11 (bilan E-57) et du 03/12/2026 (E-59, E-70).*
