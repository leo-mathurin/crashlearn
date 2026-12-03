# 1. Le défi : apprendre à conduire à une voiture presque aveugle

## Une voiture, cent rayons

Imagine une voiture de course miniature, à l'échelle 1:10, posée sur un circuit qu'elle ne connaît pas. Elle n'a pas de caméra et pas de carte. Elle ne sait pas où elle se trouve. Pour percevoir le monde, elle n'a qu'un **LiDAR**, un capteur qui envoie des rayons laser tout autour d'elle et mesure la distance du premier obstacle rencontré. Le nôtre envoie **100 rayons**, répartis sur 360 degrés. Chacun renvoie une distance entre 10 cm et 15 m.

Ce que la voiture « voit » à chaque instant, c'est donc une liste de cent nombres. Par exemple : 3,2 m droit devant, 0,9 m à gauche, 1,1 m à droite, 15 m (le maximum, rien en vue) derrière. À cela s'ajoutent sa propre vitesse et l'angle de ses roues. Avec ça, et rien d'autre, elle doit boucler trois tours le plus vite possible, sans sortir de la piste.

Vingt fois par seconde, la voiture répond par deux nombres :
- une **vitesse cible**, entre -2 m/s (marche arrière) et 10 m/s ;
- un **angle de braquage**, environ 24 degrés au plus, à gauche ou à droite.

C'est tout. Notre travail consiste à écrire ce qui transforme ces cent rayons en ces deux nombres. On l'appelle le **pilote**.

## Le Crash & Learn Grand Prix

Le projet vient de notre module d'intelligence artificielle à Epitech (T-AIA-901). L'école fournit un simulateur de course, et chaque groupe doit entraîner les meilleurs pilotes possibles. À la fin, ils s'affrontent dans un tournoi national entre groupes.

Le simulateur fait rouler jusqu'à **4 voitures** à la fois sur **23 circuits**. Ce sont des tracés réels (Monza, Spa, Silverstone, Montréal…), tirés d'une base de circuits publiée par l'Université technique de Munich et réduits de 11 à 15 fois pour coller à l'échelle des voitures. Le sujet annonce « 24 circuits » : le 24e, `example`, n'est qu'un circuit de démonstration.

Trois choses rendent la course difficile.

**La météo change pendant la course.** Toutes les 20 secondes, l'adhérence de la piste peut changer, de 1 (plein soleil) à 0,7 (forte pluie). Sous la pluie, une voiture qui prend un virage à la même vitesse qu'au sec glisse et sort. La pluie brouille aussi le LiDAR : chaque distance mesurée peut être fausse de ±0,1 % au sec, et jusqu'à ±10 % sous forte pluie.

**L'abandon est vite arrivé.** Une voiture est éliminée (on dit **DNF**, *did not finish*) si elle sort du couloir de la piste, ou si elle avance de moins d'un mètre en dix secondes. Un pilote qui se coince contre un mur et n'arrive pas à se dégager est donc éliminé.

**Le tournoi est secret.** On ne connaît ni les circuits, ni le nombre de voitures, ni le nombre de courses. On sait seulement qu'il y aura de la pluie, et sans doute des circuits que nos pilotes n'auront jamais vus. Un pilote qui ne brille que sur les circuits de son entraînement ne vaudra rien.

## Ce qu'on livre

À la fin, chaque pilote est un dossier qui contient deux fichiers :
- `model.onnx` : le « cerveau » du pilote, un réseau de neurones enregistré dans un format standard, ONNX, que n'importe quel programme sait relire ;
- `agent.py` : un petit programme qui reçoit les rayons, les met en forme, interroge le réseau et renvoie la vitesse et le braquage.

Le sujet impose une contrainte forte : au tournoi, `agent.py` n'a droit qu'à trois bibliothèques, NumPy (le calcul sur des tableaux de nombres), ONNX Runtime (qui exécute le réseau) et `os`. Tout ce qui sert à entraîner le pilote reste chez nous.

On livre **un pilote par membre de l'équipe**, plus un **champion** entraîné à affronter des adversaires. Nous sommes quatre : Léo Mathurin, Lucas Noirie, Thibaud Combaz-Deville, et Tiziano Denaro, arrivé en novembre. Le rendu est fixé au 7 février 2027 à 23h42, et la soutenance au 9 février.

## Pourquoi on ne peut pas simplement programmer le pilote

La première idée qui vient, c'est d'écrire des règles : « si le mur de gauche est trop près, tourne à droite », « si la route est dégagée devant, accélère ». On l'a fait. Ce pilote écrit à la main, on l'appelle **le pilote scripté**, et il est devenu notre témoin : il finit toutes les courses de nos tests, et il sert de référence de temps.

Mais il a ses limites. Chaque règle a des réglages (à quelle distance freiner, de combien ralentir en virage), et ces réglages sont un compromis : trop prudent, il perd du temps partout ; trop audacieux, il sort sous la pluie. Il ne s'adapte pas, il ne découvre rien, et il ne fait pas mieux que ce que son auteur a pensé.

L'autre voie, celle du sujet, c'est de laisser la voiture **apprendre elle-même**, en conduisant des milliers de fois et en tirant les leçons de ses réussites et de ses échecs. C'est l'**apprentissage par renforcement** (*reinforcement learning*, ou RL).

Pourquoi le renforcement plutôt que l'apprentissage « classique », celui qui reconnaît des chats sur des photos ? Parce que celui-là a besoin d'exemples corrigés : des milliers de photos, chacune avec la bonne réponse. Pour conduire, il n'y a pas de bonne réponse unique à chaque instant. Freiner maintenant est-il une bonne idée ? On ne le sait que plus tard, au virage suivant, ou à l'arrivée. L'apprentissage par renforcement est fait pour ça : il apprend à **agir dans la durée**, à partir de conséquences qui arrivent parfois longtemps après la décision.

Comment une voiture apprend-elle seule à conduire, et comment lui dire ce qu'on attend d'elle ? C'est l'objet du chapitre suivant.

## Les règles du jeu qu'on s'est données

Dès septembre, quelques décisions ont fixé le cadre de tout le reste.

**On ne touche jamais au simulateur.** Il est copié tel quel dans `vendor/simulation/`. Notre audit de la première version y a trouvé des défauts : adhérence figée, murs traversables, un circuit impossible à charger. On a d'abord voulu les corriger. Puis l'équipe pédagogique a précisé que **les bugs du simulateur peuvent être exploités**. Corriger le moteur nous aurait entraînés sur un simulateur différent de celui du tournoi. La règle est donc devenue : tout ce que le simulateur officiel permet est légitime.

**On garde des circuits que personne ne regarde.** Les 23 circuits sont répartis une fois pour toutes : 15 pour l'entraînement, 4 pour la validation (choisir entre deux pilotes) et 4 pour le test, scellés jusqu'au gel du 17 janvier. Le test ne s'ouvrira qu'une fois, pour mesurer honnêtement ce que nos pilotes valent sur des circuits jamais vus.

**On écrit pourquoi on décide.** Chaque décision, son contexte et ses chiffres vont dans un journal, le *memlog* (`docs/memlog.md`). Ce dossier en est tiré.

---

*Sources : `vendor/simulation/INSTRUCTIONS.md` et `env_simulation.py` (constantes du simulateur), memlog du 14/09 au 27/09/2026, `docs/tracks.md` (partitions), `docs/scripted_driver.md` (pilote scripté).*
