# 9. Discussion et conclusion provisoire

Ce chapitre dresse le bilan de l'état du projet au 03/12/2026. Il recense les limites des résultats actuels, les pistes écartées ou en attente avec leur raison, et les enseignements méthodologiques. **La conclusion est provisoire** : elle sera complétée après le tournoi interne et l'ouverture du test scellé, qui suit le gel du 17/01/2027.

## 9.1 Limites

### 9.1.1 Des résultats obtenus sur des cartes de sélection

Les circuits de validation servent à choisir entre pilotes et entre réglages (tableau 1.2). Les taux d'arrivée mesurés sur eux décrivent donc des cartes qui ont orienté nos choix, non la généralisation. Le memlog du 19/11/2026 corrige l'entrée du 10/11 en ce sens : les quatre cartes de validation ont servi à choisir l'ablation de la progression et le plafond de 4,75 m/s, et les graines 200 à 299 ne changent que le bruit du moteur. Le 400/400 de `driver1` est donc optimiste. La mesure de généralisation passe par les circuits modifiés (E-60), qui n'ont jamais servi à l'entraînement, et par le test scellé, qui ne s'ouvrira qu'une fois. Au 25/11/2026, `driver1` finit 93,6 % des variantes et `driver2`, dans sa version livrée, 52,6 % : la généralisation reste en cours de mesure, et elle n'est pas acquise.

### 9.1.2 Une seule station de calcul opérationnelle

Les entraînements longs tournent sur la station de Léo (RTX 5070, 12 Go), qui fixe le budget d'une campagne : dix runs de 5 millions d'interactions occupent environ deux heures et demie. Le memlog du 20/11/2026 et le banc commun prévoient un second GPU, celui de Thibaud, qui n'est pas encore préparé. Le nombre de runs par bras (cinq graines) est ainsi borné par le temps de calcul, ce qui limite la puissance statistique des comparaisons (section 9.1.6). Une technique de population comme PBT (chapitre 7) demande bien plus de calcul que les campagnes actuelles, et la pédagogie a précisément évoqué de gros GPU.

### 9.1.3 Des plafonds réglés à la main

La fiabilité de `driver1` repose sur deux bornes choisies par l'équipe. Un plafond global de 4,75 m/s corrige les deux abandons de Montreal sans réglage par circuit. Une borne de vitesse 4,75 × μ^k, où μ est la friction courante, a été retenue avec k = 0,5 parmi 0,5, 0,75 et 1, le plus petit k qui finit les 280 cas de sélection (E-49). Le coût est mesuré : un temps médian de 236,17 à 247,57 s sur 118 courses communes pour le plafond, et +5,6 % sous météo pour la borne de friction. Ces bornes expliquent que `driver1` reste de 18 à 28 % plus lent que le pilote scripté sur le banc E-60. Elles ne sont pas apprises : elles ont été trouvées en observant des échecs, et rien ne garantit qu'elles conviennent à des circuits inconnus. La campagne E-70 (chapitre 5) teste précisément si une recette qui empêche l'apprentissage par cœur permet de les relever.

### 9.1.4 Une confrontation non mesurée

Tous les résultats du dossier proviennent de courses solo. Les pilotes ont été entraînés sans adversaire, les entrées adversaires y sont nulles, et leurs poids ont été mis à zéro pour que la conduite en peloton reproduise la conduite seul. Le comportement réel avec d'autres voitures n'est pas mesuré (memlog du 12/11/2026, `docs/results/e-49/README.md`). Le contrôle en processus partagé teste le chargement de quatre pilotes dans un même processus, non la qualité de leur conduite à plusieurs. Le champion n'est pas commencé (chapitre 7).

### 9.1.5 Des circuits et des règles du tournoi inconnus

Ni les circuits, ni le nombre de voitures, ni le format des courses finales ne sont communiqués. Notre hypothèse de travail, consignée le 20/11/2026, est que la pédagogie testera surtout la généralisation à des circuits nouveaux ou modifiés. Elle n'est pas confirmée. Notre banc de circuits modifiés ne couvre pas tous les circuits réels : Suzuka, absent des circuits de l'école, se croise lui-même et la progression du simulateur y saute de 41 % d'un tour, ce qui le rend inutilisable, et Norisring, un circuit réel de la base TUMFTM que l'école n'a pas repris, a été ajouté au banc. Le niveau de bruit du LiDAR n'est pas observable par le pilote. Enfin, le simulateur de l'école peut encore être corrigé avant le tournoi : la marge de sortie de piste, annoncée à 0,50 m et fixée à 1,00 m dans le code, en est l'exemple. Nous avons mesuré une condition à 0,50 m (`strict_margin`) pour cette raison.

### 9.1.6 Des écarts parfois non concluants

Plusieurs comparaisons se sont closes sans conclusion. L'apport de la mémoire de quatre observations est non concluant dans E-18 et dans E-57 (écart d'arrivée de −4,2 points, intervalle bootstrap à 95 % de −15,8 à +6,7). Pour le réentraînement de `driver1` sous météo changeante, la variante sans météo finit davantage de courses météo, brute, que la variante météo (74 contre 61 sur 108) : la part de la météo dans le gain n'est pas isolée (memlog du 12/11/2026). L'abandon systématique de Hockenheim par `driver1` (E-60) reste à examiner. Ces points sont consignés comme tels plutôt que tranchés.

## 9.2 Alternatives écartées ou en attente

Le tableau 9.1 rassemble les pistes étudiées, avec la raison de leur statut. Les tickets de la feuille de route d'exploration (E-59 à E-67) ne sont cités que par leur numéro lorsque aucune source du dépôt ne les détaille.

*Tableau 9.1 : alternatives écartées ou en attente (memlog, `docs/`).*

| Piste | Statut | Raison |
|---|---|---|
| Corriger le simulateur (E-12) | écartée, 27/09/2026 | la pédagogie autorise l'exploitation des défauts ; corriger le moteur éloignerait l'entraînement du simulateur du tournoi |
| Pénalités de contact dans la récompense | écartée, mesure E-47 (12/11/2026) | un contact coûte déjà par la physique, et une pénalité sanctionnerait aussi la voiture poussée ; les raccourcis rapportent rarement (90 % finissent en abandon) |
| DQN | non retenue | l'espace d'action est continu ; DQN choisit parmi des actions discrètes, ce qui impose de discrétiser la commande (chapitre 2) |
| Mémoire de quatre observations | écartée comme référence | apport non concluant dans E-18 et E-57 ; `h1` est gardé comme référence |
| Feature dropout à 10 % (E-57) | écartée, 26/11/2026 | `h4` avec dropout finit 56,4 % des courses contre 78,7 % sans, et le chrono augmente de 3,29 s (intervalle de 1,24 à 5,33 s) |
| `friction_current` en entrée du réseau (E-23) | écartée | la variante gagne 5 courses météo sur 108, sous le seuil de 10 fixé d'avance, et perd en nominal ; la friction sert à borner la vitesse de l'agent (E-49) |
| Pilote hybride généraliste et spécialiste (E-64) | en attente | listé dans la feuille de route du 20/11/2026 ; aucun protocole ni résultat dans le dépôt |
| RL résiduel (E-66) | écartée pour driver2 | un contrôleur suit une trajectoire calculée depuis la carte du circuit et le RL n'apprend que la correction ; la méthode ne vaut donc que pour les circuits connus, ou demande d'estimer la trajectoire à la volée depuis le LiDAR (ticket Linear E-66), alors que le tournoi testera sans doute des circuits inédits |
| Imitation du pilote scripté (E-67) | prévue en phase 2 de la campagne E-70 | pré-entraîner l'acteur à copier le scripté avant de continuer en PPO ; le code reste à écrire et le protocole sera figé avant ses runs |

Trois remarques complètent ce tableau. Les pénalités de contact n'étaient pas un choix a priori : la récompense v0 en comportait, elles ont été suspendues le 27/09 puis supprimées après la mesure de plus de 1 400 traversées de mur, ce qui illustre la démarche décrite en section 9.3. L'écart entre DQN et SAC est de principe : PPO est la référence, SAC est prévu pour `driver3` avec historique (chapitre 3), et DQN ne s'applique pas sans transformer le problème. Enfin, la mémoire n'est pas définitivement écartée : le résultat porte sur un budget et une recette donnés, et il reste testé avec SAC et un historique pour `driver3`, qui n'est pas commencé.

## 9.3 Enseignements méthodologiques

**Écrire le protocole avant la campagne.** Pour E-18, le critère de décision (un intervalle bootstrap à 95 % excluant 0) a été fixé avant les résultats, ainsi que le budget et les conditions d'évaluation. Il en va de même pour E-23, E-49, E-57, E-59 et E-70. L'effet est visible : le résultat « non concluant » d'E-18 a été publié sans glissement de critère, et le dropout d'E-57 a été abandonné par application d'une règle fixée d'avance.

**Mesurer avant de décider.** La récompense v1 repose sur une vérification d'ordre de grandeur sur les 15 circuits d'entraînement, qui a montré qu'aucune conduite dégénérée ne rapporte plus qu'une conduite correcte. Le raccourci de Sochi a été corrigé par une revue : le bilan de −74 ignorait l'actualisation, et la mesure à γ = 0,99 donne un écart de +13,5 contre +15,3, très faible. Le projet a aussi montré qu'une hypothèse raisonnable peut tomber : le plafond de vitesse globale, jugé nécessaire à la fiabilité, est remis en cause par E-70.

**Séparer ce qui sert à choisir de ce qui sert à juger.** Les partitions de circuits figées dès le 23/09, le test scellé, les circuits modifiés et le banc commun qui ne score que des courses inédites répondent à une seule exigence : ne pas régler un pilote sur ce qui le mesure. Elle ne s'applique pas parfaitement, comme le montre la correction du 19/11.

**Rester honnête sur les résultats.** Les corrections sont consignées dans le memlog sans réécriture : le 400/400 de `driver1` redevient une mesure sur des cartes de sélection, le tableau de chronos d'E-60 est corrigé avec mention de la correction, et les échecs (mémoire, dropout, apport de la météo non isolé) sont publiés. Les entrées du memlog s'ajoutent et ne sont jamais réécrites.

**Garder la traçabilité à un coût faible.** Les manifests de runs, les empreintes de résultats et le contrôle de provenance (chapitre 8) permettent de rejouer et de vérifier un résultat des semaines plus tard. Leur limite, un arbre de travail non vérifié (`dirty: null`), est elle aussi documentée.

## 9.4 Conclusion provisoire

Au 03/12/2026, le projet dispose d'une chaîne complète de l'entraînement à la remise (chapitre 8), d'une formalisation éprouvée du problème (chapitre 2), de deux pilotes solo livrés et d'un protocole d'évaluation qui sépare le choix de la mesure. `driver1` est un pilote fiable, qui finit 93,6 % des circuits modifiés mais reste nettement plus lent que le pilote scripté. `driver2`, dans sa version livrée, a appris ses circuits par cœur. La campagne E-70 vise à en faire le pilote rapide, `driver3` et `driver4` ne sont pas commencés, et le comportement avec adversaires n'est pas mesuré.

Le projet a surtout produit une méthode : protocoles figés avant les résultats, règle d'abandon des pistes qui ne battent pas leur référence, banc commun et honnêteté sur les écarts non concluants. Elle servira à juger les pilotes restants.

**Cette conclusion sera complétée après le tournoi interne et le test scellé.** Elle intégrera alors le classement des quatre pilotes sur le banc commun, la mesure de généralisation sur les circuits de test, la confrontation entre pilotes et le bilan du champion. Aucune de ces données n'existe encore.

---

*Sources : memlog du 16/09 (récompense v0, stack), du 27/09 (pédagogie, pénalités de collision), du 06/10 (marge de sortie de piste), du 10/11 (E-18, E-19, driver1), du 12/11 (E-23, E-47, E-49, poids adversaires, W&B), du 19/11 (correction du 400/400), du 20/11 (feuille de route E-59 à E-67), du 25/11 (E-60, E-57), du 26/11 et du 03/12/2026 (E-59, E-70) ; `docs/exploits.md`, `docs/results/e-57/README.md`, `docs/results/e-60/README.md`, `docs/results/e-70/README.md`, `docs/results/e-49/README.md`, `docs/bench.md`.*
