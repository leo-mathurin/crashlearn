# Dossier final Crash & Learn (E-42)

Rapport du projet T-AIA-901, rédigé au fil de l'eau à partir du memlog (`docs/memlog.md`). Il retrace la démarche, les choix, les alternatives écartées et les résultats. Il est rédigé pour être lisible sans connaissance préalable de l'apprentissage par renforcement : chaque notion est définie à sa première apparition. Aucun résultat n'y figure sans sa mesure, et chaque chapitre cite ses sources.

| Chapitre | Contenu | État |
|---|---|---|
| [1. Introduction](01-introduction.md) | Contexte, sujet, contraintes, objectifs, organisation | premier jet |
| [2. Formalisation du problème](02-formalisation.md) | Le MDP : observations, actions, récompense, fins d'épisode | premier jet |
| [3. Algorithmes](03-algorithmes.md) | PPO, SAC, PBT : principe, choix, réglages | premier jet ; SAC et PBT sans résultats |
| [4. Méthodologie expérimentale](04-methodologie.md) | Partitions de circuits, témoin scripté, banc commun, comparaisons statistiques, règle d'abandon | premier jet |
| [5. Pilotes solo](05-pilotes-solo.md) | driver1 (fiabilité), driver2 (vitesse), driver3 (SAC) : démarches et résultats | premier jet ; E-70 et driver3 à venir |
| [6. Généralisation et robustesse](06-generalisation-robustesse.md) | Apprentissage par cœur, circuits modifiés, météo | premier jet |
| [7. Champion et adversité](07-champion.md) | driver4, ligue, exploiteurs, classement Elo | plan seulement, résultats en janvier |
| [8. Ingénierie et reproductibilité](08-ingenierie.md) | Architecture du dépôt, CI, supervision W&B, export ONNX, dashboard | premier jet |
| [9. Discussion et conclusion](09-discussion.md) | Limites, échecs, alternatives écartées, apprentissages | provisoire, à compléter après le test scellé |
| [Annexes](annexes.md) | Glossaire, chronologie des décisions, références | premier jet |
