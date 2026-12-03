# E-70 · driver2, le pilote rapide

## Protocole de la phase 1 (figé le 2026-12-03, avant le premier run)

**Rôle.** driver1 est le pilote fiable de l'équipe : 93,6 % d'arrivées sur les circuits modifiés, mais 18 à 28 % plus lent que le témoin scripté (E-60). driver2 devient le pilote rapide. Il garde la recette anti-par-cœur d'E-57 et cherche le chrono.

**Question.** Le plafond de vitesse coûte-t-il du temps sans acheter de fiabilité ? Ce plafond global a fiabilisé driver1 (5 m/s à l'entraînement, 4,75 m/s livré, memlog du 2026-11-10), à une époque où le pilote apprenait ses circuits par cœur. Il bride aussi les lignes droites. Le scripté règle sa vitesse sur la distance libre, jusqu'à 7 m/s, et finit 100 % du banc E-60. Hypothèse : avec la recette d'E-57, qui empêche le par-cœur, le pilote apprend à ralentir là où il le faut, et le plafond peut monter.

**Recette commune** : celle du bras `h1` d'E-57, plafond mis à part. Une observation (la mémoire n'apporte rien, E-57), départs aléatoires, météo changeante, sans progression, circuits modifiés à 30 %. Mêmes `PPO_CONFIG`, même budget de 5 007 360 interactions, 15 workers fixés sur les 15 circuits d'entraînement, seeds 0 à 4, modèle de fin de budget.

| Bras | Plafond | Runs | Pourquoi |
|---|---|---:|---|
| `h1` | 5 m/s | déjà faits (E-57) | La référence du rôle : même recette, même banc |
| `cap6` | 6 m/s | 5 | Un pas intermédiaire : si `cap7` perd trop d'arrivées, on sait où ça casse |
| `cap7` | 7 m/s | 5 | La vitesse de pointe du scripté, qui finit tout le banc |

On ne va pas au-delà de 7 m/s : rien ne montre qu'une voiture peut finir plus vite que le scripté, et chaque pas coûte cinq runs.

**Évaluation.** `evaluate_drivers.py --run-dir <run> --variants` : les 195 courses du banc v1, comme pour `h1`. Le modèle PyTorch porte son plafond dans son espace d'action ; la borne de pluie (`--friction-exponent 0.5`) ne s'ajoute qu'à l'export d'un livrable.

**Critère, fixé d'avance.** La règle d'abandon d'E-59, par `compare_arms.py --pair cap6 h1 --pair cap7 h1`, sur les seeds d'entraînement appariées :
- un bras est **poursuivi** s'il est plus fiable que `h1`, ou plus rapide sans être moins fiable (intervalle bootstrap à 95 %) ;
- sinon il est **arrêté** et noté dans le memlog.

Si les deux bras sont poursuivis, on garde le plus rapide des deux, par `--pair cap7 cap6` : `cap7` l'emporte s'il est plus rapide sans être moins fiable que `cap6`. Sa meilleure seed sur le [banc commun](../../bench.md) devient le candidat driver2, exporté avec `--friction-exponent 0.5` (plafond × μ^0,5 sous la pluie, comme driver1), puis classé contre driver1 et l'ancien driver2.

Si les deux bras perdent des arrivées sans gain concluant, l'hypothèse tombe : la vitesse ne vient pas en levant le plafond, et la phase 2 (ci-dessous) devient la piste principale.

**Où.** Sur la station de Léo : 10 runs de 5 M d'interactions, environ 2 h 30 au rythme d'E-57, puis 1 950 courses d'évaluation.

```bash
for seed in 0 1 2 3 4; do
  for cap in 6 7; do
    uv run python scripts/train_ppo.py --history-depth 1 --seed $seed \
      --timesteps 5007360 --n-envs 15 --fixed-map-workers --device cuda \
      --random-start --weather --progress-blind --max-speed $cap --track-variants 0.3 \
      --output-dir runs/e-70/cap$cap-seed$seed --wandb --wandb-group e-70
  done
done

for run in runs/e-70/*; do
  uv run python scripts/evaluate_drivers.py --run-dir $run --variants \
    --output docs/results/e-70/$(basename $run).json
done

uv run python scripts/results_artifact.py fetch docs/results/e-57
cp docs/results/e-57/h1-seed*.json docs/results/e-70/
uv run python scripts/compare_arms.py docs/results/e-70 \
    --pair cap6 h1 --pair cap7 h1 --pair cap7 cap6 --json docs/results/e-70/bootstrap.json
uv run python scripts/results_artifact.py publish docs/results/e-70
```

## Phase 2, prévue : imiter le scripté (E-67)

Si la phase 1 bute sur la fiabilité, ou pour aller plus loin : pré-entraîner l'acteur à copier le scripté (clonage de comportement), puis continuer en PPO avec le plafond retenu. Le pilote part alors d'un niveau qui finit tout le banc, et PPO n'a plus qu'à gagner du temps. Le code (enregistrement des démonstrations, pré-entraînement) reste à écrire, et le protocole sera figé à son tour avant ses runs.

## Résultats

À venir.
