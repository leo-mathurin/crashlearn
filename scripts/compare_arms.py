"""Compare training arms run by run, with a bootstrap over training seeds (E-57).

Reads the `<arm>-seed<N>.json` files of a results folder (`results_artifact.py fetch`
first) and prints, for each `--pair FIRST SECOND`, FIRST minus SECOND: finish rate and lap
time on nominal races of never-trained circuits (validation and the E-60 bench), 95 %
bootstrap interval, verdict by the rule of E-18, and the next step by the abandonment rule
of E-59 (FIRST is the track, SECOND its reference). `--json` also writes the full numbers.

    uv run python scripts/compare_arms.py docs/results/e-57 \\
        --pair h4 h1 --pair h4-dropout h4 --json docs/results/e-57/bootstrap.json
"""

import argparse
import json
import sys
from pathlib import Path

from crashlearn.comparison import BOOTSTRAP_SAMPLES, arrivals, compare, load_arms


def interval(values: tuple | None, scale: float = 1.0, unit: str = "") -> str:
    if values is None:
        return "moins de 3 seeds"
    low, high = (v * scale for v in values)
    return f"{low:+.1f} à {high:+.1f}{unit}".replace(".", ",")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--pair", nargs=2, action="append", required=True, metavar=("A", "B"))
    parser.add_argument("--json", type=Path, help="also write every number to this file")
    args = parser.parse_args()

    arms = load_arms(args.results_dir)
    missing = {a for pair in args.pair for a in pair} - arms.keys()
    if missing:
        parser.error(f"no run files for {sorted(missing)} in {args.results_dir}")

    lines = ["| Bras | Arrivées | Taux d'arrivée |", "|---|---:|---:|"]
    totals = arrivals(arms)
    for arm, (done, races) in sorted(totals.items()):
        share = f"{100 * done / races:.1f}".replace(".", ",")
        lines.append(f"| `{arm}` | {done} / {races} | {share} % |")
    lines += [
        "",
        f"Bootstrap sur les graines d'entraînement appariées, {BOOTSTRAP_SAMPLES} tirages, "
        "graine de calcul 0. Écart de chrono positif : le premier bras est plus lent.",
        "",
        "| Comparaison | Seeds | Écart d'arrivée (IC à 95 %) "
        "| Écart de chrono (IC à 95 %) | Verdict | Suite (E-59) |",
        "|---|---:|---|---|---|---|",
    ]
    results = []
    for first, second in args.pair:
        r = compare(arms, first, second)
        results.append(r)
        lines.append(
            f"| `{first} − {second}` | {len(r['seeds'])} | "
            f"{interval(r['finish_rate']['interval'], 100, ' pts')} | "
            f"{interval(r['time_s']['interval'], unit=' s')} | {r['verdict']} | "
            f"{r['next_step']} |"
        )
    print("\n".join(lines))
    if args.json:
        summary = {"arrivals": totals, "comparisons": results}
        args.json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
