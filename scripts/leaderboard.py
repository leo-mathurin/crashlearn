"""Rank candidate drivers on the common bench, in one command (E-59, docs/bench.md).

Each result file is one candidate, raced on the whole bench by `evaluate_drivers.py
--variants`; its name is the file name. `--reference` is the scripted driver of the same
bench, needed for the times. Prints the ranking in Markdown; `--output` writes it to a file,
`--wandb` also logs it as a table to the shared W&B project.

    uv run python scripts/leaderboard.py --reference runs/bench/scripted.json runs/bench/*.json
"""

import argparse
import sys
from pathlib import Path

from crashlearn.leaderboard import BENCH_VERSION, COLUMNS, load, markdown, rank, summarize, table

PROJECT = "crashlearn/crashlearn"


def log_to_wandb(rows: list[list[str]]) -> None:
    import wandb

    entity, project = PROJECT.split("/")
    run = wandb.init(
        project=project, entity=entity, job_type="leaderboard", name=f"bench-v{BENCH_VERSION}"
    )
    columns: list[str | int] = [*COLUMNS]
    run.log({f"leaderboard/bench-v{BENCH_VERSION}": wandb.Table(columns=columns, data=rows)})
    run.finish()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", type=Path, nargs="+", help="one result file per candidate")
    parser.add_argument("--reference", type=Path, required=True, help="scripted driver results")
    parser.add_argument("--output", type=Path, help="also write the Markdown ranking here")
    parser.add_argument("--wandb", action="store_true", help="log the ranking to W&B")
    args = parser.parse_args()

    reference = load(args.reference)
    if {r.get("driver") for r in reference} != {"scripted"}:
        parser.error(f"{args.reference} is not a scripted driver result")
    paths = sorted(set(args.results))
    rows = [summarize(path.stem, load(path), reference) for path in paths]
    ranked = rank(rows)
    text = markdown(ranked)
    print(text)
    if args.output:
        args.output.write_text(text + "\n")
    if args.wandb:
        log_to_wandb(table(ranked))
    return 0


if __name__ == "__main__":
    sys.exit(main())
