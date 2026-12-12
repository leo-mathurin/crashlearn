"""Paired comparison of two training arms, with a bootstrap over training seeds (E-18, E-57).

An arm is a set of runs that differ only by their training seed: `h1-seed0.json` to
`h1-seed4.json` form the arm `h1`. The arm comes from the file name, never from the
`driver` field of the records (`h4` and `h4-dropout` both say `ppo-h4`), and every run of an
arm must carry the same training config, seed apart.
"""

import json
import re
from pathlib import Path

import numpy as np

BOOTSTRAP_SAMPLES = 10_000
MIN_SEEDS = 3
# circuits never trained on, in nominal conditions: the generalization criterion of E-57
UNSEEN_SPLITS = ("validation", "variant")
SEED_SUFFIX = re.compile(r"-seed(\d+)$")


def arm_of(path: Path) -> tuple[str, int]:
    match = SEED_SUFFIX.search(path.stem)
    if match is None:
        raise ValueError(f"{path.name}: expected <arm>-seed<N>.json")
    return path.stem[: match.start()], int(match[1])


def _config(records: list[dict]) -> str:
    """What makes an arm: the training config and the memory depth (the seed is apart)."""
    configs = {
        json.dumps([r.get("training_config"), r.get("history_depth")], sort_keys=True)
        for r in records
    }
    if len(configs) != 1:
        raise ValueError("one run file mixes several training configs")
    return configs.pop()


def load_arms(results_dir: Path) -> dict[str, dict[int, list[dict]]]:
    """{arm: {train_seed: records}}, checking that the runs of an arm share their config."""
    arms: dict[str, dict[int, list[dict]]] = {}
    configs: dict[str, str] = {}
    for path in sorted(results_dir.glob("*-seed*.json")):
        arm, seed = arm_of(path)
        records = json.loads(path.read_text())
        config = _config(records)
        if configs.setdefault(arm, config) != config:
            raise ValueError(f"{path.name}: training config differs from the rest of arm {arm}")
        arms.setdefault(arm, {})[seed] = records
    return arms


def _race_key(r: dict) -> tuple:
    return r["split"], r["map"], r["condition"], r["seed"]


def paired_differences(
    first: dict[int, list[dict]], second: dict[int, list[dict]], splits=UNSEEN_SPLITS
) -> dict[str, dict[int, float]]:
    """`first` minus `second`, per training seed, on nominal races of `splits` both ran.

    Finish: difference of finish rates. Time: mean of `first - second` total times on the
    races both finished, so a positive value means `first` is slower. Comparing every finish
    would reward a driver for failing on the hard tracks.
    """
    finish, time = {}, {}
    for seed in sorted(first.keys() & second.keys()):
        a = {_race_key(r): r for r in first[seed] if _keep(r, splits)}
        b = {_race_key(r): r for r in second[seed] if _keep(r, splits)}
        pairs = [(a[k], b[k]) for k in sorted(a.keys() & b.keys())]
        if not pairs:
            continue
        finish[seed] = float(np.mean([_done(x) - _done(y) for x, y in pairs]))
        both = [x["total_time_s"] - y["total_time_s"] for x, y in pairs if _done(x) and _done(y)]
        if both:
            time[seed] = float(np.mean(both))
    return {"finish_rate": finish, "time_s": time}


def _keep(r: dict, splits) -> bool:
    return r["split"] in splits and r["condition"] == "nominal"


def _done(r: dict) -> bool:
    return r["status"] == "FINISHED"


def bootstrap_interval(values: list[float], seed: int = 0) -> tuple[float, float] | None:
    """95 % bootstrap interval of the mean over seeds, None with fewer than MIN_SEEDS."""
    if len(values) < MIN_SEEDS:
        return None
    rng = np.random.default_rng(seed)
    means = rng.choice(values, (BOOTSTRAP_SAMPLES, len(values))).mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def verdict(first: str, finish: tuple | None, time: tuple | None) -> str:
    """The rule fixed before the campaign: only an interval excluding 0 concludes."""
    if finish is None:
        return "non concluant"
    if finish[0] > 0:
        return f"{first} plus fiable"
    if finish[1] < 0:
        return f"{first} moins fiable"
    if time is None:
        return "non concluant"
    if time[0] > 0:
        return f"{first} plus lent"
    if time[1] < 0:
        return f"{first} plus rapide"
    return "non concluant"


def next_step(first: str, seeds: int, verdict: str) -> str:
    """Abandonment rule of E-59: a track that does not beat its reference stops.

    `first` is the track, the second arm its reference. Beating it means a conclusive gain
    in finishes, or in time with finishes not worse; anything else after MIN_SEEDS training
    seeds stops the track, noted in the memlog.
    """
    if seeds < MIN_SEEDS:
        return f"compléter ({MIN_SEEDS} seeds au moins)"
    if verdict in (f"{first} plus fiable", f"{first} plus rapide"):
        return "poursuivre"
    return "arrêter"


def compare(arms: dict, first: str, second: str) -> dict:
    paired = paired_differences(arms[first], arms[second])
    finish = paired["finish_rate"]
    time = paired["time_s"]
    finish_interval = bootstrap_interval(list(finish.values()))
    time_interval = bootstrap_interval(list(time.values()))
    decision = verdict(first, finish_interval, time_interval)
    return {
        "first": first,
        "second": second,
        "seeds": sorted(finish),
        "finish_rate": {"mean": _mean(finish), "interval": finish_interval, "per_seed": finish},
        "time_s": {"mean": _mean(time), "interval": time_interval, "per_seed": time},
        "verdict": decision,
        "next_step": next_step(first, len(finish), decision),
    }


def _mean(values: dict) -> float | None:
    return float(np.mean(list(values.values()))) if values else None


def arrivals(arms: dict, splits=UNSEEN_SPLITS) -> dict[str, tuple[int, int]]:
    """{arm: (finished, races)} on nominal races of `splits`."""
    out = {}
    for arm, runs in arms.items():
        races = [r for records in runs.values() for r in records if _keep(r, splits)]
        out[arm] = (sum(map(_done, races)), len(races))
    return out
