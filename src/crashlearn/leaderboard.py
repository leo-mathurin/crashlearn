"""The common bench and the ranking of candidate drivers (E-59, docs/bench.md).

Every candidate races the same 195 races (`bench()`), recorded by `evaluate_drivers.py
--variants`. The ranking reads only the 150 races on circuits a driver never trained on:
the training tracks reward a driver that learned them by heart, the flaw of the old driver2.

Score, fixed before the first bench results (2026-12-03): finishes first, then the time,
as the tournament ranks a race. Candidates whose finish rates lie within `TIE_POINTS` of the
best remaining candidate form one tier, ranked by their median time against the scripted
driver; below that gap, a finish-rate difference is noise on 150 races. Within a tier, the
time is measured on the races that every member finished (review of #42, 2026-12-08):
otherwise a candidate that finishes only the easy circuits would get a better time.
"""

import json
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from crashlearn.evaluation import Race, campaign

BENCH_VERSION = 1
SCORED_SPLITS = ("validation", "variant")
# about two standard errors of a 90 % finish rate measured on 150 races
TIE_POINTS = 5.0


def bench() -> list[Race]:
    """The frozen races of bench v1: the whole campaign, modified tracks included."""
    return campaign(variants=True)


def race_key(r: dict | Race) -> tuple:
    if isinstance(r, Race):
        return r.split, r.map, r.condition, r.seed
    return r["split"], r["map"], r["condition"], r["seed"]


def _done(r: dict) -> bool:
    return r["status"] == "FINISHED"


def _share(records: list[dict]) -> tuple[int, int]:
    return sum(map(_done, records)), len(records)


@dataclass
class Row:
    """What the bench says of one candidate (one result file)."""

    name: str
    driver: str
    missing: int  # bench races absent from the file: an incomplete candidate is not ranked
    scored: tuple[int, int]  # (finished, races) on never-trained circuits
    weather: tuple[int, int]  # perturbed conditions, validation tracks
    variant: tuple[int, int]
    train: tuple[int, int]  # shown, never scored
    time_ratio: float | None  # median of time / scripted time, see time_races
    dnf_by_map: dict[str, int] = field(default_factory=dict)  # scored races not finished
    ratios: dict[tuple, float] = field(default_factory=dict, repr=False)  # per scored race
    time_races: int | None = None  # races behind time_ratio: once ranked, the tier's common ones

    @property
    def finish_rate(self) -> float:
        done, races = self.scored
        return 100 * done / races if races else 0.0


def summarize(name: str, records: list[dict], reference: list[dict]) -> Row:
    """One candidate against the bench, its times against the scripted `reference`."""
    expected = {race_key(r) for r in bench()}
    mine = {race_key(r): r for r in records if race_key(r) in expected}
    ref = {race_key(r): r for r in reference}
    scored = [r for r in mine.values() if r["split"] in SCORED_SPLITS]
    ratios = {
        k: r["total_time_s"] / ref[k]["total_time_s"]
        for k, r in mine.items()
        if r["split"] in SCORED_SPLITS and _done(r) and k in ref and _done(ref[k])
    }
    drivers = {r.get("driver", "?") for r in records}
    return Row(
        name=name,
        driver=", ".join(sorted(drivers)),
        missing=len(expected - mine.keys()),
        scored=_share(scored),
        weather=_share([r for r in scored if r["condition"] != "nominal"]),
        variant=_share([r for r in scored if r["split"] == "variant"]),
        train=_share([r for r in mine.values() if r["split"] == "train"]),
        time_ratio=float(np.median(list(ratios.values()))) if ratios else None,
        dnf_by_map=dict(Counter(r["map"] for r in scored if not _done(r)).most_common()),
        ratios=ratios,
        time_races=len(ratios),
    )


def _on_common_races(tier: list[Row]) -> list[Row]:
    """The tier with each time measured on the races that all of its members finished."""
    if not all(r.ratios for r in tier):
        return tier  # rows built without per-race times keep the time they carry
    common = set.intersection(*(set(r.ratios) for r in tier))
    return [
        replace(
            r,
            time_ratio=float(np.median([r.ratios[k] for k in common])) if common else None,
            time_races=len(common),
        )
        for r in tier
    ]


def _time_key(row: Row) -> float:
    return row.time_ratio if row.time_ratio is not None else float("inf")


def rank(rows: list[Row]) -> list[tuple[int | None, Row]]:
    """(rank, row), best first. Incomplete candidates come last, without a rank."""
    remaining = sorted(
        (r for r in rows if r.missing == 0), key=lambda r: (-r.finish_rate, _time_key(r))
    )
    ranked: list[tuple[int | None, Row]] = []
    while remaining:
        anchor = remaining[0].finish_rate
        tier = [r for r in remaining if anchor - r.finish_rate <= TIE_POINTS]
        remaining = [r for r in remaining if r not in tier]
        for row in sorted(_on_common_races(tier), key=lambda r: (_time_key(r), -r.finish_rate)):
            ranked.append((len(ranked) + 1, row))
    incomplete = sorted((r for r in rows if r.missing), key=lambda r: r.name)
    return ranked + [(None, r) for r in incomplete]


def load(path: Path) -> list[dict]:
    return json.loads(path.read_text())


def _pct(share: tuple[int, int]) -> str:
    done, races = share
    return f"{100 * done / races:.1f} %".replace(".", ",") if races else "–"


def _ratio(value: float | None, races: int | None = None) -> str:
    if value is None:
        return "–"
    text = f"×{value:.2f}".replace(".", ",")
    return f"{text} ({races} courses)" if races is not None else text


COLUMNS = [
    "Rang",
    "Candidat",
    "Arrivées inédites",
    "Chrono / scripté",
    "Météo",
    "Variantes",
    "Train (hors score)",
    "Abandons",
]


def table(ranked: list[tuple[int | None, Row]]) -> list[list[str]]:
    rows = []
    for position, row in ranked:
        done, races = row.scored
        dnf = ", ".join(f"{m} {n}" for m, n in list(row.dnf_by_map.items())[:3])
        rows.append(
            [
                str(position) if position else f"incomplet ({row.missing} courses manquantes)",
                row.name,
                f"{_pct(row.scored)} ({done}/{races})",
                _ratio(row.time_ratio, row.time_races),
                _pct(row.weather),
                _pct(row.variant),
                _pct(row.train),
                dnf or "–",
            ]
        )
    return rows


def markdown(ranked: list[tuple[int | None, Row]]) -> str:
    lines = [
        f"Banc v{BENCH_VERSION} : {len(bench())} courses par candidat, score sur les courses "
        f"inédites ({', '.join(SCORED_SPLITS)}). Arrivées d'abord ; à moins de "
        f"{TIE_POINTS:g} points d'écart, le chrono médian rapporté au scripté départage, "
        "mesuré sur les courses que tout le palier a finies.",
        "",
        "| " + " | ".join(COLUMNS) + " |",
        "|" + "---|" * len(COLUMNS),
    ]
    lines += ["| " + " | ".join(cells) + " |" for cells in table(ranked)]
    return "\n".join(lines)
