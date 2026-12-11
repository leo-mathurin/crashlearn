import importlib.util
import json
from pathlib import Path

import pytest

from crashlearn import leaderboard
from crashlearn.comparison import next_step
from crashlearn.leaderboard import Row, bench, rank, summarize


def results(finishes=lambda race: True, time=100.0, driver="ppo", drop=0) -> list[dict]:
    """A result file over the whole bench; `drop` removes the last races."""
    races = bench()
    out = []
    for race in races[: len(races) - drop]:
        done = finishes(race)
        out.append(
            {
                "driver": driver,
                "split": race.split,
                "map": race.map,
                "condition": race.condition,
                "seed": race.seed,
                "status": "FINISHED" if done else "DNF",
                "total_time_s": time if done else None,
            }
        )
    return out


SCRIPTED = results(driver="scripted")


def row(name: str, rate: float, ratio: float | None, missing: int = 0) -> Row:
    done = round(rate * 1.5)
    return Row(name, "ppo", missing, (done, 150), (0, 0), (0, 0), (0, 0), ratio)


def test_the_bench_scores_only_never_trained_circuits():
    assert len(bench()) == 195
    trained_only = summarize("x", results(lambda r: r.split != "train"), SCRIPTED)
    assert trained_only.scored == (150, 150)
    assert trained_only.train == (0, 45)
    assert trained_only.variant == (78, 78)
    assert trained_only.weather == (60, 60)


def test_summary_counts_abandons_and_times_against_the_scripted_driver():
    lost = {"Montreal"}
    records = results(lambda r: r.map not in lost, time=80.0)
    summary = summarize("fast", records, SCRIPTED)
    assert summary.missing == 0
    assert summary.time_ratio == pytest.approx(0.8)
    assert summary.dnf_by_map == {"Montreal": 6 * 3}  # six conditions, three seeds
    assert summary.finish_rate == pytest.approx(100 * (150 - 18) / 150)


def test_finishes_rank_first_and_time_breaks_a_tie_within_five_points():
    rows = [row("safe", 90, 1.2), row("fast", 87, 0.8), row("fragile", 80, 0.6)]
    ranking = [(position, r.name) for position, r in rank(rows)]
    assert ranking == [(1, "fast"), (2, "safe"), (3, "fragile")]


def test_a_tier_compares_times_on_the_races_every_member_finished():
    # "partial" finishes only two races; "full" is slower there but very fast elsewhere.
    # On its own races "full" would win; on the races both finished, "partial" is faster.
    full = row("full", 90, None)
    full.ratios = {("v", "a"): 0.95, ("v", "b"): 0.95, ("v", "c"): 0.5, ("v", "d"): 0.5}
    partial = row("partial", 88, None)
    partial.ratios = {("v", "a"): 0.9, ("v", "b"): 0.9}
    ranked = rank([full, partial])
    assert [(p, r.name) for p, r in ranked] == [(1, "partial"), (2, "full")]
    assert [r.time_ratio for _, r in ranked] == [pytest.approx(0.9), pytest.approx(0.95)]
    assert [r.time_races for _, r in ranked] == [2, 2]


def test_a_candidate_alone_in_its_tier_keeps_its_own_time():
    alone = summarize("alone", results(time=80.0), SCRIPTED)
    [(position, ranked)] = rank([alone])
    assert position == 1
    assert ranked.time_ratio == pytest.approx(0.8)
    assert ranked.time_races == 150


def test_an_incomplete_candidate_is_listed_without_a_rank():
    rows = [row("complete", 70, 1.0), row("partial", 100, 0.5, missing=12)]
    assert [(p, r.name) for p, r in rank(rows)] == [(1, "complete"), (None, "partial")]
    assert summarize("p", results(drop=12), SCRIPTED).missing == 12


def test_a_track_continues_only_when_it_beats_its_reference():
    assert next_step("h4", 2, "non concluant").startswith("compléter")
    assert next_step("h4", 5, "h4 plus fiable") == "poursuivre"
    assert next_step("h4", 5, "h4 plus rapide") == "poursuivre"
    assert next_step("h4", 5, "non concluant") == "arrêter"
    assert next_step("h4", 5, "h4 plus lent") == "arrêter"


def test_one_command_ranks_every_result_file(tmp_path, monkeypatch, capsys):
    script = Path(__file__).resolve().parents[1] / "scripts" / "leaderboard.py"
    spec = importlib.util.spec_from_file_location("leaderboard_script", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    files = {
        "scripted": SCRIPTED,
        "driver1": results(lambda r: r.map != "Montreal", time=125.0),
        "driver2": results(time=72.0, drop=3),
    }
    for name, records in files.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(records))
    output = tmp_path / "leaderboard.md"
    paths = [str(tmp_path / f"{n}.json") for n in files]
    argv = ["leaderboard.py", "--reference", paths[0], *paths, "--output", str(output)]
    monkeypatch.setattr("sys.argv", argv)
    assert module.main() == 0

    lines = output.read_text().splitlines()
    assert lines[0].startswith(f"Banc v{leaderboard.BENCH_VERSION}")
    body = [line for line in lines if line.startswith("| ") and "Rang" not in line]
    assert body[0].startswith("| 1 | scripted | 100,0 % (150/150) | ×1,00 (150 courses) |")
    assert body[1].startswith("| 2 | driver1 | 88,0 % (132/150) | ×1,25 (132 courses) |")
    assert body[2].startswith("| incomplet (3 courses manquantes) | driver2 |")
    assert capsys.readouterr().out.strip() == output.read_text().strip()


def test_the_reference_must_be_the_scripted_driver(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts" / "leaderboard.py"
    spec = importlib.util.spec_from_file_location("leaderboard_script_ref", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = tmp_path / "d1.json"
    path.write_text(json.dumps(results()))
    monkeypatch.setattr("sys.argv", ["leaderboard.py", "--reference", str(path), str(path)])
    with pytest.raises(SystemExit):
        module.main()
