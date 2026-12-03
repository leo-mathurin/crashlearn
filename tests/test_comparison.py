"""Arm comparison by bootstrap over training seeds (E-57): arms, pairing, intervals, verdict."""

import json

import pytest

from crashlearn import comparison

DROPOUT = {"feature_dropout": 0.1}


def race(split, map_, seed, finished, time=100.0, condition="nominal"):
    return {
        "split": split,
        "map": map_,
        "condition": condition,
        "seed": seed,
        "status": "FINISHED" if finished else "CRASHED",
        "total_time_s": time if finished else None,
    }


def run(races, config=None, depth=4):
    return [r | {"training_config": config or {}, "history_depth": depth} for r in races]


def write(folder, name, records):
    (folder / f"{name}.json").write_text(json.dumps(records))


def test_arms_come_from_the_file_name_not_the_driver(tmp_path):
    races = [race("validation", "Montreal", 0, True)]
    for seed in range(3):
        write(tmp_path, f"h4-seed{seed}", run(races))
        write(tmp_path, f"h4-dropout-seed{seed}", run(races, DROPOUT))
    arms = comparison.load_arms(tmp_path)
    assert set(arms) == {"h4", "h4-dropout"}
    assert sorted(arms["h4-dropout"]) == [0, 1, 2]


def test_an_arm_refuses_mixed_configs(tmp_path):
    races = [race("validation", "Montreal", 0, True)]
    write(tmp_path, "h4-seed0", run(races))
    write(tmp_path, "h4-seed1", run(races, DROPOUT))
    with pytest.raises(ValueError, match="differs"):
        comparison.load_arms(tmp_path)


def test_pairing_keeps_unseen_nominal_races_and_times_on_both_finished():
    first = {
        0: run(
            [
                race("validation", "A", 0, True, 110),
                race("variant", "B@mirror", 0, True, 210),
                race("variant", "C@narrow", 0, False),
                race("train", "D", 0, False),  # trained on: ignored
                race("validation", "A", 0, False, condition="heavy_rain"),  # perturbed: ignored
            ]
        )
    }
    second = {
        0: run(
            [
                race("validation", "A", 0, True, 100),
                race("variant", "B@mirror", 0, False),
                race("variant", "C@narrow", 0, True, 50),
                race("train", "D", 0, True, 10),
                race("validation", "A", 0, True, 10, condition="heavy_rain"),
            ]
        )
    }
    paired = comparison.paired_differences(first, second)
    assert paired["finish_rate"][0] == pytest.approx((0 + 1 - 1) / 3)
    assert paired["time_s"][0] == pytest.approx(10.0)  # only A, finished by both


def test_bootstrap_needs_three_seeds_and_is_reproducible():
    assert comparison.bootstrap_interval([1.0, 2.0]) is None
    values = [0.1, -0.2, 0.05, 0.3, -0.1]
    interval = comparison.bootstrap_interval(values)
    assert interval is not None
    low, high = interval
    assert low < sum(values) / len(values) < high
    assert comparison.bootstrap_interval(values) == (low, high)


@pytest.mark.parametrize(
    ("finish", "time", "expected"),
    [
        ((0.01, 0.2), None, "h4 plus fiable"),
        ((-0.3, -0.01), None, "h4 moins fiable"),
        ((-0.1, 0.1), (1.2, 5.3), "h4 plus lent"),
        ((-0.1, 0.1), (-5.0, -1.0), "h4 plus rapide"),
        ((-0.1, 0.1), (-0.6, 2.1), "non concluant"),
        (None, (1.0, 2.0), "non concluant"),
    ],
)
def test_verdict_follows_the_rule_fixed_before_the_runs(finish, time, expected):
    assert comparison.verdict("h4", finish, time) == expected
