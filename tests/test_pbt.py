"""scripts/pbt.py: how the population is scored and renewed (E-52). No training here."""

import argparse
import importlib.util
import json
import random
from pathlib import Path

import pytest
from conftest import ROOT

spec = importlib.util.spec_from_file_location("pbt", ROOT / "scripts" / "pbt.py")
assert spec is not None and spec.loader is not None
pbt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pbt)


def record(split: str, status: str, progress: float) -> dict:
    return {"split": split, "status": status, "progress_laps": progress}


def test_score_ignores_training_tracks_and_ranks_finishes_first():
    records = [
        record("train", "FINISHED", 3.0),
        record("validation", "FINISHED", 3.0),
        record("validation", "DNF", 1.0),
    ]
    assert pbt.score_records(records) == (0.5, 2.0)
    # one finish beats any progress without finishing
    assert (0.5, 0.1) > (0.0, 2.9)


def test_score_needs_validation_races():
    with pytest.raises(ValueError, match="no validation race"):
        pbt.score_records([record("train", "FINISHED", 3.0)])


def test_weak_agents_copy_an_elite_and_mutate_within_bounds():
    population = [
        {"id": i, "learning_rate": 3e-4, "clip_range": 0.2, "checkpoint": f"c{i}", "score": s}
        for i, s in enumerate([(0.1, 1.0), (0.9, 2.0), (0.5, 1.5), (0.0, 0.2)])
    ]
    renewed = pbt.exploit_and_explore(population, elite_count=2, rng=random.Random(0))

    assert [agent["id"] for agent in renewed] == [0, 1, 2, 3]
    elites = {1: "c1", 2: "c2"}
    for agent in renewed:
        if agent["id"] in elites:  # elites keep their own weights and settings
            assert agent["checkpoint"] == elites[agent["id"]]
            assert (agent["learning_rate"], agent["clip_range"]) == (3e-4, 0.2)
        else:
            assert agent["checkpoint"] in elites.values()
            assert agent["parent"] in elites
            assert pbt.LR_BOUNDS[0] <= agent["learning_rate"] <= pbt.LR_BOUNDS[1]
            assert pbt.CLIP_BOUNDS[0] <= agent["clip_range"] <= pbt.CLIP_BOUNDS[1]


@pytest.mark.slow
def test_two_generations_run_end_to_end(tmp_path, monkeypatch):
    """Train, evaluate, copy and mutate, then train again from the copied weights."""
    pytest.importorskip("stable_baselines3")
    monkeypatch.setattr(pbt, "INITIAL_POPULATION", pbt.INITIAL_POPULATION[:2])
    monkeypatch.setattr(pbt, "POPULATION_SIZE", 2)
    monkeypatch.setattr(pbt, "EVAL_ARGS", ["--condition", "nominal", "--seed", "0"])
    args = argparse.Namespace(
        generations=2,
        timesteps=4096,
        history_depth=1,
        seed=0,
        n_envs=2,
        torch_threads=1,
        device="cpu",
        elite_count=1,
        output_dir=tmp_path,
        train_args=["--checkpoint-every", "4096"],
    )
    pbt.run_pbt(args)

    best = json.loads((tmp_path / "best_agent.json").read_text())
    assert best["generation"] in (0, 1)
    assert Path(best["checkpoint"]).is_file()
    for agent in (0, 1):
        manifest = json.loads(
            (tmp_path / "generation_1" / f"agent_{agent}" / "manifest.json").read_text()
        )
        assert manifest["initialization"]  # generation 1 starts from a copied checkpoint
