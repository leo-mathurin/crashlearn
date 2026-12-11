"""Run records: provenance, frozen resumes and the final status of every attempt."""

import json

import pytest

from crashlearn.experiments import Run, initialization_source, provenance, sha256, write_json

CONFIG = {"n_envs": 2, "fixed_map_workers": False, "max_speed": 10.0, "random_start": False}


def open_run(directory, resume=None, **config):
    return Run.open(directory, history_depth=1, seed=0, config=CONFIG | config, resume=resume)


def manifest(run_dir):
    return json.loads((run_dir / "manifest.json").read_text())


def test_provenance_pins_the_inputs_of_a_run():
    assert {"commit", "dirty", "sim_sha256", "features_sha256", "reward_sha256"} <= set(
        provenance()
    )


def test_a_failed_attempt_keeps_its_error(tmp_path):
    run = open_run(tmp_path)
    with pytest.raises(RuntimeError), run.attempt(budget_timesteps=10, resumed_from=None):
        raise RuntimeError("no GPU")
    record = manifest(tmp_path)
    assert record["status"] == record["attempts"][0]["status"] == "failed"
    assert "no GPU" in record["error"]
    assert record["attempts"][0]["finished_utc"]


def test_an_interruption_is_not_a_failure(tmp_path):
    run = open_run(tmp_path)
    with pytest.raises(KeyboardInterrupt), run.attempt(budget_timesteps=10, resumed_from=None):
        raise KeyboardInterrupt
    assert manifest(tmp_path)["status"] == "interrupted"


@pytest.mark.parametrize("training_fails", [False, True])
def test_a_cleanup_failure_still_writes_the_final_manifest(tmp_path, training_fails):
    run = open_run(tmp_path)
    closed = []

    def fail():
        raise RuntimeError("logger cleanup failure")

    with pytest.raises(RuntimeError, match="cleanup failure"):
        with run.attempt(budget_timesteps=10, resumed_from=None) as cleanups:
            cleanups.callback(closed.append, "env")
            cleanups.callback(fail)
            if training_fails:
                raise RuntimeError("training failure")
    attempt = manifest(tmp_path)["attempts"][-1]
    assert attempt["status"] == "failed" and attempt["finished_utc"]
    assert "logger cleanup failure" in attempt["cleanup_error"]
    assert closed == ["env"]


def test_a_new_run_never_replaces_an_existing_folder(tmp_path):
    (tmp_path / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="not empty"):
        open_run(tmp_path)


@pytest.mark.parametrize(
    "change",
    [
        {"max_speed": 5.0},
        {"random_start": True},
        {"n_envs": 4},
        # PBT (E-52): PPO.load keeps the saved values, so a resume must not claim others
        {"learning_rate": 1e-3},
        {"clip_range": 0.1},
    ],
)
def test_a_resume_refuses_another_training_distribution(tmp_path, change):
    run = open_run(tmp_path)
    run.manifest["attempts"].append({})
    run.save()
    checkpoint = tmp_path / "checkpoints" / "ppo.zip"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"")
    with pytest.raises(ValueError, match=next(iter(change))):
        open_run(tmp_path, resume=checkpoint, **change)


@pytest.mark.parametrize(("declared", "dirty"), [("true", True), ("false", False)])
def test_the_station_declares_whether_the_tree_was_clean(monkeypatch, declared, dirty):
    monkeypatch.setenv("GIT_DIRTY", declared)
    assert provenance()["dirty"] is dirty


def test_a_system_exit_does_not_leave_the_run_running(tmp_path):
    run = open_run(tmp_path)
    with pytest.raises(SystemExit), run.attempt(budget_timesteps=10, resumed_from=None):
        raise SystemExit(1)
    record = manifest(tmp_path)
    assert record["status"] == record["attempts"][0]["status"] == "interrupted"


def test_a_json_write_keeps_the_previous_content_when_it_fails(tmp_path):
    path = tmp_path / "races.json"
    write_json(path, [{"race": 1}])
    with pytest.raises(TypeError):
        write_json(path, [{"race": 2, "not": object()}])
    assert json.loads(path.read_text()) == [{"race": 1}]


def recorded_run(run_dir, **changes):
    """A completed run folder with a final model and one periodic checkpoint."""
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "model.zip").write_bytes(b"final")
    (run_dir / "checkpoints" / "a.zip").write_bytes(b"periodic")
    record = provenance() | {
        "run_id": "source",
        "history_depth": 1,
        "model_sha256": sha256(run_dir / "model.zip"),
        "checkpoints": {"checkpoints/a.zip": sha256(run_dir / "checkpoints" / "a.zip")},
    }
    (run_dir / "manifest.json").write_text(json.dumps(record | changes))
    return run_dir


@pytest.mark.parametrize("name", ["model.zip", "checkpoints/a.zip"])
def test_an_initialization_names_its_recorded_source(tmp_path, name):
    source = recorded_run(tmp_path)
    found = initialization_source(source / name, history_depth=1)
    assert found == {"source_run_dir": str(source.resolve()), "source_run_id": "source"}


@pytest.mark.parametrize(
    ("changes", "depth", "message"),
    [
        ({"features_sha256": "0" * 64}, 1, "different features_sha256"),
        ({"history_sha256": "0" * 64}, 1, "different history_sha256"),
        ({}, 4, "history depth"),
        ({"model_sha256": "0" * 64}, 1, "does not match a checkpoint"),
    ],
)
def test_an_initialization_refuses_another_preprocessing(tmp_path, changes, depth, message):
    source = recorded_run(tmp_path, **changes)
    with pytest.raises(ValueError, match=message):
        initialization_source(source / "model.zip", history_depth=depth)


def test_an_initialization_needs_a_run_folder(tmp_path):
    (tmp_path / "loose.zip").write_bytes(b"weights")
    with pytest.raises(ValueError, match="no run manifest"):
        initialization_source(tmp_path / "loose.zip", history_depth=1)
