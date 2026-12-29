"""SAC training chain for driver3 (E-24), end to end through the PPO scripts. Slow: run by
the Training and ONNX CI job.

Locally: `uv sync --group train`, then `uv run pytest -m slow tests/test_train_sac.py`.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("stable_baselines3")
ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.slow


def run(script: str, *args) -> subprocess.CompletedProcess:
    command = [sys.executable, str(ROOT / "scripts" / script), *map(str, args)]
    return subprocess.run(command, cwd=ROOT, capture_output=True, text=True)


def train(run_dir: Path, *extra) -> subprocess.CompletedProcess:
    return run(
        "train_ppo.py",
        *("--algo", "sac", "--learning-starts", 512, "--max-speed", 5),
        *("--history-depth", 4, "--seed", 0, "--timesteps", 2048, "--n-envs", 2),
        *("--checkpoint-every", 1024, "--output-dir", run_dir),
        *extra,
    )


@pytest.fixture(scope="module")
def trained(tmp_path_factory) -> Path:
    run_dir = tmp_path_factory.mktemp("sac")
    result = train(run_dir)
    assert result.returncode == 0, result.stderr
    return run_dir


def test_a_sac_run_records_its_algorithm(trained):
    manifest = json.loads((trained / "manifest.json").read_text())
    assert manifest["status"] == "completed"
    assert manifest["driver"] == "sac-h4"
    assert manifest["config"]["algo"] == "sac"
    assert manifest["config"]["learning_starts"] == 512
    assert manifest["config"]["learning_rate"] == 3e-4
    assert "clip_range" not in manifest["config"]  # a PPO setting (E-52)
    assert manifest["timesteps_done"] >= 2048
    assert any(name.startswith("checkpoints/sac_attempt001_") for name in manifest["checkpoints"])


def test_a_sac_run_resumes_but_never_as_ppo(trained, tmp_path):
    import shutil

    copy = tmp_path / "run"
    shutil.copytree(trained, copy)
    refused = run(
        "train_ppo.py",
        *("--history-depth", 4, "--seed", 0, "--timesteps", 4096, "--n-envs", 2),
        *("--output-dir", copy, "--resume", copy / "model.zip"),
    )
    assert refused.returncode != 0
    assert "resume would change algo" in refused.stderr
    resumed = train(copy, "--resume", copy / "model.zip", "--timesteps", 3072)
    assert resumed.returncode == 0, resumed.stderr
    assert json.loads((copy / "manifest.json").read_text())["timesteps_done"] >= 3072


def test_a_ppo_run_cannot_initialize_a_sac_run(tmp_path):
    ppo = tmp_path / "ppo"
    result = run(
        "train_ppo.py",
        *("--history-depth", 1, "--seed", 0, "--timesteps", 64, "--n-envs", 1),
        *("--output-dir", ppo),
    )
    assert result.returncode == 0, result.stderr
    refused = train(tmp_path / "sac", "--history-depth", 1, "--initialize-from", ppo / "model.zip")
    assert refused.returncode != 0
    assert "source algorithm is ppo, not sac" in refused.stderr


@pytest.mark.parametrize("option", ["--friction-feature", "--progress-blind"])
def test_ppo_only_recipes_are_refused_with_sac(tmp_path, option):
    refused = train(tmp_path / "sac", option)
    assert refused.returncode != 0
    assert option in refused.stderr


def test_the_ppo_clip_range_is_refused_with_sac(tmp_path):
    refused = train(tmp_path / "sac", "--clip-range", 0.3)
    assert refused.returncode != 0
    assert "--clip-range is a PPO setting" in refused.stderr


def test_evaluating_a_sac_model_twice_gives_the_same_races(trained, tmp_path):
    def race(output: Path) -> dict:
        result = run(
            "evaluate_drivers.py",
            *("--run-dir", trained, "--output", output, "--map", "IMS"),
            *("--condition", "nominal", "--seed", 0, "--max-steps", 60),
        )
        assert result.returncode == 0, result.stderr
        return json.loads(output.read_text())[0]

    first, second = race(tmp_path / "a.json"), race(tmp_path / "b.json")
    assert first["driver"] == "sac-h4"
    assert first["trajectory_sha256"] == second["trajectory_sha256"]


def test_exported_sac_agent_matches_the_policy_on_real_observations(trained, tmp_path):
    from stable_baselines3 import SAC

    from crashlearn.env import CrashLearnEnv, action_to_controls
    from crashlearn.history_env import HistoryWrapper

    folder = tmp_path / "driver3"
    result = run("export_agent.py", "--run-dir", trained, "--output-dir", folder)
    assert result.returncode == 0, result.stderr
    assert json.loads((folder / "export.json").read_text())["algo"] == "sac"
    checked = run("../vendor/simulation/verify_submission.py", "--submission", folder)
    assert checked.returncode == 0, checked.stdout + checked.stderr
    spec = importlib.util.spec_from_file_location("exported_sac_agent", folder / "agent.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    agent = module.Agent()
    policy = SAC.load(trained / "model.zip", device="cpu")
    env = HistoryWrapper(CrashLearnEnv(maps="IMS", max_speed=5.0), 4)
    try:
        obs, info = env.reset(seed=1)
        for _ in range(50):
            expected = policy.predict(obs, deterministic=True)[0]
            controls = agent.predict(info["raw_obs"], info["step_info"])
            np.testing.assert_allclose(controls, action_to_controls(expected), atol=6e-5, rtol=0)
            obs, _, terminated, truncated, info = env.step(expected)
            if terminated or truncated:
                obs, info = env.reset(seed=1)
    finally:
        env.close()


@pytest.mark.parametrize("script", ["ablate_progress.py", "zero_opponent_weights.py"])
def test_ppo_only_derivations_refuse_a_sac_run(trained, tmp_path, script):
    result = run(script, "--run-dir", trained, "--output-dir", tmp_path / "derived")
    assert result.returncode != 0
    assert "only handles PPO runs" in result.stderr or "reactive" in result.stderr


@pytest.fixture(scope="module")
def repeated(tmp_path_factory) -> Path:
    run_dir = tmp_path_factory.mktemp("sac-repeat")
    result = train(
        run_dir,
        *("--action-repeat", 4, "--n-steps-return", 3, "--gamma", 0.98, "--buffer-size", 4096),
        *("--timesteps", 1024, "--checkpoint-every", 512),
    )
    assert result.returncode == 0, result.stderr
    return run_dir


def test_a_repeated_action_run_records_its_settings(repeated):
    config = json.loads((repeated / "manifest.json").read_text())["config"]
    settings = ("action_repeat", "n_steps", "gamma", "buffer_size")
    assert tuple(config[k] for k in settings) == (4, 3, 0.98, 4096)


def test_action_repeat_and_its_returns_are_sac_settings(tmp_path):
    refused = run(
        "train_ppo.py",
        *("--history-depth", 1, "--seed", 0, "--timesteps", 64, "--n-envs", 1),
        *("--output-dir", tmp_path / "ppo", "--action-repeat", 4),
    )
    assert refused.returncode != 0
    assert "SAC settings" in refused.stderr


def test_exported_repeated_agent_holds_like_the_evaluated_pilot(repeated, tmp_path):
    """The agent decides on the same steps as ModelPilot and sends the same commands."""
    spec = importlib.util.spec_from_file_location(
        "evaluate_drivers", ROOT / "scripts" / "evaluate_drivers.py"
    )
    assert spec is not None and spec.loader is not None
    evaluate_drivers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluate_drivers)

    from crashlearn.env import CrashLearnEnv, action_to_controls
    from crashlearn.history_env import HistoryWrapper

    folder = tmp_path / "driver3"
    result = run("export_agent.py", "--run-dir", repeated, "--output-dir", folder)
    assert result.returncode == 0, result.stderr
    assert json.loads((folder / "export.json").read_text())["action_repeat"] == 4
    checked = run("../vendor/simulation/verify_submission.py", "--submission", folder)
    assert checked.returncode == 0, checked.stdout + checked.stderr
    spec = importlib.util.spec_from_file_location("exported_repeat_agent", folder / "agent.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    agent = module.Agent()
    pilot, _ = evaluate_drivers.load_run(repeated)
    assert pilot.action_repeat == 4
    env = HistoryWrapper(CrashLearnEnv(maps="IMS", max_speed=5.0), 4)
    try:
        obs, info = env.reset(seed=1)
        pilot.reset()
        commands = []
        for _ in range(40):
            expected = pilot.act(obs, info)
            controls = agent.predict(info["raw_obs"], info["step_info"])
            np.testing.assert_allclose(controls, action_to_controls(expected), atol=6e-5, rtol=0)
            commands.append(tuple(np.round(controls, 6)))
            obs, _, terminated, truncated, info = env.step(expected)
            assert not (terminated or truncated)
    finally:
        env.close()
    for start in range(0, 40, 4):
        assert len(set(commands[start : start + 4])) == 1


def test_a_recorded_checkpoint_can_be_raced_but_not_another_file(repeated, tmp_path):
    name = "sac_attempt001_512_steps.zip"
    raced = run(
        "evaluate_drivers.py",
        *("--run-dir", repeated, "--checkpoint", name, "--output", tmp_path / "a.json"),
        *("--map", "IMS", "--condition", "nominal", "--seed", 0, "--max-steps", 40),
    )
    assert raced.returncode == 0, raced.stderr
    record = json.loads((tmp_path / "a.json").read_text())[0]
    assert record["checkpoint"] == name
    manifest = json.loads((repeated / "manifest.json").read_text())
    assert record["model_sha256"] == manifest["checkpoints"][f"checkpoints/{name}"]
    refused = run(
        "evaluate_drivers.py",
        *("--run-dir", repeated, "--checkpoint", "missing.zip", "--output", tmp_path / "b.json"),
    )
    assert refused.returncode != 0
    assert "not a checkpoint recorded" in refused.stderr


def test_a_recorded_checkpoint_can_be_exported_but_not_another_file(repeated, tmp_path):
    name = "sac_attempt001_512_steps.zip"
    folder = tmp_path / "driver3"
    exported = run(
        "export_agent.py", "--run-dir", repeated, "--checkpoint", name, "--output-dir", folder
    )
    assert exported.returncode == 0, exported.stderr
    record = json.loads((folder / "export.json").read_text())
    manifest = json.loads((repeated / "manifest.json").read_text())
    assert record["source_model_sha256"] == manifest["checkpoints"][f"checkpoints/{name}"]
    assert record["source_checkpoint"] == name
    assert record["source_model_sha256"] != manifest["model_sha256"]
    refused = run(
        "export_agent.py",
        *("--run-dir", repeated, "--checkpoint", "missing.zip", "--output-dir", tmp_path / "x"),
    )
    assert refused.returncode != 0
    assert "not a checkpoint recorded" in refused.stderr
    assert not (tmp_path / "x").exists()


def test_the_probe_refuses_a_checkpoint_the_run_did_not_record(repeated, tmp_path):
    refused = run(
        "probe_sac.py",
        *("--run-dir", repeated, "--checkpoint", "missing.zip", "--output", tmp_path / "p.json"),
    )
    assert refused.returncode != 0
    assert "not a checkpoint recorded" in refused.stderr
    assert "Traceback" not in refused.stderr
