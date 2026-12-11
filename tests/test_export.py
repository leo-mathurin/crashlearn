"""ONNX export contract (E-25), run by the Training and ONNX CPU job.

Naming assumption (NOT fixed by the subject): `crashlearn.export.export_onnx(policy, path,
sample_input)` exports a `torch.nn.Module` mapping a float32 feature batch to actions,
writing `path` (and `path.data` when weights are external).
"""

from typing import Any

import numpy as np
import onnxruntime as ort
import pytest
from conftest import import_if_present

torch = import_if_present("torch")
export = import_if_present("crashlearn.export")

TORCH_ONNX_ATOL = 1e-5
N_FEATURES = 16


def test_onnx_matches_torch(tmp_path):
    torch.manual_seed(0)
    policy = torch.nn.Sequential(
        torch.nn.Linear(N_FEATURES, 32), torch.nn.Tanh(), torch.nn.Linear(32, 2)
    ).eval()
    inputs = np.random.default_rng(0).uniform(-1, 1, (64, N_FEATURES)).astype(np.float32)
    path = tmp_path / "model.onnx"

    export.export_onnx(policy, path, torch.from_numpy(inputs[:1]))

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    (onnx_out,) = session.run(None, {session.get_inputs()[0].name: inputs})
    assert isinstance(onnx_out, np.ndarray)
    with torch.no_grad():
        torch_out = policy(torch.from_numpy(inputs)).numpy()
    np.testing.assert_allclose(onnx_out, torch_out, atol=TORCH_ONNX_ATOL, rtol=0)


def test_export_keeps_the_trained_action_bounds(tmp_path):
    sb3 = pytest.importorskip("stable_baselines3")
    from crashlearn.env import CrashLearnEnv, controls_to_action
    from crashlearn.features import FEATURE_SIZE

    env = CrashLearnEnv(max_speed=5.0)
    try:
        model = sb3.PPO("MlpPolicy", env, device="cpu", seed=0)
        with torch.no_grad():
            model.policy.action_net.weight.zero_()
            model.policy.action_net.bias.copy_(torch.tensor([5.0, -5.0]))
        inputs = np.zeros((4, FEATURE_SIZE), dtype=np.float32)
        expected = model.predict(inputs, deterministic=True)[0]
        path = tmp_path / "bounded.onnx"
        export.export_onnx(
            export.DeterministicPPO(model.policy), path, torch.from_numpy(inputs[:1])
        )
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        (actual,) = session.run(None, {session.get_inputs()[0].name: inputs})
        assert isinstance(actual, np.ndarray)
        np.testing.assert_allclose(actual, expected, atol=TORCH_ONNX_ATOL, rtol=0)
        upper = controls_to_action(5.0, 0.0)[0]
        np.testing.assert_allclose(actual[:, 0], upper, atol=TORCH_ONNX_ATOL, rtol=0)
    finally:
        env.close()


def test_sac_export_rescales_its_squashed_actions_like_predict(tmp_path):
    """E-24: SAC squashes into [-1, 1], predict rescales to the speed-limited space."""
    sb3 = pytest.importorskip("stable_baselines3")
    from crashlearn.env import CrashLearnEnv
    from crashlearn.features import FEATURE_SIZE

    env = CrashLearnEnv(max_speed=5.0)
    try:
        model = sb3.SAC("MlpPolicy", env, device="cpu", seed=0, buffer_size=1_000)
        inputs = np.random.default_rng(0).uniform(-1, 1, (256, FEATURE_SIZE)).astype(np.float32)
        expected = model.predict(inputs, deterministic=True)[0]
        policy = export.DeterministicPolicy(model.policy)
        assert policy.squash
        path = tmp_path / "sac.onnx"
        export.export_onnx(policy, path, torch.from_numpy(inputs[:1]))
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        (actual,) = session.run(None, {session.get_inputs()[0].name: inputs})
        assert isinstance(actual, np.ndarray)
        np.testing.assert_allclose(actual, expected, atol=TORCH_ONNX_ATOL, rtol=0)
        high = model.policy.action_space.high
        assert high[0] < 1.0  # the speed limit: without the rescaling, the parity fails
        assert np.all(actual <= high + TORCH_ONNX_ATOL)
    finally:
        env.close()


class _FullThrottle:
    """Stands for the ONNX session: always the highest speed command, straight ahead."""

    def __init__(self, *args, **kwargs):
        pass

    def get_inputs(self):
        return [type("Input", (), {"name": "features"})()]

    def run(self, outputs, feed):
        return [np.array([[1.0, 0.0]], dtype=np.float32)]


def _agent(monkeypatch, friction_cap):
    namespace: dict[str, Any] = {"__file__": "agent.py"}
    exec(export.agent_source(1, friction_cap), namespace)
    monkeypatch.setattr(namespace["ort"], "InferenceSession", _FullThrottle)
    return namespace["Agent"]()


@pytest.mark.parametrize(
    ("info", "expected"),
    [({"friction_current": 0.7}, 4.75 * 0.7**0.5), ({"friction_current": 1.0}, 4.75), ({}, 4.75)],
)
def test_the_friction_cap_bounds_the_speed_by_the_friction_in_info(monkeypatch, info, expected):
    agent = _agent(monkeypatch, {"reference_mps": 4.75, "exponent": 0.5})
    speed, steering = agent.predict({"agent_id": 0}, info)
    assert speed == pytest.approx(expected) and steering == 0.0


def test_without_a_friction_cap_the_agent_ignores_the_friction(monkeypatch):
    agent = _agent(monkeypatch, None)
    assert agent.predict({"agent_id": 0}, {"friction_current": 0.7})[0] == pytest.approx(10.0)


def test_without_action_repeat_the_agent_is_generated_as_before():
    """E-24: k = 1 must leave driver1 and driver2 sources untouched."""
    for depth in (1, 4):
        for cap in (None, {"reference_mps": 4.75, "exponent": 0.5}):
            assert export.agent_source(depth, cap) == export.agent_source(depth, cap, 1)
    assert "self.held" not in export.agent_source(4)


class _Counter:
    """Stands for the ONNX session: each run returns a new speed command."""

    def __init__(self, *args, **kwargs):
        self.calls = 0

    def get_inputs(self):
        return [type("Input", (), {"name": "features"})()]

    def run(self, outputs, feed):
        self.calls += 1
        return [np.array([[self.calls / 100, 0.0]], dtype=np.float32)]


def _repeating_agent(monkeypatch, repeat):
    namespace: dict[str, Any] = {"__file__": "agent.py"}
    exec(export.agent_source(4, None, repeat), namespace)
    monkeypatch.setattr(namespace["ort"], "InferenceSession", _Counter)
    return namespace["Agent"]()


def _obs(car, velocity=1.0):
    return {"agent_id": car, "velocity": velocity, "lidar": [3.0] * 100, "lap_count": 0}


def test_action_repeat_holds_each_car_command_between_its_decisions(monkeypatch):
    agent = _repeating_agent(monkeypatch, 4)
    speeds = {0: [], 1: []}
    for step in range(10):
        for car in (0, 1):
            speeds[car].append(agent.predict(_obs(car), {"step_count": step})[0])
    # both cars decide at 0, 4 and 8: six model runs, each car keeps its own command
    assert agent.session.calls == 6
    for values in speeds.values():
        assert values[0:4] == [values[0]] * 4 and values[4:8] == [values[4]] * 4
        assert len({values[0], values[4], values[8]}) == 3


def test_action_repeat_decides_again_after_a_gap_or_without_a_step(monkeypatch):
    agent = _repeating_agent(monkeypatch, 4)
    agent.predict(_obs(0), {"step_count": 0})
    agent.predict(_obs(0), {"step_count": 2})  # a skipped call: decide now
    agent.predict(_obs(0), {})  # no step counter: decide now
    assert agent.session.calls == 3


def test_the_dry_run_probe_never_becomes_a_held_command(monkeypatch):
    agent = _repeating_agent(monkeypatch, 4)
    probe = {"agent_id": 0, "velocity": 0.0, "lidar": [5.0] * 100, "lap_count": 0}
    agent.predict(probe, {"step_count": 0})
    agent.predict(_obs(0), {"step_count": 1})
    assert agent.session.calls == 2


def test_an_import_the_agent_does_not_provide_fails_the_export(tmp_path, monkeypatch):
    module = tmp_path / "embedded.py"
    module.write_text('"""Doc."""\n\nimport math\nimport numpy as np\n\nX = math.pi\n')
    fake = type("Module", (), {"__file__": str(module), "__name__": "embedded"})
    with pytest.raises(ValueError, match="import math"):
        export._body(fake)
    module.write_text('"""Doc."""\n\nimport numpy as np\n\nX = np.pi\n')
    assert export._body(fake).strip() == "X = np.pi"
