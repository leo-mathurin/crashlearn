"""Export deterministic policies and build self-contained tournament agents (E-25)."""

import ast
from pathlib import Path

import onnx
import torch

from crashlearn import features, history
from crashlearn.env import SPEED_MAX, SPEED_MIN, STEER_MAX

# action_to_controls, written out for an agent that cannot import this project
SPEED_MID = (SPEED_MAX + SPEED_MIN) / 2
SPEED_HALF = (SPEED_MAX - SPEED_MIN) / 2


class DeterministicPolicy(torch.nn.Module):
    """The deterministic action of a PPO or SAC policy, as `model.predict` returns it.

    PPO outputs the Gaussian mean, clipped to the action space. SAC squashes its action with
    tanh into [-1, 1] and `predict` rescales it to [low, high]: with a speed limit, the high
    bound of the speed is below 1, so the rescaling is part of the exported graph (E-24).
    """

    action_low: torch.Tensor
    action_high: torch.Tensor

    def __init__(self, policy):
        super().__init__()
        self.policy = policy
        self.squash = bool(policy.squash_output)
        self.register_buffer("action_low", torch.as_tensor(policy.action_space.low.copy()))
        self.register_buffer("action_high", torch.as_tensor(policy.action_space.high.copy()))

    def forward(self, observations):
        actions = self.policy._predict(observations, deterministic=True)
        if self.squash:  # resolved when tracing: a PPO graph is unchanged
            actions = self.action_low + (actions + 1.0) * 0.5 * (self.action_high - self.action_low)
        return torch.maximum(torch.minimum(actions, self.action_high), self.action_low)


# The name of the exporter before SAC (E-24), kept for the scripts and tests that use it.
DeterministicPPO = DeterministicPolicy


def export_onnx(policy: torch.nn.Module, path: Path, sample_input: torch.Tensor) -> None:
    """A float32 feature batch -> actions, opset 17, weights in model.onnx.data."""
    path = Path(path)
    data_path = path.with_name(path.name + ".data")
    if path.exists() or data_path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    policy = policy.cpu().eval()
    torch.onnx.export(
        policy,
        (sample_input.cpu(),),
        str(path),
        opset_version=17,
        dynamo=False,
        input_names=["features"],
        output_names=["actions"],
        dynamic_axes={"features": {0: "batch"}, "actions": {0: "batch"}},
    )
    model = onnx.load(path)
    onnx.save_model(
        model,
        path,
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=data_path.name,
        size_threshold=0,
    )
    onnx.checker.check_model(str(path))


# The only import the generated agent provides to the embedded modules.
EMBEDDED_IMPORT = "import numpy as np"


def _body(module) -> str:
    """The module source without its docstring and imports.

    Raises ValueError for any other import: the agent would fail with a NameError at race
    time, so the export fails now.
    """
    source = Path(module.__file__).read_text()
    lines = source.splitlines(keepends=True)
    tree = ast.parse(source)
    removed = set()
    for node in tree.body:
        if isinstance(node, ast.Import | ast.ImportFrom) and ast.unparse(node) != EMBEDDED_IMPORT:
            raise ValueError(
                f"{module.__name__} has `{ast.unparse(node)}`; the agent only provides "
                f"`{EMBEDDED_IMPORT}`"
            )
        if isinstance(node, ast.Import | ast.ImportFrom) or (
            node is tree.body[0]
            and isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            assert node.end_lineno is not None
            removed.update(range(node.lineno - 1, node.end_lineno))
    return "".join(line for i, line in enumerate(lines) if i not in removed)


def agent_source(depth: int, friction_cap: dict | None = None, action_repeat: int = 1) -> str:
    """Embed the canonical NumPy features/history; no imports from the training project.

    `friction_cap` ({"reference_mps", "exponent"}, E-49) bounds the speed command at
    reference × friction_current ** exponent: unchanged at friction 1, slower in the rain.

    `action_repeat` k > 1 (E-24): the history still takes every frame, the model runs at the
    steps that are multiples of k and each car holds its command in between, the rule of
    `history_env.holds_decision`. k = 1 generates the same file as before the option.
    """
    if depth not in (1, 4):
        raise ValueError(f"unsupported history depth: {depth}")
    if action_repeat < 1:
        raise ValueError(f"invalid action repeat: {action_repeat}")
    speed = f"float({SPEED_MID!r} + {SPEED_HALF!r} * action[0])"
    steer = f"float({STEER_MAX!r} * action[1])"
    controls = f"return {speed}, {steer}"
    if friction_cap is not None:
        reference, exponent = float(friction_cap["reference_mps"]), float(friction_cap["exponent"])
        if not (0 < reference <= SPEED_MAX and exponent >= 0):
            raise ValueError(f"invalid friction cap: {friction_cap}")
        # friction_current is in info at the tournament; missing or invalid reads as 1
        controls = (
            "friction = min(max(_number(info, 'friction_current', 1.0), 0.05), 1.0)\n"
            f"        speed = min({speed}, {reference!r} * friction ** {exponent!r})\n"
            f"        return speed, {steer}"
        )
    held = ""
    predict = f"""    def predict(self, obs, info):
        vector = self.history.push(obs, info, build_features(obs))
        action = self.session.run(None, {{self.input_name: vector[None]}})[0][0]
        action = np.clip(np.nan_to_num(action, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)
        {controls}
"""
    if action_repeat > 1:
        held = "\n        self.held = {}"
        predict = f"""    def predict(self, obs, info):
        vector = self.history.push(obs, info, build_features(obs))
        car, step = car_id(obs), decision_step(info)
        held = self.held.get(car)
        if (
            held is not None
            and step is not None
            and held[0] is not None
            and step % {action_repeat} != 0
            and step == held[0] + 1
        ):
            self.held[car] = (step, held[1])
            return held[1]
        controls = self._decide(vector, info)
        if not is_probe(obs, info):
            self.held[car] = (step, controls)
        return controls

    def _decide(self, vector, info):
        action = self.session.run(None, {{self.input_name: vector[None]}})[0][0]
        action = np.clip(np.nan_to_num(action, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)
        {controls}
"""
    return (
        '"""Generated by scripts/export_agent.py. Regenerate after changing features/history."""\n'
        "import os\n\nimport numpy as np\nimport onnxruntime as ort\n\n"
        + _body(features)
        + "\n"
        + _body(history)
        + "\n"
        + f"""
class Agent:
    def __init__(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        path = os.path.join(os.path.dirname(__file__), "model.onnx")
        self.session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.history = CarHistory({depth}){held}

{predict}"""
    )
