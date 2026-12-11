"""Export one completed PPO or SAC run to a tournament agent and check numerical parity."""

import argparse
import json
from pathlib import Path
from typing import cast

import numpy as np
import onnxruntime as ort
import torch
from gymnasium import spaces

from crashlearn.env import action_to_controls
from crashlearn.experiments import (
    load_completed_run,
    load_model,
    provenance,
    require_empty,
    run_action_repeat,
    run_algorithm,
    run_model,
    sha256,
)
from crashlearn.export import DeterministicPolicy, agent_source, export_onnx
from crashlearn.features import FEATURE_SIZE


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--checkpoint", help="a file of the run's checkpoints/ instead of model.zip (E-24)"
    )
    parser.add_argument(
        "--friction-exponent",
        type=float,
        help="E-49: bound the speed at the model limit times friction_current ** exponent",
    )
    args = parser.parse_args()
    if args.friction_exponent is not None and args.friction_exponent < 0:
        parser.error("--friction-exponent must be non-negative")
    try:
        manifest = load_completed_run(args.run_dir)
        require_empty(args.output_dir)
        model_path, model_sha256 = run_model(args.run_dir, manifest, args.checkpoint)
    except ValueError as error:
        parser.error(str(error))
    current = provenance()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    algo = run_algorithm(manifest)
    model = load_model(model_path, algo, device="cpu")
    depth = manifest["history_depth"]
    if model.observation_space.shape != (FEATURE_SIZE * depth,):
        parser.error("model observation shape differs from the manifest")
    inputs = np.random.default_rng(0).uniform(-1, 1, (256, FEATURE_SIZE * depth)).astype(np.float32)
    path = args.output_dir / "model.onnx"
    export_onnx(DeterministicPolicy(model.policy), path, torch.from_numpy(inputs[:1]))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    outputs = session.run(None, {"features": inputs})[0]
    assert isinstance(outputs, np.ndarray)
    expected = model.predict(inputs, deterministic=True)[0]
    np.testing.assert_allclose(outputs, expected, atol=1e-5, rtol=0)
    friction_cap = None
    action_space = cast(spaces.Box, model.action_space)
    if args.friction_exponent is not None:
        reference = action_to_controls(action_space.high)[0]
        friction_cap = {"reference_mps": reference, "exponent": args.friction_exponent}
    repeat = run_action_repeat(manifest)
    (args.output_dir / "agent.py").write_text(agent_source(depth, friction_cap, repeat))
    result = {
        **current,
        "source_run_id": manifest["run_id"],
        "algo": algo,
        "source_model_sha256": model_sha256,
        "source_checkpoint": args.checkpoint,
        "derivation": manifest.get("derivation"),
        "history_depth": depth,
        "action_low": action_space.low.tolist(),
        "action_high": action_space.high.tolist(),
        "max_normalized_action_error": float(np.max(np.abs(outputs - expected))),
        "parity_samples": len(inputs),
        "parity_atol": 1e-5,
        "opset": 17,
        "friction_speed_cap": friction_cap,
        "action_repeat": repeat,
        "files": {p.name: sha256(p) for p in sorted(args.output_dir.iterdir()) if p.is_file()},
    }
    (args.output_dir / "export.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"Exported {args.output_dir}; "
        f"max normalized action error {result['max_normalized_action_error']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
