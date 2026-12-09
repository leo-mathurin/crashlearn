"""Race one driver through the evaluation campaign (docs/experiments.md).

Writes one JSON record per race, failures included. DNF and timeouts are results: exit code 0
whenever the races ran. The sealed test tracks are not part of the campaign.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from crashlearn import MAX_DECISIONS
from crashlearn.env import OBS_SIZE, CrashLearnEnv, controls_to_action
from crashlearn.evaluation import CONDITIONS, EVAL_SEEDS, ScriptedPilot, campaign, evaluate
from crashlearn.experiments import (
    load_completed_run,
    load_model,
    provenance,
    run_action_repeat,
    run_algorithm,
    sha256,
)
from crashlearn.history_env import FrictionWrapper, HistoryWrapper, holds_decision


class ModelPilot:
    """A trained PPO or SAC model, driving deterministically.

    With `action_repeat` k > 1 (E-24), it decides every k steps and holds its command in
    between, by the same rule as the exported agent.
    """

    def __init__(self, path: Path, algo: str = "ppo", action_repeat: int = 1):
        self.model = load_model(path, algo, device="cpu")
        shape = self.model.observation_space.shape
        assert shape is not None
        self.depth = shape[0] // OBS_SIZE
        self.action_repeat = action_repeat
        self.held: tuple[int | None, object] | None = None

    def reset(self) -> None:
        self.held = None

    def act(self, obs, info):
        step = info.get("step_count")
        if self.held is not None and holds_decision(step, self.action_repeat, self.held[0]):
            self.held = (step, self.held[1])
            return self.held[1]
        action = self.model.predict(obs, deterministic=True)[0]
        self.held = (step, action)
        return action


class SubmissionPilot:
    """A delivered agent folder, loaded by the official loader: the exact code that races."""

    def __init__(self, folder: Path):
        from agent_loader import validate_and_load_agent

        self.agent_class = type(validate_and_load_agent(folder)[1])
        self.agent = None

    def reset(self) -> None:
        self.agent = self.agent_class()

    def act(self, obs, info):
        agent = self.agent
        if agent is None:
            raise RuntimeError("reset the submission pilot before requesting an action")
        return controls_to_action(*agent.predict(info["raw_obs"], info["step_info"]))


def load_submission(folder: Path) -> tuple[SubmissionPilot, dict]:
    exported = json.loads((folder / "export.json").read_text())
    metadata = {
        "driver": f"submission/{folder.name}",
        "train_seed": None,
        # the agent keeps its own history; the env only has to report raw observations
        "history_depth": 1,
        "agent_history_depth": exported["history_depth"],
        "source_model_sha256": exported["source_model_sha256"],
        "export_files": exported["files"],
        "friction_speed_cap": exported.get("friction_speed_cap"),
    }
    return SubmissionPilot(folder), metadata


def load_run(run_dir: Path, checkpoint: str | None = None) -> tuple[ModelPilot, dict]:
    """The final model of a completed run, or one of its recorded checkpoints (E-24)."""
    manifest = load_completed_run(run_dir)
    model = run_dir / "model.zip"
    model_sha256 = manifest["model_sha256"]
    if checkpoint is not None:
        name = f"checkpoints/{checkpoint}"
        model = run_dir / name
        model_sha256 = manifest.get("checkpoints", {}).get(name)
        if model_sha256 is None or not model.is_file() or sha256(model) != model_sha256:
            raise ValueError(f"{name} is not a checkpoint recorded by this run")
    pilot = ModelPilot(model, run_algorithm(manifest), run_action_repeat(manifest))
    if pilot.depth != manifest["history_depth"]:
        raise ValueError(f"{model}: depth {pilot.depth}, manifest {manifest['history_depth']}")
    metadata = {
        "driver": manifest["driver"],
        "train_seed": manifest["train_seed"],
        "history_depth": pilot.depth,
        "model_sha256": model_sha256,
        "checkpoint": checkpoint,
        "budget_timesteps": manifest["budget_timesteps"],
        "training_config": manifest["config"],
        "initialization": manifest.get("initialization"),
        "derivation": manifest.get("derivation"),
    }
    return pilot, metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-dir", type=Path, help="directory written by train_ppo.py")
    source.add_argument("--scripted", action="store_true", help="the E-11 control driver")
    source.add_argument("--submission", type=Path, help="a submission/<driver> folder")
    parser.add_argument(
        "--checkpoint", help="with --run-dir: a file of its checkpoints/ instead of model.zip"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--map", action="append", dest="maps", help="restrict the campaign")
    parser.add_argument("--condition", action="append", choices=CONDITIONS, dest="conditions")
    parser.add_argument("--seed", action="append", type=int, dest="seeds")
    parser.add_argument(
        "--max-steps", type=int, default=MAX_DECISIONS, help="decisions before TIMEOUT"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists; preserve prior results")

    races = campaign(args.maps, args.conditions, tuple(args.seeds or EVAL_SEEDS))
    if not races:
        parser.error("no race left: --map must name a training or validation track")

    metadata: dict[str, Any]
    if args.scripted:
        pilot = ScriptedPilot()
        metadata = {"driver": "scripted", "train_seed": None, "history_depth": 1}
    elif args.submission:
        pilot, metadata = load_submission(args.submission)
    else:
        try:
            pilot, metadata = load_run(args.run_dir, args.checkpoint)
        except ValueError as error:
            parser.error(str(error))
    metadata |= {**provenance(), "max_steps": args.max_steps}

    env = HistoryWrapper(CrashLearnEnv(max_episode_steps=args.max_steps), metadata["history_depth"])
    if (metadata.get("training_config") or {}).get("friction_feature"):
        env = FrictionWrapper(env)
    try:
        records = evaluate(env, pilot, races, args.output, metadata)
    finally:
        env.close()

    finished = sum(r["status"] == "FINISHED" for r in records)
    print(f"{metadata['driver']}: {finished}/{len(records)} finished, wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
