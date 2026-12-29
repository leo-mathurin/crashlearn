"""Probe SAC checkpoints on the training tracks only (E-24, docs/experiments.md).

Two measures per checkpoint, written to one JSON file:

- critic: over a fixed set of states, how much the critic prefers 5 m/s to 2 m/s, in units
  of the gap between its two Q heads, and the speed it rates best. On 2026-12-09 this
  gap was 40 times the value of one 20 Hz command: the policy could not learn to speed up.
- driving: one deterministic race per training track, official start, nominal, at most
  `--max-steps` decisions: progress, commanded speed, DNF.

The fixed states come from the E-11 scripted driver from random starts, so every run and
checkpoint is probed on the same inputs. Validation tracks are never used: choosing a
checkpoint on them would bias the validation measure.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from evaluate_drivers import ModelPilot

from crashlearn.env import CrashLearnEnv, action_to_controls, controls_to_action
from crashlearn.evaluation import ScriptedPilot, campaign, run_race
from crashlearn.experiments import provenance, run_action_repeat, run_algorithm, sha256
from crashlearn.history_env import HistoryWrapper
from crashlearn.tracks import train_tracks

SPEEDS = (-2.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0)
STATE_SEED = 1000


def probe_states(depth: int, max_speed: float, per_track: int, every: int) -> np.ndarray:
    pilot = ScriptedPilot()
    env = HistoryWrapper(CrashLearnEnv(random_start=True, max_speed=max_speed), depth)
    states = []
    try:
        for i, track in enumerate(train_tracks()):
            obs, info = env.reset(seed=STATE_SEED + i, options={"map": track})
            pilot.reset()
            kept = 0
            for step in range(per_track * every):
                if step % every == 0:
                    states.append(obs)
                    kept += 1
                obs, _, terminated, truncated, info = env.step(pilot.act(obs, info))
                if terminated or truncated:
                    break
    finally:
        env.close()
    return np.asarray(states, dtype=np.float32)


def critic_measure(model, states: np.ndarray, max_speed: float) -> dict:
    observations = torch.as_tensor(states)
    space = model.action_space
    low = torch.as_tensor(space.low)
    high = torch.as_tensor(space.high)
    speeds = [v for v in SPEEDS if v <= max_speed]
    with torch.no_grad():
        mean, _, _ = model.actor.get_action_dist_params(observations)
        policy = low + (torch.tanh(mean) + 1.0) * 0.5 * (high - low)
        heads = []
        for speed in speeds:
            action = policy.clone()
            action[:, 0] = float(controls_to_action(speed, 0.0)[0])
            scaled = (2.0 * (action - low) / (high - low) - 1.0).clamp(-1.0, 1.0)
            heads.append(torch.stack(model.critic(observations, scaled)))
        q = torch.stack(heads)  # speeds x 2 heads x states x 1
    low_q = q.min(dim=1).values.squeeze(-1)  # speeds x states, what SAC maximizes
    gap = (q[:, 0] - q[:, 1]).abs().mean().item()
    two, five = speeds.index(2.0), len(speeds) - 1
    best = np.asarray(speeds)[low_q.argmax(dim=0).numpy()]
    policy_speeds = [action_to_controls(a)[0] for a in policy.numpy()]
    return {
        "states": len(states),
        "speeds_mps": speeds,
        "q_by_speed": [round(float(v), 3) for v in low_q.mean(dim=1)],
        "head_gap": round(gap, 3),
        "fast_minus_slow_over_gap": round(float((low_q[five] - low_q[two]).mean()) / gap, 3),
        "best_speed_median_mps": float(np.median(best)),
        "policy_speed_median_mps": round(float(np.median(policy_speeds)), 3),
    }


class CountingPilot(ModelPilot):
    """ModelPilot that keeps the speed of every command it sends."""

    def reset(self) -> None:
        super().reset()
        self.speeds: list[float] = []

    def act(self, obs, info):
        action = super().act(obs, info)
        self.speeds.append(action_to_controls(action)[0])
        return action


def driving_measure(pilot: CountingPilot, depth: int, max_steps: int) -> dict:
    env = HistoryWrapper(CrashLearnEnv(max_episode_steps=max_steps), depth)
    races = []
    try:
        for race in campaign(list(train_tracks()), ["nominal"], (0,)):
            record = run_race(env, pilot, race)
            races.append(
                {
                    "map": race.map,
                    "status": record["status"],
                    "progress_laps": record["progress_laps"],
                    "distance_m": record["distance_m"],
                    "speed_command_median_mps": round(float(np.median(pilot.speeds)), 3),
                }
            )
    finally:
        env.close()
    return {
        "max_steps": max_steps,
        "races": races,
        "progress_laps_mean": round(float(np.mean([r["progress_laps"] for r in races])), 4),
        "distance_m_mean": round(float(np.mean([r["distance_m"] for r in races])), 2),
        "dnf": sum(r["status"] == "DNF" for r in races),
        "finished": sum(r["status"] == "FINISHED" for r in races),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        action="append",
        dest="checkpoints",
        help="file name under checkpoints/ or model.zip; default: every recorded checkpoint",
    )
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--states-per-track", type=int, default=70)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists; preserve prior results")
    manifest = json.loads((args.run_dir / "manifest.json").read_text())
    if run_algorithm(manifest) != "sac":
        parser.error("the critic probe reads SAC runs only")
    recorded = manifest.get("checkpoints", {}) | {"model.zip": manifest.get("model_sha256")}
    names = (
        [n if n == "model.zip" else f"checkpoints/{n}" for n in args.checkpoints]
        if args.checkpoints
        else sorted(
            (n for n in recorded if n.startswith("checkpoints/")),
            key=lambda n: int(n.rsplit("_", 2)[-2]),
        )
    )
    for name in names:
        path = args.run_dir / name
        if recorded.get(name) is None or not path.is_file() or sha256(path) != recorded[name]:
            parser.error(f"{name} is not a checkpoint recorded by this run")

    depth = manifest["history_depth"]
    config = manifest["config"]
    repeat = run_action_repeat(manifest)
    states = probe_states(depth, config["max_speed"], args.states_per_track, every=3)
    results = []
    for name in names:
        pilot = CountingPilot(args.run_dir / name, "sac", repeat)
        record = {
            "checkpoint": name,
            "checkpoint_sha256": recorded[name],
            "decisions": pilot.model.num_timesteps,
            "simulator_steps_approx": pilot.model.num_timesteps * repeat,
            "critic": critic_measure(pilot.model, states, config["max_speed"]),
            "driving": driving_measure(pilot, depth, args.max_steps),
        }
        results.append(record)
        critic, driving = record["critic"], record["driving"]
        print(
            f"{name}: {record['simulator_steps_approx']} steps | "
            f"(Q5-Q2)/gap {critic['fast_minus_slow_over_gap']} "
            f"best {critic['best_speed_median_mps']} m/s | "
            f"train progress {driving['progress_laps_mean']} laps, "
            f"{driving['distance_m_mean']} m, DNF {driving['dnf']}/15",
            flush=True,
        )
        args.output.write_text(
            json.dumps(
                {
                    **provenance(),
                    "run_id": manifest["run_id"],
                    "action_repeat": repeat,
                    "config": config,
                    "results": results,
                },
                indent=2,
            )
            + "\n"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
