"""Control races of the scripted diagnostic driver on training tracks.

Writes one JSON record per car (with provenance) and prints a summary. DNF and timeouts are
results too: exit code 0 whenever the races ran, 2 on invalid arguments.
Validation and sealed test tracks are refused (docs/tracks.md).
"""

import argparse
import dataclasses
import datetime
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import TypedDict

import numpy as np

from crashlearn import SIM_DIR, add_simulator_to_path, tracks
from crashlearn.scripted_driver import DriverConfig, ScriptedDriver

DEFAULT_MAPS = ["IMS", "BrandsHatch", "Austin", "MexicoCity", "Budapest"]
DECISION_DT = 0.05  # s, 20 Hz
SIM_REQUIRED_LAPS = 3  # env_simulation freezes a car as FINISHED at 3 laps
ROOT = Path(__file__).resolve().parents[1]


class EndState(TypedDict):
    step: int
    lap_count: int
    agent_status: int
    lap_times: list[float]


class CarMetrics(TypedDict):
    wall: int
    vehicle: int
    decisions: int
    distance: float
    progress: float
    end: EndState | None


def git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def duration(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value < DECISION_DT:
        raise argparse.ArgumentTypeError(f"must be finite and >= {DECISION_DT} s, got {text!r}")
    return value


def provenance(args: argparse.Namespace, config: DriverConfig) -> dict:
    sim_file = SIM_DIR / "env_simulation.py"
    setup = (SIM_DIR / "setup.py").read_text()
    version = re.search(r"version=['\"]([^'\"]+)", setup)
    if version is None:
        raise ValueError("could not read the vendored f110_gym version")
    status = git("status", "--porcelain", "--untracked-files=no")  # untracked files ignored
    return {
        "commit": git("rev-parse", "HEAD"),
        "dirty": None if status == "unknown" else bool(status),
        "sim_sha256": hashlib.sha256(sim_file.read_bytes()).hexdigest(),
        "f110_gym_version": version.group(1),
        "seed": args.seed,
        "cars": args.cars,
        "laps": args.laps,
        "max_time_s": args.max_time,
        "driver_config": dataclasses.asdict(config),
        "created_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
    }


def end_state(sim, i: int, info: dict) -> EndState:
    return {
        "step": info["step_count"],
        "lap_count": sim.get_obs(i)["lap_count"],
        "agent_status": info["agent_status"][i],
        "lap_times": list(info["lap_times"][i]),
    }


def run_race(sim, name: str, args: argparse.Namespace, config: DriverConfig) -> list[dict]:
    sim.set_map(name)
    # an explicit seed rebuilds the simulator and re-arms both RNGs (wrapper noise and engine)
    sim.reset(num_cars=args.cars, seed=args.seed)

    drivers = [ScriptedDriver(config) for _ in range(args.cars)]
    cars: list[CarMetrics] = [
        {"wall": 0, "vehicle": 0, "decisions": 0, "distance": 0.0, "progress": 0.0, "end": None}
        for _ in range(args.cars)
    ]
    trajectory = hashlib.sha256()
    frictions = set()
    info = sim.get_step_info()
    for _ in range(round(args.max_time / DECISION_DT)):
        # the simulator only freezes a car after 3 laps: with --laps 1 or 2, a car that is
        # done keeps driving, so that it does not stop past the line in front of the others,
        # but its metrics stay those of its arrival
        on_track = [i for i in range(args.cars) if info["agent_status"][i] == 1]
        running = [i for i in on_track if cars[i]["end"] is None]
        if not running:
            break
        for i in range(args.cars):
            if i not in on_track:
                sim.apply_action(i, 0.0, 0.0)
                continue
            obs = sim.get_obs(i)
            if i in running:
                cars[i]["distance"] += abs(obs["velocity"]) * DECISION_DT
            speed, steer = drivers[i].predict(obs, info)
            trajectory.update(np.array([i, speed, steer, obs["progress"]]).tobytes())
            sim.apply_action(i, speed, steer)
        sim.simulation_step()
        info = sim.get_step_info()
        frictions.add(info["friction_current"])
        for i in running:
            car = cars[i]
            car["decisions"] += 1
            car["wall"] += info["collisions"]["wall"][i]
            car["vehicle"] += info["collisions"]["vehicle"][i]
            # signed and wrap-corrected: lap_count + progress would credit almost a lap
            # to a car reversing across the line
            car["progress"] += info["progress_delta"][i]
            if sim.get_obs(i)["lap_count"] >= args.laps or info["agent_status"][i] != 1:
                car["end"] = end_state(sim, i, info)

    records = []
    for i, car in enumerate(cars):
        # read at the arrival: with --laps 1 or 2 the car went on driving after it
        end = car["end"] or end_state(sim, i, info)
        laps_done = min(end["lap_count"], args.laps)
        if laps_done >= args.laps:
            status = "FINISHED"
        elif end["agent_status"] == 0:
            status = "DNF"
        else:
            status = "TIMEOUT"
        lap_times = end["lap_times"][: args.laps]
        records.append(
            {
                "map": name,
                "car": i,
                "status": status,
                "laps_completed": laps_done,
                "progress_laps": round(car["progress"], 4),
                "lap_times_s": lap_times,
                "total_time_s": round(sum(lap_times), 2) if status == "FINISHED" else None,
                "decisions": car["decisions"],
                "wall_collision_steps": car["wall"],
                "vehicle_collision_steps": car["vehicle"],
                "distance_m": round(car["distance"], 2),
                "dnf_step": end["step"] if status == "DNF" else None,
                "friction_seen": sorted(frictions),
                "race_trajectory_sha256": trajectory.hexdigest(),
            }
        )
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--map",
        action="append",
        dest="maps",
        help=f"training track, repeatable (default: {' '.join(DEFAULT_MAPS)})",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="seed for the LiDAR noise and the engine (default 0)"
    )
    parser.add_argument(
        "--laps",
        type=int,
        default=SIM_REQUIRED_LAPS,
        choices=range(1, SIM_REQUIRED_LAPS + 1),
        help="laps per race; internal evaluations use 3 (default 3)",
    )
    parser.add_argument("--cars", type=int, default=1, choices=range(1, 5), help="1 to 4 cars")
    parser.add_argument(
        "--max-time", type=duration, default=600.0, help="simulated seconds before TIMEOUT"
    )
    parser.add_argument("--output", type=Path, default=Path("runs/control_race.json"))
    args = parser.parse_args()
    args.maps = args.maps or DEFAULT_MAPS

    train = tracks.train_tracks()
    for name in args.maps:
        if name not in train:
            parser.error(f"{name!r} is not a canonical training track: {', '.join(train)}")
    existed = args.output.exists()
    try:  # fail now, not after an hour of racing; "a" keeps an existing file intact
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.open("a").close()
    except OSError as e:
        parser.error(f"cannot write --output {args.output}: {e}")
    if not existed:
        args.output.unlink()  # probe only: a crash before the first race leaves no empty JSON

    add_simulator_to_path()
    import env_simulation as sim

    config = DriverConfig()
    prov = provenance(args, config)
    records = []
    try:
        for name in args.maps:
            records += [{**prov, **r} for r in run_race(sim, name, args, config)]
            # rewritten after every race: a crash mid-campaign keeps the finished races
            args.output.write_text(json.dumps(records, indent=2) + "\n")
    finally:
        sim.close()

    print(f"commit {prov['commit'][:12]}{' (dirty)' if prov['dirty'] else ''}  seed {args.seed}")
    print(f"driver v{config.version}  sim {prov['sim_sha256'][:12]}  laps {args.laps}\n")
    print(
        f"{'map':<12} {'car':>3} {'status':<8} {'laps':>4} {'progress':>8} {'total_s':>8} "
        f"{'wall':>5} {'veh':>4} {'dist_m':>8}  lap_times_s"
    )
    for r in records:
        total = f"{r['total_time_s']:.2f}" if r["total_time_s"] is not None else "-"
        print(
            f"{r['map']:<12} {r['car']:>3} {r['status']:<8} {r['laps_completed']:>4} "
            f"{r['progress_laps']:>8.4f} {total:>8} {r['wall_collision_steps']:>5} "
            f"{r['vehicle_collision_steps']:>4} {r['distance_m']:>8.1f}  {r['lap_times_s']}"
        )
    print(f"\nwrote {len(records)} records to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
