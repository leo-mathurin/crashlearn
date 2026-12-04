"""Population-Based Training (PBT) for Crash & Learn PPO agents."""

import argparse
import csv
import json
import math
import random
import subprocess
import sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from statistics import mean
from typing import Any

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

INITIAL_POPULATION = [
    {"learning_rate": 1e-4, "clip_range": 0.10},
    {"learning_rate": 3e-4, "clip_range": 0.20},
    {"learning_rate": 6e-4, "clip_range": 0.25},
    {"learning_rate": 1e-3, "clip_range": 0.30},
]

POPULATION_SIZE = len(INITIAL_POPULATION)

LR_BOUNDS = (1e-5, 1e-3)
CLIP_BOUNDS = (0.05, 0.30)

PERTURBATION_FACTORS = (0.8, 1.2)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = PROJECT_ROOT / "scripts" / "train_ppo.py"
EVALUATE_SCRIPT = PROJECT_ROOT / "scripts" / "evaluate_drivers.py"


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------


def clamp(value: float, bounds: tuple[float, float]) -> float:
    """Keep a value inside its allowed range."""
    return max(bounds[0], min(bounds[1], value))


def perturb(value: float, rng: random.Random) -> float:
    """Randomly increase or decrease a hyperparameter."""
    return value * rng.choice(PERTURBATION_FACTORS)


def save_json(path: Path, data: Any) -> None:
    """Save data as formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------
# Population
# ---------------------------------------------------------------------


def create_population() -> list[dict]:
    """Create the initial population of PPO agents."""
    return [
        {
            "id": i,
            **config,
            "parent": None,
            "checkpoint": None,
        }
        for i, config in enumerate(INITIAL_POPULATION)
    ]


# ---------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------


def build_training_command(
    agent: dict,
    generation: int,
    args: argparse.Namespace,
    root: Path,
) -> list[str]:
    """Build the command used to train one PPO agent."""

    output_dir = root / f"generation_{generation}" / f"agent_{agent['id']}"

    output_dir.mkdir(parents=True, exist_ok=True)

    seed = args.seed + generation * POPULATION_SIZE + agent["id"]

    command = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--history-depth",
        str(args.history_depth),
        "--seed",
        str(seed),
        "--timesteps",
        str(args.timesteps),
        "--output-dir",
        str(output_dir),
        "--n-envs",
        str(args.n_envs),
        "--torch-threads",
        str(args.torch_threads),
        "--device",
        args.device,
        "--learning-rate",
        str(agent["learning_rate"]),
        "--clip-range",
        str(agent["clip_range"]),
    ]

    if agent["checkpoint"] is not None:
        command.extend(
            [
                "--initialize-from",
                str(agent["checkpoint"]),
            ]
        )

    agent["output_dir"] = output_dir
    agent["seed"] = seed

    return command


def train_population(
    population: list[dict],
    generation: int,
    args: argparse.Namespace,
    root: Path,
) -> None:
    """Train all agents concurrently using subprocesses."""

    processes = []

    print(f"\n[PBT] Launching {len(population)} agents concurrently")

    # Launch every training process without waiting.
    try:
        for agent in population:
            command = build_training_command(
                agent,
                generation,
                args,
                root,
            )

            print(
                f"[PBT] Generation {generation} | "
                f"Agent {agent['id']} | "
                f"LR={agent['learning_rate']:.6g} | "
                f"Clip={agent['clip_range']:.3f}"
            )

            process = subprocess.Popen(
                command,
                cwd=PROJECT_ROOT,
            )

            processes.append((agent, process))

    except Exception:
        # Stop already launched processes if launching fails.
        for _, process in processes:
            if process.poll() is None:
                process.terminate()

        for _, process in processes:
            process.wait()

        raise

    # Wait for every process and collect failures.
    failures = []

    for agent, process in processes:
        return_code = process.wait()

        checkpoint = agent["output_dir"] / "model.zip"

        if return_code != 0:
            failures.append((agent["id"], f"exit code {return_code}"))
            continue

        if not checkpoint.is_file():
            failures.append((agent["id"], "missing model.zip"))
            continue

        agent["checkpoint"] = checkpoint

        print(f"[PBT] Agent {agent['id']} training completed.")

    if failures:
        raise RuntimeError(f"Training failures: {failures}")


# ---------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------


def get_nested_value(data: Any, path: str) -> Any:
    """Read a dotted JSON path, e.g. summary.mean_score."""

    value = data

    for key in path.split("."):
        if isinstance(value, dict):
            value = value[key]

        elif isinstance(value, list):
            value = [item[key] for item in value]

        else:
            raise ValueError(f"Cannot access {key!r} in score path")

    return value


def extract_score(data: Any, score_path: str) -> float | int | Decimal | Fraction:
    """Extract and aggregate evaluation scores."""

    # Explicit score path provided by the user.
    if score_path != "auto":
        values = get_nested_value(data, score_path)

        if not isinstance(values, list):
            values = [values]

        scores = [float(v) for v in values]

        if not scores:
            raise ValueError("No evaluation scores found")

        return mean(scores)

    # Locate individual race results.
    if isinstance(data, dict):
        results = data.get("results", [data])
    elif isinstance(data, list):
        results = data
    else:
        raise ValueError("Unexpected evaluation JSON structure")

    if not results:
        raise ValueError("Evaluation contains no race results")

    # Extract total reward from every race.
    scores = []

    for result in results:
        if not isinstance(result, dict):
            continue

        reward = result.get("total_reward")

        if isinstance(reward, (int, float)):
            if math.isfinite(reward):
                scores.append(float(reward))

    if not scores:
        raise ValueError("No valid total_reward found in evaluation results")

    average_score = mean(scores)

    print(
        f"[PBT] Evaluation summary: "
        f"{len(scores)}/{len(results)} races | "
        f"Mean reward: {average_score:.4f}"
    )

    return average_score


def evaluate_agent(
    agent: dict,
    generation: int,
    args: argparse.Namespace,
    root: Path,
) -> float | int | Decimal | Fraction:
    """Evaluate one trained PPO agent."""

    output_file = root / f"generation_{generation}" / f"agent_{agent['id']}_evaluation.json"

    output_file.parent.mkdir(parents=True, exist_ok=True)

    command = [
        sys.executable,
        str(EVALUATE_SCRIPT),
        "--run-dir",
        str(agent["output_dir"]),
        "--output",
        str(output_file),
    ]

    print(f"[PBT] Evaluating generation {generation}, agent {agent['id']}")

    subprocess.run(
        command,
        check=True,
        cwd=PROJECT_ROOT,
    )

    if not output_file.is_file():
        raise FileNotFoundError(output_file)

    data = json.loads(output_file.read_text(encoding="utf-8"))

    score = extract_score(data, args.score_path)

    agent["score"] = score

    print(f"[PBT] Agent {agent['id']} score: {score:.4f}")

    return score


def evaluate_population(
    population: list[dict],
    generation: int,
    args: argparse.Namespace,
    root: Path,
) -> None:
    """Evaluate every agent in the population."""

    for agent in population:
        evaluate_agent(
            agent,
            generation,
            args,
            root,
        )


# ---------------------------------------------------------------------
# Exploitation and exploration
# ---------------------------------------------------------------------


def select_parents(
    population: list[dict],
    elite_count: int,
) -> list[dict]:
    """Return the best performing agents."""

    ranked = sorted(
        population,
        key=lambda agent: agent["score"],
        reverse=True,
    )

    return ranked[:elite_count]


def exploit_and_explore(
    population: list[dict],
    elite_count: int,
    rng: random.Random,
) -> list[dict]:
    """
    Exploit:
        Keep the best agents and copy their checkpoints.

    Explore:
        Create descendants with perturbed hyperparameters.
    """

    ranked = sorted(
        population,
        key=lambda agent: agent["score"],
        reverse=True,
    )

    elites = ranked[:elite_count]
    weaker_agents = ranked[elite_count:]

    new_population = []

    # Keep the best agents.
    for agent in elites:
        new_population.append(
            {
                "id": agent["id"],
                "learning_rate": agent["learning_rate"],
                "clip_range": agent["clip_range"],
                "checkpoint": agent["checkpoint"],
                "parent": agent["id"],
            }
        )

    # Replace weaker agents with descendants.
    for agent in weaker_agents:
        parent = rng.choice(elites)

        new_lr = clamp(
            perturb(parent["learning_rate"], rng),
            LR_BOUNDS,
        )

        new_clip = clamp(
            perturb(parent["clip_range"], rng),
            CLIP_BOUNDS,
        )

        new_population.append(
            {
                "id": agent["id"],
                "learning_rate": new_lr,
                "clip_range": new_clip,
                "checkpoint": parent["checkpoint"],
                "parent": parent["id"],
            }
        )

        print(
            f"[PBT] Agent {agent['id']} copies agent "
            f"{parent['id']} | "
            f"LR={new_lr:.6g} | "
            f"Clip={new_clip:.3f}"
        )

    return sorted(
        new_population,
        key=lambda agent: agent["id"],
    )


# ---------------------------------------------------------------------
# History
# ---------------------------------------------------------------------


def save_history(
    population: list[dict],
    generation: int,
    root: Path,
) -> None:
    """Append generation results to a CSV file."""

    history_file = root / "history.csv"
    history_file.parent.mkdir(parents=True, exist_ok=True)

    columns = [
        "generation",
        "agent",
        "parent",
        "seed",
        "learning_rate",
        "clip_range",
        "score",
        "checkpoint",
    ]

    file_exists = history_file.exists()

    with history_file.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=columns,
        )

        if not file_exists:
            writer.writeheader()

        for agent in population:
            writer.writerow(
                {
                    "generation": generation,
                    "agent": agent["id"],
                    "parent": agent.get("parent"),
                    "seed": agent.get("seed"),
                    "learning_rate": agent["learning_rate"],
                    "clip_range": agent["clip_range"],
                    "score": agent["score"],
                    "checkpoint": str(agent["checkpoint"]),
                }
            )


# ---------------------------------------------------------------------
# Main PBT loop
# ---------------------------------------------------------------------


def run_pbt(args: argparse.Namespace) -> None:
    """Execute the complete Population-Based Training algorithm."""

    if args.generations < 1:
        raise ValueError("The number of generations must be >= 1.")

    root = args.output_dir

    if not root.is_absolute():
        root = PROJECT_ROOT / root

    root.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)

    population = create_population()
    if not population:
        raise RuntimeError("PBT population is empty.")

    best_agent = None

    for generation in range(args.generations):
        print("\n" + "=" * 60)
        print(f" PBT GENERATION {generation}")
        print("=" * 60)

        # 1. Train the population.
        train_population(population, generation, args, root)

        # 2. Evaluate the population.
        evaluate_population(population, generation, args, root)

        # 3. Check evaluation results.
        valid_agents = [
            agent
            for agent in population
            if isinstance(agent.get("score"), (int, float)) and math.isfinite(agent["score"])
        ]

        if not valid_agents:
            raise RuntimeError(
                f"No valid agent score in generation {generation}. "
                "Check evaluate_population() and extract_score()."
            )

        print("[PBT] Agent scores:")
        for agent in population:
            print(f"  Agent {agent['id']}: {agent.get('score', 'MISSING')}")

        # 4. Save generation results.
        save_history(population, generation, root)

        # 5. Find the generation's best agent.
        generation_best = max(
            valid_agents,
            key=lambda agent: agent["score"],
        )

        # 6. Update global best.
        if best_agent is None or generation_best["score"] > best_agent["score"]:
            best_agent = {
                **generation_best,
                "generation": generation,
            }

        print(
            f"\n[PBT] Best generation agent: "
            f"{generation_best['id']} "
            f"(score={generation_best['score']:.4f})"
        )

        print(f"[PBT] Global best score: {best_agent['score']:.4f}")

        # 7. Stop after the last generation.
        if generation == args.generations - 1:
            break

        # 8. Exploit and explore.
        population = exploit_and_explore(
            population,
            args.elite_count,
            rng,
        )

    # 9. Save global best.
    if best_agent is None:
        raise RuntimeError("PBT finished without a best agent.")

    save_json(
        root / "best_agent.json",
        {
            "agent": best_agent["id"],
            "generation": best_agent["generation"],
            "score": best_agent["score"],
            "learning_rate": best_agent["learning_rate"],
            "clip_range": best_agent["clip_range"],
            "run_dir": str(best_agent["output_dir"]),
            "checkpoint": str(best_agent["checkpoint"]),
        },
    )

    print("\n" + "=" * 60)
    print("[PBT] TRAINING COMPLETED")
    print(f"[PBT] Best score: {best_agent['score']:.4f}")
    print(f"[PBT] Best model: {best_agent['checkpoint']}")
    print("=" * 60)


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------


def main() -> None:

    parser = argparse.ArgumentParser(description="Population-Based Training for Crash & Learn")

    parser.add_argument("--generations", type=int, default=5)
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--history-depth", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--n-envs", type=int, default=2)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--device", default="cpu")

    parser.add_argument("--elite-count", type=int, default=2)

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/pbt"),
    )

    parser.add_argument(
        "--score-path",
        type=str,
        default="auto",
        help="Dotted path to the scalar evaluation score in JSON",
    )

    args = parser.parse_args()

    if args.generations < 1:
        parser.error("--generations must be positive")

    if args.timesteps < 1:
        parser.error("--timesteps must be positive")

    if args.n_envs < 1:
        parser.error("--n-envs must be positive")

    if args.torch_threads < 1:
        parser.error("--torch-threads must be positive")

    if not 1 <= args.elite_count < POPULATION_SIZE:
        parser.error(f"--elite-count must be between 1 and {POPULATION_SIZE - 1}")

    if args.device not in ("cpu", "cuda", "auto"):
        parser.error("--device must be cpu, cuda or auto")

    if not TRAIN_SCRIPT.is_file():
        parser.error(f"Training script not found: {TRAIN_SCRIPT}")

    if not EVALUATE_SCRIPT.is_file():
        parser.error(f"Evaluation script not found: {EVALUATE_SCRIPT}")

    run_pbt(args)


if __name__ == "__main__":
    main()
