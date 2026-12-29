"""Train a PPO or SAC driver with a persistent manifest, checkpoints, CSV and optional W&B.

Depth 1 is the reactive baseline; depth 4 has memory. `--algo sac` trains driver3 (E-24) on
the same environment, history and run records as PPO. Resume into the original output
folder with a larger target budget. Each attempt keeps its own logs. Environment RNG and
partial rollouts are not restored, nor is the SAC replay buffer, so a resumed run is not an
exact replay.
"""

import argparse
import signal
import sys
from pathlib import Path
from typing import Any, TypedDict

from crashlearn import map_cache
from crashlearn.env import SPEED_MAX, CrashLearnEnv
from crashlearn.experiments import (
    ALGORITHMS,
    FROZEN_CONFIG,
    Run,
    allow_sb3_saves,
    attach_wandb,
    checkpoint_step,
    initialization_source,
    load_model,
    sha256,
)
from crashlearn.features import FEATURE_SIZE
from crashlearn.history_env import (
    PROGRESS_COLUMNS,
    ActionRepeat,
    FrictionWrapper,
    HistoryWrapper,
    InputMaskWrapper,
)
from crashlearn.tracks import train_tracks
from crashlearn.weather import WeatherConfig


class PPOConfig(TypedDict):
    n_steps: int
    batch_size: int
    n_epochs: int
    learning_rate: float
    gamma: float
    gae_lambda: float
    clip_range: float
    policy_kwargs: dict[str, Any]


PPO_CONFIG: PPOConfig = {
    "n_steps": 2048,
    "batch_size": 512,
    "n_epochs": 10,
    "learning_rate": 3e-4,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "policy_kwargs": {"net_arch": [256, 256], "log_std_init": -1.0},
}

# driver3 (E-24). Off-policy: one gradient step per interaction (`gradient_steps=-1` does as
# many steps as the vectorized step collected). 300 000 transitions of 4 x 126 float32
# inputs hold about 1.2 GB, observations and next observations included.
SAC_CONFIG: dict[str, Any] = {
    "buffer_size": 300_000,
    "batch_size": 256,
    "learning_rate": 3e-4,
    "gamma": 0.99,
    "tau": 0.005,
    "train_freq": 1,
    "gradient_steps": -1,
    "ent_coef": "auto",
    "policy_kwargs": {"net_arch": [256, 256]},
}


def sac_config(args: argparse.Namespace) -> dict[str, Any]:
    """SAC_CONFIG with this run's settings; SB3 `n_steps` is the n-step return."""
    return {
        **SAC_CONFIG,
        "gamma": args.gamma if args.gamma is not None else SAC_CONFIG["gamma"],
        "n_steps": args.n_steps_return,
        "buffer_size": args.buffer_size or SAC_CONFIG["buffer_size"],
        "learning_starts": args.learning_starts,
        "learning_rate": args.learning_rate,
    }


def make_env(depth: int, track: str | None, config: dict):
    def build():
        map_cache.install()
        weather = config["weather"]
        env = HistoryWrapper(
            InputMaskWrapper(
                CrashLearnEnv(
                    maps=track,
                    max_speed=config["max_speed"],
                    random_start=config["random_start"],
                    weather=WeatherConfig(**weather) if weather else None,
                    track_variants=config["track_variants"],
                ),
                progress_blind=config["progress_blind"],
                feature_dropout=config["feature_dropout"],
            ),
            depth,
        )
        if config["action_repeat"] > 1:
            env = ActionRepeat(env, config["action_repeat"])
        return FrictionWrapper(env) if config["friction_feature"] else env

    return build


def copy_policy(source, model) -> None:
    """Copy compatible weights. A model with one input more (friction) gets a zero column,
    so it starts by driving exactly as its source."""
    import torch

    state = source.policy.state_dict()
    target = model.policy.state_dict()
    for name, value in state.items():
        if value.shape != target[name].shape:
            rows, columns = value.shape
            if target[name].shape != (rows, columns + 1):
                raise ValueError("initialization checkpoint has a different observation shape")
            state[name] = torch.cat(
                [value, torch.zeros(rows, 1, dtype=value.dtype, device=value.device)], dim=1
            )
    model.policy.load_state_dict(state)


def build_model(args: argparse.Namespace, env, run: Run):
    from stable_baselines3 import PPO, SAC

    if args.resume:
        return load_model(args.resume, args.algo, env=env, device=args.device)
    if args.algo == "sac":
        model = SAC(
            "MlpPolicy",
            env,
            seed=args.seed,
            device=args.device,
            **sac_config(args),
        )
    else:
        config = {**PPO_CONFIG, "learning_rate": args.learning_rate, "clip_range": args.clip_range}
        model = PPO("MlpPolicy", env, seed=args.seed, device=args.device, **config)
    if args.progress_blind:
        blind_progress(model, args.history_depth)
    if args.initialize_from:
        source = load_model(args.initialize_from, args.algo, device=args.device)
        copy_policy(source, model)
        run.manifest["initialization"] = {
            **args.initialization,
            "checkpoint": str(args.initialize_from),
            "checkpoint_sha256": sha256(args.initialize_from),
            "source_timesteps": source.num_timesteps,
            "optimizer_restored": False,
        }
        if args.progress_blind:
            blind_progress(model, args.history_depth)  # the source may read the progress
        model.set_random_seed(args.seed)
    return model


def progress_columns(depth: int) -> list[int]:
    """The progress inputs of every stacked frame."""
    frame = list(range(FEATURE_SIZE)[PROGRESS_COLUMNS])
    return [k * FEATURE_SIZE + c for k in range(depth) for c in frame]


def blind_progress(model, depth: int) -> None:
    """Zero the first-layer weights of the progress inputs (E-57, `InputMaskWrapper`)."""
    import torch

    with torch.no_grad():
        for network in (
            model.policy.mlp_extractor.policy_net,
            model.policy.mlp_extractor.value_net,
        ):
            network[0].weight[:, progress_columns(depth)] = 0


def train(args: argparse.Namespace, run: Run) -> None:
    with run.attempt(
        budget_timesteps=args.timesteps,
        resumed_from=args.resume,
        device=args.device,
        torch_threads=args.torch_threads,
    ) as cleanups:
        import torch
        from stable_baselines3.common.callbacks import CheckpointCallback
        from stable_baselines3.common.logger import configure
        from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

        allow_sb3_saves()
        torch.set_num_threads(args.torch_threads)
        maps = train_tracks()
        builds = [
            make_env(
                args.history_depth,
                maps[i % len(maps)] if args.fixed_map_workers else None,
                # a resumed run older than a setting trains with its recorded default
                FROZEN_CONFIG | run.manifest["config"],
            )
            for i in range(args.n_envs)
        ]
        env = VecMonitor(SubprocVecEnv(builds))
        cleanups.callback(env.close)
        model = build_model(args, env, run)
        logger = configure(str(run.log_dir), ["stdout", "csv"])
        cleanups.callback(logger.close)
        writer = None
        if args.wandb:
            writer = attach_wandb(
                logger,
                run,
                project=args.wandb_project,
                entity=args.wandb_entity,
                group=args.wandb_group,
                mode=args.wandb_mode,
            )
        model.set_logger(logger)
        run.attach(model)

        class TrackedCheckpoint(CheckpointCallback):
            def _on_step(self):
                result = super()._on_step()
                if self.n_calls % self.save_freq == 0:
                    path = Path(self._checkpoint_path(extension="zip"))
                    run.record_checkpoint(path)
                    if writer is not None:
                        writer.checkpoint(path)
                return result

        checkpoints = TrackedCheckpoint(
            save_freq=max(args.checkpoint_every // args.n_envs, 1),
            save_path=str(run.directory / "checkpoints"),
            name_prefix=f"{args.algo}_attempt{run.number:03d}",
        )
        model.learn(
            total_timesteps=args.timesteps - model.num_timesteps,
            callback=checkpoints,
            reset_num_timesteps=False,
        )
        final = run.complete()
        if writer is not None:
            writer.checkpoint(final)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", choices=ALGORITHMS, default="ppo")
    parser.add_argument(
        "--learning-starts",
        type=int,
        default=10_000,
        help="SAC: interactions collected before the first gradient step",
    )
    parser.add_argument(
        "--action-repeat",
        type=int,
        default=1,
        help="SAC: hold each decision for this many 20 Hz steps; --timesteps and "
        "--checkpoint-every then count decisions",
    )
    parser.add_argument(
        "--n-steps-return", type=int, default=1, help="SAC: n-step return of the critic"
    )
    parser.add_argument("--gamma", type=float, help="SAC: discount per decision (default 0.99)")
    parser.add_argument(
        "--buffer-size", type=int, help="SAC: replay buffer, in decisions (default 300 000)"
    )
    parser.add_argument("--history-depth", type=int, required=True, choices=(1, 4))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--timesteps", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument(
        "--fixed-map-workers",
        action="store_true",
        help="one training track per worker; n-envs must be a multiple of 15. Without it, "
        "the two-map geometry cache of each worker rarely hits",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint-every", type=int, default=100_000)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--resume", type=Path, help="checkpoint in the original run")
    source.add_argument(
        "--initialize-from",
        type=Path,
        help="start a new run from compatible policy weights, with a fresh optimizer",
    )
    parser.add_argument("--max-speed", type=float, default=SPEED_MAX)
    parser.add_argument(
        "--random-start", action="store_true", help="randomize solo training starts"
    )
    parser.add_argument(
        "--weather", action="store_true", help="tournament weather that changes in the race"
    )
    parser.add_argument(
        "--nominal-share", type=float, default=0.25, help="with --weather: nominal episodes"
    )
    parser.add_argument(
        "--track-variants",
        type=float,
        default=0.0,
        help="E-60: share of episodes on a modified train track, in [0, 1]",
    )
    parser.add_argument(
        "--progress-blind",
        action="store_true",
        help="E-57: train without the lap progress inputs (zero inputs and weights)",
    )
    parser.add_argument(
        "--feature-dropout",
        type=float,
        default=0.0,
        help="E-57: probability of zeroing each ego feature at every decision, in [0, 1)",
    )
    parser.add_argument(
        "--friction-feature",
        action="store_true",
        help="E-23 measurement: append friction_current to the observation (not exportable)",
    )
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-mode", choices=("online", "offline"), default="offline")
    parser.add_argument("--wandb-project", default="crashlearn")
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-group")
    # PBT (E-52) mutates these two; frozen on --resume, like the other training settings
    parser.add_argument("--learning-rate", type=float, default=PPO_CONFIG["learning_rate"])
    parser.add_argument("--clip-range", type=float, default=PPO_CONFIG["clip_range"])
    args = parser.parse_args()
    if min(args.timesteps, args.n_envs, args.checkpoint_every, args.torch_threads) < 1:
        parser.error("budgets, environment count and thread count must be positive")
    if args.resume and not args.resume.is_file():
        parser.error(f"no checkpoint at {args.resume}")
    if args.initialize_from and not args.initialize_from.is_file():
        parser.error(f"no checkpoint at {args.initialize_from}")
    if not 0 < args.max_speed <= SPEED_MAX:
        parser.error(f"--max-speed must be in (0, {SPEED_MAX}]")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")
    if not 0 < args.clip_range <= 1:
        parser.error("--clip-range must be in (0, 1]")
    if not 0 <= args.feature_dropout < 1:
        parser.error("--feature-dropout must be in [0, 1)")
    if not 0 <= args.track_variants <= 1:
        parser.error("--track-variants must be in [0, 1]")
    if not 0 <= args.nominal_share <= 1:
        parser.error("--nominal-share must be in [0, 1]")
    if args.fixed_map_workers and args.n_envs % len(train_tracks()):
        parser.error("--fixed-map-workers needs n-envs to be a multiple of training track count")
    if args.learning_starts < 0:
        parser.error("--learning-starts must be non-negative")
    if args.algo == "sac" and args.friction_feature:
        # copy_policy widens the first layer by one input column; a SAC critic also reads
        # the action after the observation, so that column would land in the wrong place
        parser.error("--friction-feature is a PPO measurement (E-23), not available with SAC")
    if args.algo == "sac" and args.progress_blind:
        # blind_progress zeroes the first layer of PPO's policy and value networks only
        parser.error("--progress-blind is a PPO recipe (E-57), not available with SAC")
    if args.algo != "sac" and (
        args.action_repeat != 1
        or args.n_steps_return != 1
        or args.gamma is not None
        or args.buffer_size is not None
    ):
        parser.error(
            "--action-repeat, --n-steps-return, --gamma and --buffer-size are SAC settings (E-24)"
        )
    if args.buffer_size is not None and args.buffer_size < 1:
        parser.error("--buffer-size must be positive")
    if args.action_repeat < 1 or args.n_steps_return < 1:
        parser.error("--action-repeat and --n-steps-return must be positive")
    if args.gamma is not None and not 0 < args.gamma < 1:
        parser.error("--gamma must be in (0, 1)")
    if args.algo == "sac" and args.clip_range != PPO_CONFIG["clip_range"]:
        parser.error("--clip-range is a PPO setting (E-52), SAC has no clipping")
    algo_config = sac_config(args) if args.algo == "sac" else PPO_CONFIG
    config = {
        "algo": args.algo,
        **algo_config,
        "n_envs": args.n_envs,
        "learning_rate": args.learning_rate,
        # SAC has no clip range: its manifests leave it out (FROZEN_CONFIG default on resume)
        **({"clip_range": args.clip_range} if args.algo == "ppo" else {}),
        "device": args.device,
        "fixed_map_workers": args.fixed_map_workers,
        "max_speed": args.max_speed,
        "random_start": args.random_start,
        "weather": WeatherConfig(nominal_share=args.nominal_share).to_dict()
        if args.weather
        else None,
        "friction_feature": args.friction_feature,
        "track_variants": args.track_variants,
        "progress_blind": args.progress_blind,
        "feature_dropout": args.feature_dropout,
        "action_repeat": args.action_repeat,
    }
    try:
        args.initialization = (
            initialization_source(args.initialize_from, args.history_depth, args.algo)
            if args.initialize_from
            else None
        )
        run = Run.open(
            args.output_dir,
            history_depth=args.history_depth,
            seed=args.seed,
            config=config,
            resume=args.resume,
        )
        # checked before the attempt, so a refused resume leaves a completed run usable
        if args.resume and args.timesteps <= checkpoint_step(args.resume):
            raise ValueError("target --timesteps must exceed the checkpoint step")
    except ValueError as error:
        parser.error(str(error))

    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}; resume from the last periodic checkpoint")

    signal.signal(signal.SIGTERM, interrupt)
    train(args, run)
    print(f"{run.manifest['driver']} seed {args.seed}: {run.manifest['steps_per_s']} steps/s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
