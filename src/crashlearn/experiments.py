"""Training run records: provenance, manifests, attempts and optional W&B logging.

Local files remain authoritative. A run folder holds `manifest.json`, `model.zip`, the
periodic checkpoints and one log folder per attempt; failures are kept, never replaced.
"""

import datetime
import hashlib
import importlib.metadata
import json
import numbers
import os
import platform
import subprocess
import sys
import time
import traceback
import uuid
import zipfile
from contextlib import ExitStack, contextmanager
from pathlib import Path

from crashlearn import SIM_DIR
from crashlearn.reward import RewardConfig

ROOT = Path(__file__).resolve().parents[2]
PREPROCESSING_KEYS = ("features_sha256", "history_sha256")
# What a resumed attempt must share with the run it continues.
FROZEN_ON_RESUME = (
    "history_depth",
    "train_seed",
    "sim_sha256",
    *PREPROCESSING_KEYS,
    "reward_sha256",
)
# Stable-Baselines3 algorithms a run can train (E-24: SAC for driver3).
ALGORITHMS = ("ppo", "sac")
# Frozen training settings, with their value in manifests written before the key existed.
FROZEN_CONFIG = {
    "algo": "ppo",
    "n_envs": None,
    "fixed_map_workers": False,
    "max_speed": 10.0,
    "random_start": False,
    "weather": None,
    "friction_feature": False,
    "track_variants": 0.0,
    "progress_blind": False,
    "feature_dropout": 0.0,
    "action_repeat": 1,
    # mutated by PBT (E-52); PPO.load keeps the saved value, so a resume may not change it
    "learning_rate": 3e-4,
    "clip_range": 0.2,
}


def now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _commit() -> str:
    # the training image has no git: the station passes the commit through the environment
    return os.environ.get("GIT_COMMIT") or _git("rev-parse", "HEAD")


def _dirty() -> bool | None:
    """Whether tracked files differ from the commit; None when nobody can tell.

    The training image has no git: the station passes GIT_DIRTY (true or false) with
    GIT_COMMIT.
    """
    declared = os.environ.get("GIT_DIRTY", "").strip().lower()
    if declared in ("true", "false"):
        return declared == "true"
    status = _git("status", "--porcelain", "--untracked-files=no")
    return None if status == "unknown" else bool(status)


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def provenance() -> dict:
    """The code and simulator a result depends on. Preprocessing hashes gate every reload."""
    package = Path(__file__).parent
    return {
        "commit": _commit(),
        "dirty": _dirty(),
        "sim_sha256": sha256(SIM_DIR / "env_simulation.py"),
        "features_sha256": sha256(package / "features.py"),
        "history_sha256": sha256(package / "history.py"),
        "reward_sha256": sha256(package / "reward.py"),
        "reward_version": RewardConfig().version,
        "created_utc": now(),
    }


def write_json(path: Path, data) -> None:
    """Write through a temporary file: a crash mid-write keeps the previous content."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def write_manifest(path: Path, manifest: dict) -> None:
    write_json(path, manifest)


def require_empty(directory: Path) -> None:
    if directory.exists() and any(directory.iterdir()):
        raise ValueError(f"{directory} is not empty: earlier results are kept, not replaced")


def load_completed_run(run_dir: Path) -> dict:
    """The manifest of a completed run whose model and preprocessing match this code.

    Raises ValueError otherwise: an old model fed with changed features drives blind.
    """
    manifest = json.loads((run_dir / "manifest.json").read_text())
    if manifest["status"] != "completed":
        raise ValueError(f"{run_dir}: run status is {manifest['status']!r}")
    model = run_dir / "model.zip"
    if sha256(model) != manifest["model_sha256"]:
        raise ValueError(f"{model} does not match its manifest")
    current = provenance()
    for key in PREPROCESSING_KEYS:
        if manifest[key] != current[key]:
            raise ValueError(f"{run_dir}: training has a different {key}; use its original sources")
    return manifest


def run_model(run_dir: Path, manifest: dict, checkpoint: str | None = None) -> tuple[Path, str]:
    """The final model of a run, or one of its recorded checkpoints, with its hash (E-24).

    Raises ValueError for a file the manifest does not record: its provenance is unknown.
    """
    if checkpoint is None:
        return run_dir / "model.zip", manifest["model_sha256"]
    name = f"checkpoints/{checkpoint}"
    model = run_dir / name
    recorded = manifest.get("checkpoints", {}).get(name)
    if recorded is None or not model.is_file() or sha256(model) != recorded:
        raise ValueError(f"{name} is not a checkpoint recorded by this run")
    return model, recorded


def run_algorithm(manifest: dict) -> str:
    """The algorithm of a run; manifests written before SAC existed are PPO runs."""
    return manifest.get("config", {}).get("algo", FROZEN_CONFIG["algo"])


def run_action_repeat(manifest: dict) -> int:
    """Simulator steps per decision (E-24); runs older than the setting decide every step."""
    return manifest.get("config", {}).get("action_repeat", FROZEN_CONFIG["action_repeat"])


def load_model(path: Path, algo: str, **kwargs):
    """Load a Stable-Baselines3 checkpoint with the class of the algorithm that saved it."""
    from stable_baselines3 import PPO, SAC

    classes = {"ppo": PPO, "sac": SAC}
    if algo not in classes:
        raise ValueError(f"unknown algorithm {algo!r}, known: {ALGORITHMS}")
    return classes[algo].load(path, **kwargs)


def initialization_source(checkpoint: Path, history_depth: int, algo: str = "ppo") -> dict:
    """The run whose recorded weights start a new run, checked like a reload.

    The checkpoint must be the final model or a periodic checkpoint recorded by the
    manifest of a run folder above it, with the same history depth and preprocessing.
    Raises ValueError otherwise: same input size does not mean same inputs.
    """
    resolved = checkpoint.resolve()
    run_dir = next((d for d in resolved.parents if (d / "manifest.json").is_file()), None)
    if run_dir is None:
        raise ValueError(f"{checkpoint}: no run manifest above it; initialize from a run folder")
    manifest = json.loads((run_dir / "manifest.json").read_text())
    saved = manifest.get("checkpoints", {}) | {"model.zip": manifest.get("model_sha256")}
    name = resolved.relative_to(run_dir).as_posix()
    if saved.get(name) is None or saved[name] != sha256(checkpoint):
        raise ValueError(f"{checkpoint} does not match a checkpoint recorded by {run_dir}")
    if manifest["history_depth"] != history_depth:
        raise ValueError(f"{run_dir}: source history depth is {manifest['history_depth']}")
    if run_algorithm(manifest) != algo:
        raise ValueError(f"{run_dir}: source algorithm is {run_algorithm(manifest)}, not {algo}")
    current = provenance()
    for key in PREPROCESSING_KEYS:
        if manifest[key] != current[key]:
            raise ValueError(f"{run_dir}: source has a different {key}; use its original sources")
    return {"source_run_dir": str(run_dir), "source_run_id": manifest["run_id"]}


def checkpoint_step(path: Path) -> int:
    """The step a Stable-Baselines3 checkpoint reached, read without importing SB3."""
    with zipfile.ZipFile(path) as archive:
        return json.loads(archive.read("data"))["num_timesteps"]


def save_model(model, path: Path) -> str:
    """Save a Stable-Baselines3 model and return its SHA-256."""
    allow_sb3_saves()
    model.save(path)
    return sha256(path)


def allow_sb3_saves() -> None:
    """The simulator ships an empty `gym` namespace, whose version SB3 reads when saving."""
    import gym

    if not hasattr(gym, "__version__"):
        vars(gym)["__version__"] = "vendored-namespace"


class Run:
    """One training run folder and its manifest.

    `Run.open` starts a run or resumes one; `with run.attempt(...)` records how each
    attempt ends (completed, failed, interrupted) and always writes the manifest.
    """

    def __init__(self, directory: Path, manifest: dict):
        self.directory = directory
        self.manifest = manifest
        self.model = None
        self._started = 0.0

    @classmethod
    def open(
        cls, directory: Path, *, history_depth: int, seed: int, config: dict, resume: Path | None
    ) -> "Run":
        """Raises ValueError, before writing anything, if the folder already holds another
        run or if a resume would change what the run trains."""
        current = provenance()
        if resume is None:
            require_empty(directory)
            manifest = {
                **current,
                "run_id": uuid.uuid4().hex,
                "driver": f"{config.get('algo', FROZEN_CONFIG['algo'])}-h{history_depth}",
                "train_seed": seed,
                "history_depth": history_depth,
                "config": config,
                "attempts": [],
                "versions": {
                    name: _version(name)
                    for name in ("numpy", "torch", "stable-baselines3", "gymnasium", "wandb")
                },
                "python": platform.python_version(),
                "host": platform.node(),
                "image_id": os.environ.get("TRAIN_IMAGE_ID"),
            }
        else:
            if not resume.resolve().is_relative_to(directory.resolve()):
                raise ValueError("checkpoint must belong to the original run directory")
            path = directory / "manifest.json"
            if not path.is_file():
                raise ValueError("--resume needs the original run directory and its manifest")
            manifest = json.loads(path.read_text())
            if manifest.get("derivation"):
                raise ValueError(
                    "inference derivations cannot resume; initialize a new training run"
                )
            expected = current | {"history_depth": history_depth, "train_seed": seed}
            frozen = [(k, manifest[k], expected[k]) for k in FROZEN_ON_RESUME] + [
                (k, manifest["config"].get(k, default), config.get(k, default))
                for k, default in FROZEN_CONFIG.items()
            ]
            for key, recorded, requested in frozen:
                if recorded != requested:
                    raise ValueError(f"resume would change {key}; start a separate run")
            saved = manifest.get("checkpoints", {}) | {"model.zip": manifest.get("model_sha256")}
            name = resume.resolve().relative_to(directory.resolve()).as_posix()
            if saved.get(name) != sha256(resume):
                raise ValueError(f"{resume} does not match a checkpoint recorded by this run")
        directory.mkdir(parents=True, exist_ok=True)
        return cls(directory, manifest)

    @property
    def number(self) -> int:
        """Number of the current attempt, from 1."""
        return len(self.manifest["attempts"])

    @property
    def log_dir(self) -> Path:
        return self.directory / "logs" / f"attempt-{self.number:03d}"

    def save(self) -> None:
        write_manifest(self.directory / "manifest.json", self.manifest)

    def record_checkpoint(self, path: Path) -> None:
        """Keep the hash of a periodic checkpoint: only recorded checkpoints can resume."""
        name = path.relative_to(self.directory).as_posix()
        self.manifest.setdefault("checkpoints", {})[name] = sha256(path)
        self.save()

    @contextmanager
    def attempt(self, *, budget_timesteps: int, resumed_from: Path | None, **details):
        """Record one attempt. The block registers its cleanups on the yielded ExitStack.

        An exception marks the attempt failed (interrupted for KeyboardInterrupt). A cleanup
        error also fails it, even after `complete`. The manifest is written in every case.
        """
        record = {
            "started_utc": now(),
            "status": "running",
            "commit": _commit(),
            "resumed_from": str(resumed_from) if resumed_from else None,
            "checkpoint_sha256": sha256(resumed_from) if resumed_from else None,
            "budget_timesteps": budget_timesteps,
            **details,
        }
        self.manifest["attempts"].append(record)
        self.manifest |= {
            "status": "running",
            "budget_timesteps": budget_timesteps,
            "resumed_from": record["resumed_from"],
        }
        record["log_dir"] = str(self.log_dir.relative_to(self.directory))
        self.save()
        self._started = time.perf_counter()
        cleanups = ExitStack()
        try:
            yield cleanups
        except BaseException as error:
            # SystemExit too: no attempt may stay "running" once the process stops
            stopped = isinstance(error, KeyboardInterrupt | SystemExit | GeneratorExit)
            status = "interrupted" if stopped else "failed"
            record |= {"status": status, "error": traceback.format_exc()}
            record["wall_time_s"] = self._elapsed()
            self.manifest |= {"status": status, "error": record["error"]}
            if self.model is not None:
                record["last_step"] = self.model.num_timesteps
            raise
        finally:
            try:
                cleanups.close()
            except Exception:
                record["cleanup_error"] = traceback.format_exc()
                self.manifest["status"] = record["status"] = "failed"
                self.manifest.setdefault("error", record["cleanup_error"])
                raise
            finally:
                record.setdefault("wall_time_s", self._elapsed())
                record["finished_utc"] = now()
                self.manifest["total_wall_time_s"] = round(
                    sum(a.get("wall_time_s", 0) for a in self.manifest["attempts"]), 2
                )
                self.save()

    def attach(self, model) -> None:
        """Record the model this attempt trains, so that a failure reports its last step."""
        import torch

        self.model = model
        self.manifest["attempts"][-1] |= {
            "first_step": model.num_timesteps,
            "device": str(model.device),
            "cuda_version": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(model.device)
            if model.device.type == "cuda"
            else None,
        }
        self.save()

    def complete(self) -> Path:
        """Save the final model and mark the attempt completed. Returns the model path."""
        model = self.model
        if model is None:
            raise RuntimeError("attach a model before completing a run")
        path = self.directory / "model.zip"
        record = self.manifest["attempts"][-1]
        self.manifest.pop("error", None)
        self.manifest["model_sha256"] = save_model(model, path)
        elapsed = self._elapsed()
        steps = model.num_timesteps
        self.manifest |= {
            "status": "completed",
            "timesteps_done": steps,
            "wall_time_s": elapsed,
            "steps_per_s": round((steps - record["first_step"]) / elapsed, 1),
        }
        record |= {"status": "completed", "last_step": steps, "wall_time_s": elapsed}
        return path

    def _elapsed(self) -> float:
        return round(time.perf_counter() - self._started, 2)


def attach_wandb(logger, run: Run, *, project, entity, group, mode):
    """A network/logging failure disables only this writer, never the local CSV."""
    from stable_baselines3.common.logger import KVWriter

    manifest = run.manifest
    attempt = manifest["attempts"][-1]

    def disable(error, action="disabled"):
        attempt["wandb_error"] = str(error)
        print(f"W&B {action}: {error}", file=sys.stderr)

    try:
        import wandb

        remote = wandb.init(
            project=project,
            entity=entity,
            id=manifest["run_id"],
            name=run.directory.name,
            group=group,
            mode=mode,
            resume="allow" if mode == "online" else None,
            dir=str(run.log_dir),
            config={
                **manifest["config"],
                "seed": manifest["train_seed"],
                "history_depth": manifest["history_depth"],
                "commit": manifest["commit"],
                "versions": manifest["versions"],
            },
            settings=wandb.Settings(init_timeout=20),
        )
    except Exception as error:
        disable(error)
        return None

    class WandbWriter(KVWriter):
        enabled = True

        def write(self, key_values, key_excluded, step=0):
            if not self.enabled:
                return
            try:
                numeric = {k: v for k, v in key_values.items() if isinstance(v, numbers.Number)}
                remote.log(numeric, step=step)
            except Exception as error:
                self.enabled = False
                disable(error)

        def close(self):
            try:
                remote.finish()
            except Exception as error:
                disable(error, "finish failed")

        def checkpoint(self, path: Path):
            if not self.enabled:
                return
            try:
                artifact = wandb.Artifact(
                    f"{run_algorithm(manifest)}-{manifest['run_id']}", type="checkpoint"
                )
                artifact.add_file(str(path))
                remote.log_artifact(artifact)
            except Exception as error:
                self.enabled = False
                disable(error)

    writer = WandbWriter()
    logger.output_formats.append(writer)
    attempt["wandb"] = {
        "mode": mode,
        "id": remote.id,
        "url": remote.url if mode == "online" else None,
    }
    return writer
