"""Shared configuration and reproducibility helpers."""
from __future__ import annotations

import copy
import math
import random
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent
TASKS = ("pendulum", "walker2d")


def load_config(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    return cfg


def task_config(task: str) -> dict:
    return load_config(ROOT / "configs" / f"{task}.yaml")


def save_config(cfg: dict, path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg, handle, sort_keys=False, allow_unicode=True)


def runner_config(cfg: dict) -> dict:
    # Keep our saved configuration independent of changes made by RSL-RL.
    return copy.deepcopy(cfg["runner"])


def seed_everything(seed: int, threads: int = 1) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)


def validate_config(cfg: dict) -> None:
    env = cfg["environment"]
    run = cfg["training"]
    runner = cfg["runner"]
    algorithm = runner["algorithm"]
    for label, value in {
        "num_envs": env["num_envs"],
        "iterations": run["iterations"],
        "threads": run["torch_threads"],
        "num_steps_per_env": runner["num_steps_per_env"],
        "save_interval": runner["save_interval"],
        "num_learning_epochs": algorithm["num_learning_epochs"],
        "num_mini_batches": algorithm["num_mini_batches"],
    }.items():
        if not isinstance(value, int) or value < 1:
            raise ValueError(f"{label} must be a positive integer.")
    for key in ("learning_rate", "desired_kl", "entropy_coef"):
        value = algorithm.get(key)
        if key == "desired_kl" and value is None:
            continue
        if (not isinstance(value, (int, float)) or isinstance(value, bool)
                or not math.isfinite(value) or value < 0
                or (key != "entropy_coef" and value == 0)):
            raise ValueError(f"Invalid PPO {key}: {value}")
    if algorithm.get("schedule") not in ("fixed", "adaptive"):
        raise ValueError("schedule must be fixed or adaptive.")
    if algorithm["num_mini_batches"] > env["num_envs"] * runner["num_steps_per_env"]:
        raise ValueError("num_mini_batches exceeds the rollout batch size.")
