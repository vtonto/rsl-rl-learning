"""Train an RSL-RL PPO policy on a local CPU."""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from rsl_rl.runners import OnPolicyRunner

from common import TASKS, runner_config, save_config, seed_everything, task_config, validate_config, load_config
from envs import GymnasiumVecEnvWrapper


def train(cfg: dict, run_dir: Path, resume: Path | None = None) -> Path:
    validate_config(cfg)
    seed_everything(cfg["environment"]["seed"], cfg["training"]["torch_threads"])
    run_dir.mkdir(parents=True, exist_ok=False)
    save_config(cfg, run_dir / "config.yaml")

    env = GymnasiumVecEnvWrapper(**cfg["environment"])
    try:
        runner = OnPolicyRunner(
            env, runner_config(cfg), log_dir=str(run_dir), device="cpu"
        )
        if resume is not None:
            runner.load(str(resume), map_location="cpu")

        # Gymnasium's TimeLimit keeps its own counters. Do not randomize
        # RSL-RL's mirror of those counters independently.
        runner.learn(
            num_learning_iterations=cfg["training"]["iterations"],
            init_at_random_ep_len=False,
        )
        checkpoint = run_dir / "last.pt"
        runner.save(str(checkpoint))
        print(f"Checkpoint: {checkpoint.resolve()}")
        return checkpoint
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, default="pendulum")
    parser.add_argument("--config", type=Path, help="Custom configuration YAML")
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--iterations", type=int, help="Additional iterations when resuming")
    parser.add_argument("--steps-per-env", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--forward-reward-weight", type=float, help="Walker2d forward reward weight")
    parser.add_argument("--healthy-reward", type=float, help="Walker2d healthy-step reward")
    parser.add_argument("--ctrl-cost-weight", type=float, help="Walker2d squared-action penalty weight")
    parser.add_argument("--vertical-velocity-weight", type=float, help="Walker2d squared vertical-speed penalty weight")
    parser.add_argument("--run-dir", type=Path, help="New directory for checkpoints and logs")
    parser.add_argument("--resume", type=Path, help="Trusted last.pt or model_*.pt from this project")
    args = parser.parse_args()

    if args.config:
        cfg = load_config(args.config)
    elif args.resume:
        cfg = load_config(args.resume.parent / "config.yaml")
    else:
        cfg = task_config(args.task)
    if args.num_envs is not None:
        cfg["environment"]["num_envs"] = args.num_envs
    if args.iterations is not None:
        cfg["training"]["iterations"] = args.iterations
    if args.steps_per_env is not None:
        cfg["runner"]["num_steps_per_env"] = args.steps_per_env
    if args.seed is not None:
        cfg["environment"]["seed"] = args.seed

    # CLI overrides take precedence over YAML and are saved to config.yaml.
    for key in ("forward_reward_weight", "healthy_reward", "ctrl_cost_weight", "vertical_velocity_weight"):
        value = getattr(args, key)
        if value is not None:
            cfg["environment"][key] = value

    task_name = cfg["environment"]["env_id"]
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run_dir = args.run_dir or Path("logs") / task_name / timestamp
    train(cfg, run_dir, args.resume)


if __name__ == "__main__":
    main()
