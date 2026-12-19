"""Load a trusted checkpoint and evaluate complete episodes with a frozen policy."""
from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import torch
from rsl_rl.runners import OnPolicyRunner

from common import load_config, runner_config, seed_everything
from envs import GymnasiumVecEnvWrapper


def evaluate(
    checkpoint: Path, config_path: Path, episodes: int = 5,
    seed: int = 1000, render: bool = False, target_speed: float | None = None,
) -> list[dict]:
    if episodes < 1:
        raise ValueError("episodes must be positive")
    cfg = load_config(config_path)
    seed_everything(seed, cfg["training"]["torch_threads"])
    env_cfg = dict(cfg["environment"], num_envs=1, seed=seed)
    if target_speed is not None:
        walk = dict(env_cfg.get("walk", {}))
        if walk.get("tracking_reward_weight", 0) <= 0:
            raise ValueError("--target-speed requires a checkpoint trained with velocity tracking.")
        walk.update(command_speed_range=[target_speed, target_speed], command_resample_steps=0)
        env_cfg["walk"] = walk
    env = GymnasiumVecEnvWrapper(
        **env_cfg, render_mode="human" if render else None
    )
    try:
        runner = OnPolicyRunner(env, runner_config(cfg), log_dir=None, device="cpu")
        # Evaluate only the Actor, including its saved observation normalizer.
        runner.load(str(checkpoint), load_cfg={"actor": True}, map_location="cpu")
        policy = runner.get_inference_policy(device="cpu")
        results = []
        total_reward, length = 0.0, 0
        motion_sums = {}
        obs = env.get_observations()
        with torch.inference_mode():
            while len(results) < episodes:
                actions = policy(obs)  # deterministic Gaussian mean
                obs, rewards, dones, extras = env.step(actions)
                total_reward += rewards[0].item()
                length += 1
                for key, value in extras.get("log", {}).items():
                    if key.startswith(("Motion/", "Action/")):
                        motion_sums[key] = motion_sums.get(key, 0.0) + value[0].item()
                if dones[0].item():
                    result = {
                        "reward": total_reward,
                        "length": length,
                        "terminated": bool(extras["terminated"][0]),
                        "truncated": bool(extras["truncated"][0]),
                        **{key: value / length for key, value in motion_sums.items()},
                    }
                    results.append(result)
                    print(f"Episode {len(results)}: reward={total_reward:.3f}, length={length}, "
                          f"terminated={result['terminated']}, truncated={result['truncated']}")
                    if "Motion/abs_speed_error" in result:
                        print(f"  target={result['Motion/command_speed']:.3f}, "
                              f"speed={result['Motion/forward_velocity']:.3f}, "
                              f"MAE={result['Motion/abs_speed_error']:.3f} m/s")
                    total_reward, length = 0.0, 0
                    motion_sums = {}
        print(f"Mean reward: {statistics.mean(r['reward'] for r in results):.3f}")
        print(f"Mean length: {statistics.mean(r['length'] for r in results):.1f}")
        print(f"Completed time-limit: {sum(r['truncated'] and not r['terminated'] for r in results)}/{len(results)}")
        for key in results[0]:
            if key.startswith(("Motion/", "Action/")):
                print(f"{key}: {statistics.mean(r[key] for r in results):.4f}")
        return results
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="Defaults to config.yaml next to checkpoint")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--target-speed", type=float, help="Evaluate command-capable checkpoint at fixed speed (m/s)")
    args = parser.parse_args()
    evaluate(
        args.checkpoint, args.config or args.checkpoint.parent / "config.yaml",
        args.episodes, args.seed, args.render, args.target_speed,
    )


if __name__ == "__main__":
    main()
