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
    seed: int = 1000, render: bool = False,
) -> list[dict]:
    if episodes < 1:
        raise ValueError("episodes must be positive")
    cfg = load_config(config_path)
    seed_everything(seed, cfg["training"]["torch_threads"])
    env_cfg = dict(cfg["environment"], num_envs=1, seed=seed)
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
        obs = env.get_observations()
        with torch.inference_mode():
            while len(results) < episodes:
                actions = policy(obs)  # deterministic Gaussian mean
                obs, rewards, dones, extras = env.step(actions)
                total_reward += rewards[0].item()
                length += 1
                if dones[0].item():
                    result = {
                        "reward": total_reward,
                        "length": length,
                        "terminated": bool(extras["terminated"][0]),
                        "truncated": bool(extras["truncated"][0]),
                    }
                    results.append(result)
                    print(f"Episode {len(results)}: {result}")
                    total_reward, length = 0.0, 0
        print(f"Mean reward: {statistics.mean(r['reward'] for r in results):.3f}")
        print(f"Mean length: {statistics.mean(r['length'] for r in results):.1f}")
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
    args = parser.parse_args()
    evaluate(
        args.checkpoint, args.config or args.checkpoint.parent / "config.yaml",
        args.episodes, args.seed, args.render,
    )


if __name__ == "__main__":
    main()
