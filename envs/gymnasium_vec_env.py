"""Adapt flat continuous-action Gymnasium tasks to RSL-RL's VecEnv.

The physics runs in Gymnasium; PPO and the neural networks remain in RSL-RL.
"""
from __future__ import annotations

from dataclasses import asdict
import math

import gymnasium as gym
import numpy as np
import torch
from gymnasium.vector import AutoresetMode, SyncVectorEnv
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from .walker2d_metrics import Walker2dContactInfo, Walker2dWalkConfig, walker2d_metrics


def configure_walker2d_tracking_camera(env: gym.Env) -> None:
    """Set the human viewer's initial camera before its first reset/render.

    Gymnasium's Walker2d default config has trackbodyid but its human viewer
    starts in FREE mode. The tracking camera follows the torso and still
    permits mouse zoom/rotation. Resolve the body by name, not by index.
    """
    import mujoco

    renderer = env.unwrapped.mujoco_renderer
    config = dict(renderer.default_cam_config or {})
    config.update(
        type=mujoco.mjtCamera.mjCAMERA_TRACKING,
        trackbodyid=env.unwrapped.model.body("torso").id,
        fixedcamid=-1,
        distance=3.5,
        azimuth=90.0,
        elevation=-10.0,
    )
    renderer.default_cam_config = config


class GymnasiumVecEnvWrapper(VecEnv):
    """CPU vector environment with independent, same-step episode resets."""

    def __init__(
        self,
        env_id: str,
        num_envs: int,
        seed: int = 0,
        max_episode_steps: int | None = None,
        render_mode: str | None = None,
        forward_reward_weight: float | None = None,
        ctrl_cost_weight: float | None = None,
        healthy_reward: float | None = None,
        vertical_velocity_weight: float = 0.0,
        walk: dict | None = None,
    ) -> None:
        if num_envs < 1:
            raise ValueError("num_envs must be positive")
        if render_mode == "human" and num_envs != 1:
            raise ValueError("Use one environment for human rendering.")
        kwargs = {}
        if max_episode_steps is not None:
            if max_episode_steps < 1:
                raise ValueError("max_episode_steps must be positive")
            kwargs["max_episode_steps"] = max_episode_steps
        if render_mode is not None:
            kwargs["render_mode"] = render_mode

        self._walker2d_metrics = env_id == "Walker2d-v5"
        reward_overrides = {
            "forward_reward_weight": forward_reward_weight,
            "ctrl_cost_weight": ctrl_cost_weight,
            "healthy_reward": healthy_reward,
        }
        reward_overrides = {key: value for key, value in reward_overrides.items() if value is not None}
        for key, value in {**reward_overrides, "vertical_velocity_weight": vertical_velocity_weight}.items():
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and non-negative.")
        if not self._walker2d_metrics and (reward_overrides or vertical_velocity_weight != 0 or walk):
            raise ValueError("Reward weight overrides are only supported for Walker2d-v5.")
        # Built-in reward weights belong to Gymnasium, not to PPO.
        kwargs.update(reward_overrides)
        self.walk = Walker2dWalkConfig(**(walk or {}))

        def make_env():
            env = gym.make(env_id, **kwargs)
            if self._walker2d_metrics and render_mode == "human":
                configure_walker2d_tracking_camera(env)
            return Walker2dContactInfo(env, vertical_velocity_weight, self.walk) if self._walker2d_metrics else env

        # SyncVectorEnv manages N independent environments behind one API.
        # SAME_STEP resets a finished environment before returning its new obs.
        self.env = SyncVectorEnv(
            [make_env for _ in range(num_envs)],
            copy=True,
            autoreset_mode=AutoresetMode.SAME_STEP,
        )
        try:
            obs_space = self.env.single_observation_space
            act_space = self.env.single_action_space
            if not isinstance(obs_space, gym.spaces.Box) or len(obs_space.shape) != 1:
                raise ValueError("Only flat Box observations are supported.")
            if not isinstance(act_space, gym.spaces.Box) or len(act_space.shape) != 1:
                raise ValueError("Only flat continuous Box actions are supported.")
            limit = self.env.envs[0].spec.max_episode_steps
            if limit is None:
                raise ValueError("The task must have a finite TimeLimit.")

            self.num_envs = num_envs
            self.num_actions = act_space.shape[0]
            self.max_episode_length = int(limit)
            self.device = "cpu"
            self.cfg = {
                "env_id": env_id,
                "num_envs": num_envs,
                "seed": seed,
                "max_episode_steps": self.max_episode_length,
            }
            if self._walker2d_metrics:
                self.cfg.update(reward_overrides, vertical_velocity_weight=vertical_velocity_weight,
                                walk=asdict(self.walk))
            self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long)

            # RSL-RL expects the environment to be ready before Runner creation.
            obs, _ = self.env.reset(seed=seed)
            self._obs = self._to_obs(obs)
        except Exception:
            self.env.close()
            raise

    def _to_obs(self, obs: np.ndarray) -> TensorDict:
        # torch.tensor copies numpy data; subsequent env.step() cannot overwrite
        # observations that PPO still holds in its temporary Transition.
        return TensorDict(
            {"policy": torch.tensor(obs, dtype=torch.float32)},
            batch_size=[self.num_envs],
            device=self.device,
        )

    def get_observations(self) -> TensorDict:
        return self._obs

    def step(
        self, actions: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        expected = (self.num_envs, self.num_actions)
        if tuple(actions.shape) != expected:
            raise ValueError(f"Expected action shape {expected}, got {tuple(actions.shape)}")
        if not torch.isfinite(actions).all():
            raise ValueError("Actions contain NaN or Inf.")

        # The rollout stores the original Gaussian sample. Clipping here is
        # part of the environment's action mapping, and does not mutate it.
        space = self.env.single_action_space
        a = actions.detach().cpu().numpy()
        applied_actions = np.clip(a, space.low, space.high).astype(space.dtype, copy=False)
        obs, rewards, terminated, truncated, infos = self.env.step(applied_actions)

        terminated = np.asarray(terminated, dtype=bool)
        truncated = np.asarray(truncated, dtype=bool)
        done = terminated | truncated

        self.episode_length_buf += 1
        self.episode_length_buf[torch.tensor(done)] = 0
        self._obs = self._to_obs(obs)

        extras = {
            "time_outs": torch.tensor(truncated & ~terminated),
            "terminated": torch.tensor(terminated),
            "truncated": torch.tensor(truncated),
        }
        if self._walker2d_metrics:
            components, log = walker2d_metrics(
                infos, done, rewards, applied_actions, space, self.walk
            )
            extras["reward_components"] = components
            extras["log"] = log
        if done.any():
            # Gymnasium returns the reset observation on a done step. Preserve
            # the true final observation separately for inspection/debugging.
            final_obs = np.array(obs, copy=True)
            for i in np.flatnonzero(done):
                final_obs[i] = infos["final_obs"][i]
            extras["final_obs"] = self._to_obs(final_obs)

        return (
            self._obs,
            torch.tensor(rewards, dtype=torch.float32),
            torch.tensor(done, dtype=torch.bool),
            extras,
        )

    def close(self) -> None:
        self.env.close()
