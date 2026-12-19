"""Walker2d diagnostics, collected before SAME_STEP autoreset."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch


class Walker2dContactInfo(gym.Wrapper):
    """Collect step metrics and optionally add a vertical-velocity penalty."""

    def __init__(self, env: gym.Env, vertical_velocity_weight: float = 0.0):
        super().__init__(env)
        self.vertical_velocity_weight = vertical_velocity_weight
        model = env.unwrapped.model
        self.floor_id = model.geom("floor").id
        self.foot_ids = {model.geom("foot_geom").id, model.geom("foot_left_geom").id}

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        data = self.env.unwrapped.data
        foot_contact = False
        for contact in data.contact:
            # Only contacts between a foot and the floor count.
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if (g1 == self.floor_id and g2 in self.foot_ids) or (
                g2 == self.floor_id and g1 in self.foot_ids
            ):
                foot_contact = True
                break
        vertical_velocity = float(data.qvel[1])
        vertical_reward = -self.vertical_velocity_weight * vertical_velocity ** 2
        # Do not change the original reward at all when the option is disabled.
        if self.vertical_velocity_weight:
            reward += vertical_reward
        info = dict(
            info,
            reward_vertical=vertical_reward,
            no_foot_contact=float(not foot_contact),
            abs_vertical_velocity=abs(vertical_velocity),
        )
        return obs, reward, terminated, truncated, info


def step_info(infos: dict, key: str, done: np.ndarray) -> np.ndarray:
    """Read a metric for every env, using final_info on autoreset steps.

    For SAME_STEP, ordinary info on a done env comes from reset(), not step().
    Gymnasium 1.2.3 stores the terminal step's info under final_info.
    """
    values = np.empty(len(done), dtype=np.float32)
    for mask, source in ((~done, infos), (done, infos.get("final_info", {}))):
        if not mask.any():
            continue
        if key not in source or not np.asarray(source["_" + key])[mask].all():
            raise KeyError(f"Missing Walker2d step metric: {key}")
        values[mask] = np.asarray(source[key], dtype=np.float32)[mask]
    return values


def walker2d_metrics(
    infos: dict,
    done: np.ndarray,
    rewards: np.ndarray,
    applied_actions: np.ndarray,
    action_space: gym.spaces.Box,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Return per-env reward components and per-step rollout metrics."""
    reward_components = {
        "forward": torch.from_numpy(step_info(infos, "reward_forward", done)),
        "survive": torch.from_numpy(step_info(infos, "reward_survive", done)),
        "ctrl": torch.from_numpy(step_info(infos, "reward_ctrl", done)),
        "vertical": torch.from_numpy(step_info(infos, "reward_vertical", done)),
    }
    # Each entry represents the fraction of this env's action dimensions
    # at a bound after clipping, not a fraction of environments.
    at_bound = (applied_actions <= action_space.low) | (applied_actions >= action_space.high)
    rollout = {
        "Reward/forward": reward_components["forward"],
        "Reward/survive": reward_components["survive"],
        "Reward/ctrl": reward_components["ctrl"],
        "Reward/vertical": reward_components["vertical"],
        "Reward/total": torch.tensor(rewards, dtype=torch.float32),
        "Motion/forward_velocity": torch.from_numpy(step_info(infos, "x_velocity", done)),
        "Motion/abs_vertical_velocity": torch.from_numpy(step_info(infos, "abs_vertical_velocity", done)),
        "Motion/no_foot_contact_fraction": torch.from_numpy(step_info(infos, "no_foot_contact", done)),
        "Action/saturation_fraction": torch.tensor(at_bound.mean(axis=1), dtype=torch.float32),
        "Action/mean_abs_applied_action": torch.tensor(np.abs(applied_actions).mean(axis=1), dtype=torch.float32),
    }
    return reward_components, rollout
