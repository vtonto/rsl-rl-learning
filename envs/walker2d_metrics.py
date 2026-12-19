"""Optional Walker2d locomotion rewards, commands and pre-reset diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
import math

import gymnasium as gym
import numpy as np
import torch


@dataclass
class Walker2dWalkConfig:
    """All new rewards are opt-in; zero weights preserve the original task."""

    tracking_reward_weight: float = 0.0
    tracking_sigma: float = 0.5
    command_speed_range: tuple[float, float] = (1.0, 1.0)
    command_resample_steps: int = 0
    action_rate_weight: float = 0.0
    torso_pitch_weight: float = 0.0
    torso_angular_velocity_weight: float = 0.0
    height_weight: float = 0.0
    target_height: float = 1.2
    gait_weight: float = 0.0
    gait_period: float = 0.6
    stance_fraction: float = 0.6
    observe_previous_action: bool = False
    observe_gait_phase: bool = False

    def __post_init__(self):
        def finite(value):
            return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

        for key in ("tracking_reward_weight", "action_rate_weight", "torso_pitch_weight",
                    "torso_angular_velocity_weight", "height_weight", "gait_weight"):
            value = getattr(self, key)
            if not finite(value) or value < 0:
                raise ValueError(f"{key} must be finite and non-negative")
        for key in ("tracking_sigma", "target_height", "gait_period"):
            value = getattr(self, key)
            if not finite(value) or value <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if not finite(self.stance_fraction) or not 0 < self.stance_fraction < 1:
            raise ValueError("stance_fraction must be between 0 and 1")
        bounds = self.command_speed_range
        if (not isinstance(bounds, (tuple, list)) or len(bounds) != 2
                or not all(finite(x) for x in bounds) or not 0 <= bounds[0] <= bounds[1]):
            raise ValueError("command_speed_range must be [min, max] with 0 <= min <= max")
        if type(self.observe_previous_action) is not bool or type(self.observe_gait_phase) is not bool:
            raise ValueError("Observation options must be boolean")
        if type(self.command_resample_steps) is not int or self.command_resample_steps < 0:
            raise ValueError("command_resample_steps must be a non-negative integer")

    @property
    def tracking(self):
        return self.tracking_reward_weight > 0

    @property
    def gait(self):
        return self.gait_weight > 0

    @property
    def action_observation(self):
        return self.observe_previous_action or self.action_rate_weight > 0

    @property
    def phase_observation(self):
        return self.observe_gait_phase or self.gait

    @property
    def reward_names(self):
        # Inactive new terms are omitted from TensorBoard to reduce clutter.
        pairs = (
            ("tracking", self.tracking_reward_weight),
            ("action_rate", self.action_rate_weight),
            ("torso_pitch", self.torso_pitch_weight),
            ("torso_angular_velocity", self.torso_angular_velocity_weight),
            ("height", self.height_weight),
            ("gait", self.gait_weight),
        )
        return tuple(name for name, weight in pairs if weight > 0)


class Walker2dContactInfo(gym.Wrapper):
    """Add command/history/phase observations and shape reward before autoreset.

    The original observation (17 values) remains unchanged unless a new reward
    needs additional state. Forward and control rewards remain Gymnasium's.
    """

    def __init__(self, env: gym.Env, vertical_velocity_weight: float = 0.0,
                 walk: Walker2dWalkConfig | None = None):
        super().__init__(env)
        self.vertical_velocity_weight = vertical_velocity_weight
        self.walk = walk or Walker2dWalkConfig()
        model = env.unwrapped.model
        self.floor_id = model.geom("floor").id
        self.foot_ids = (model.geom("foot_geom").id, model.geom("foot_left_geom").id)
        self.previous_action = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
        self.command = 0.0
        self.phase = 0.0
        self.command_age = 0
        self.command_rng = np.random.default_rng()
        self.phase_rng = np.random.default_rng()
        self.active_rewards = self.walk.reward_names

        low, high = [], []
        if self.walk.tracking:
            low.append(0.0)
            high.append(np.inf)
        if self.walk.action_observation:
            low.extend(env.action_space.low)
            high.extend(env.action_space.high)
        if self.walk.phase_observation:
            low.extend([-1.0, -1.0])
            high.extend([1.0, 1.0])
        if low:
            space = env.observation_space
            self.observation_space = gym.spaces.Box(
                np.concatenate((space.low, low)),
                np.concatenate((space.high, high)), dtype=space.dtype,
            )

    def _observe(self, obs):
        parts = [obs]
        if self.walk.tracking:
            parts.append([self.command])
        if self.walk.action_observation:
            parts.append(self.previous_action)
        if self.walk.phase_observation:
            parts.append([math.sin(2 * math.pi * self.phase),
                          math.cos(2 * math.pi * self.phase)])
        if len(parts) == 1:
            return obs
        return np.concatenate(parts).astype(self.observation_space.dtype, copy=False)

    def _sample_command(self):
        lo, hi = self.walk.command_speed_range
        self.command = float(lo if lo == hi else self.command_rng.uniform(lo, hi))
        self.command_age = 0

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        if seed is not None:
            # Independent random stream: sampling commands must not change
            # Gymnasium's initial-state randomization stream.
            self.command_rng = np.random.default_rng(np.random.SeedSequence([seed, 917]))
            self.phase_rng = np.random.default_rng(np.random.SeedSequence([seed, 918]))
        self.previous_action.fill(0)
        if self.walk.tracking:
            self._sample_command()
        if self.walk.phase_observation:
            self.phase = float(self.phase_rng.random())
        return self._observe(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        data = self.env.unwrapped.data
        contact = [False, False]  # right, left
        for c in data.contact:
            g1, g2 = int(c.geom1), int(c.geom2)
            for i, foot in enumerate(self.foot_ids):
                if (g1 == self.floor_id and g2 == foot) or (g2 == self.floor_id and g1 == foot):
                    contact[i] = True

        vz, pitch_rate = float(data.qvel[1]), float(data.qvel[2])
        height, pitch = float(data.qpos[1]), float(data.qpos[2])
        # The adapter has already clipped the action. Use applied rather than
        # pre-clipping Gaussian actions for action-rate cost.
        delta = np.asarray(action) - self.previous_action
        delta_squared = float(np.square(delta).sum())
        self.previous_action[:] = action
        cfg = self.walk
        vertical_reward = -self.vertical_velocity_weight * vz ** 2
        if self.vertical_velocity_weight:
            reward += vertical_reward
        right, left = contact
        info = dict(
            info, reward_vertical=vertical_reward,
            no_foot_contact=float(not (right or left)),
            right_contact=float(right), left_contact=float(left),
            right_only_contact=float(right and not left),
            left_only_contact=float(left and not right),
            both_contact=float(right and left),
            abs_vertical_velocity=abs(vz), abs_pitch=abs(pitch),
            abs_pitch_rate=abs(pitch_rate), torso_height=height,
            squared_action_delta=delta_squared,
        )
        extra = {
            "action_rate": -cfg.action_rate_weight * delta_squared,
            "torso_pitch": -cfg.torso_pitch_weight * pitch ** 2,
            "torso_angular_velocity": -cfg.torso_angular_velocity_weight * pitch_rate ** 2,
            "height": -cfg.height_weight * (height - cfg.target_height) ** 2,
        }
        if cfg.tracking:
            # Score this transition against the command that the actor saw.
            error = float(info["x_velocity"]) - self.command
            extra["tracking"] = cfg.tracking_reward_weight * math.exp(-(error / cfg.tracking_sigma) ** 2)
            info.update(command_speed=self.command, abs_speed_error=abs(error), squared_speed_error=error ** 2)
            self.command_age += 1
            if not (terminated or truncated) and cfg.command_resample_steps and self.command_age >= cfg.command_resample_steps:
                self._sample_command()  # next observation sees the next command
        if cfg.phase_observation:
            # Two stance windows half a cycle apart; stance_fraction > 0.5
            # permits double support. Do not force simultaneous equal actions.
            self.phase = (self.phase + self.env.unwrapped.dt / cfg.gait_period) % 1.0
            desired = (self.phase < cfg.stance_fraction,
                       (self.phase + 0.5) % 1.0 < cfg.stance_fraction)
            mismatch = sum(a != b for a, b in zip(contact, desired)) / 2
            extra["gait"] = -cfg.gait_weight * mismatch
            info["gait_match"] = 1.0 - mismatch
        for name in self.active_rewards:
            term = extra[name]
            reward += term
            info[f"reward_{name}"] = term
        return self._observe(obs), reward, terminated, truncated, info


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
    infos: dict, done: np.ndarray, rewards: np.ndarray,
    applied_actions: np.ndarray, action_space: gym.spaces.Box,
    walk: Walker2dWalkConfig | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Return per-env reward components and per-step rollout metrics."""
    walk = walk or Walker2dWalkConfig()

    def metric(key):
        return torch.from_numpy(step_info(infos, key, done))

    names = ("forward", "survive", "ctrl", "vertical", *walk.reward_names)
    reward_components = {key: metric(f"reward_{key}") for key in names}
    rollout = {f"Reward/{key}": value for key, value in reward_components.items()}
    at_bound = (applied_actions <= action_space.low) | (applied_actions >= action_space.high)
    rollout.update({
        "Reward/total": torch.tensor(rewards, dtype=torch.float32),
        "Motion/forward_velocity": metric("x_velocity"),
        "Motion/abs_vertical_velocity": metric("abs_vertical_velocity"),
        "Motion/no_foot_contact_fraction": metric("no_foot_contact"),
        "Motion/right_contact_fraction": metric("right_contact"),
        "Motion/left_contact_fraction": metric("left_contact"),
        "Motion/right_only_contact_fraction": metric("right_only_contact"),
        "Motion/left_only_contact_fraction": metric("left_only_contact"),
        "Motion/both_contact_fraction": metric("both_contact"),
        "Motion/abs_torso_pitch": metric("abs_pitch"),
        "Motion/abs_torso_pitch_rate": metric("abs_pitch_rate"),
        "Motion/torso_height": metric("torso_height"),
        "Action/squared_delta": metric("squared_action_delta"),
        "Action/saturation_fraction": torch.tensor(at_bound.mean(axis=1), dtype=torch.float32),
        "Action/mean_abs_applied_action": torch.tensor(np.abs(applied_actions).mean(axis=1), dtype=torch.float32),
    })
    if walk.tracking:
        rollout.update({
            "Motion/command_speed": metric("command_speed"),
            "Motion/abs_speed_error": metric("abs_speed_error"),
            "Motion/squared_speed_error": metric("squared_speed_error"),
        })
    if walk.phase_observation:
        rollout["Motion/gait_match"] = metric("gait_match")
    return reward_components, rollout
