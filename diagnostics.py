"""Logging extensions for the official RSL-RL v6.1.0 PPO and MLP.

No loss, gradient, random sampling or optimizer scheduling is changed.
"""

from __future__ import annotations

import statistics

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel


class ObservedMLPModel(MLPModel):
    """Observe the exact KL values calculated by PPO's adaptive scheduler."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._kl_means: list[float] = []

    def get_kl_divergence(self, old_params, new_params):
        kl = super().get_kl_divergence(old_params, new_params)
        self._kl_means.append(kl.detach().mean().item())
        return kl

    def drain_kl_stats(self) -> dict[str, float]:
        values = self._kl_means
        self._kl_means = []
        if not values:
            # Fixed scheduling does not call get_kl_divergence in RSL-RL.
            return {}
        return {
            "Optimizer/kl_mean": statistics.mean(values),
            "Optimizer/kl_max_minibatch": max(values),
        }


class ObservedPPO(PPO):
    """Add completed-episode reward sums and adaptive KL to the usual logger."""

    def process_env_step(self, obs, rewards, dones, extras):
        step_dict = super().process_env_step(obs, rewards, dones, extras)
        for key, value in extras.get("reward_components", {}).items():
            step_dict[f"EpisodeReward/{key}"] = value
        return step_dict

    def update(self):
        loss_dict, stats_dict = super().update()
        actor = self.get_policy()
        if isinstance(actor, ObservedMLPModel):
            stats_dict.update(actor.drain_kl_stats())
        return loss_dict, stats_dict
