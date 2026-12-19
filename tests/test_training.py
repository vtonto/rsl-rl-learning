"""Short end-to-end integration tests. No convergence requirement."""
import math

import pytest
import torch
from common import task_config
from play import evaluate
from train import train


@pytest.mark.parametrize("task", ["pendulum", "walker2d"])
def test_train_and_evaluate(task, tmp_path):
    cfg = task_config(task)
    cfg["environment"].update(num_envs=2, max_episode_steps=4)
    cfg["training"]["iterations"] = 2
    cfg["runner"]["num_steps_per_env"] = 8
    cfg["runner"]["algorithm"].update(num_learning_epochs=1, num_mini_batches=2)
    run_dir = tmp_path / task
    checkpoint = train(cfg, run_dir)
    assert checkpoint.is_file()
    assert (run_dir / "config.yaml").is_file()
    assert list(run_dir.glob("events.out.tfevents.*"))
    saved = torch.load(checkpoint, weights_only=False, map_location="cpu")
    assert saved["iter"] == 1
    assert saved["actor_state_dict"]
    assert saved["critic_state_dict"]
    assert saved["optimizer_state_dict"]
    # The full observation batch is added once per iteration, after PPO Update.
    assert saved["actor_state_dict"]["obs_normalizer.count"].item() == 32
    assert saved["critic_state_dict"]["obs_normalizer.count"].item() == 32
    first = torch.load(run_dir / "model_0.pt", weights_only=False, map_location="cpu")
    assert any(
        not torch.equal(saved["actor_state_dict"][key], first["actor_state_dict"][key])
        for key in saved["actor_state_dict"]
        if key.startswith("mlp.")
    )

    results = evaluate(checkpoint, run_dir / "config.yaml", episodes=2)
    assert len(results) == 2
    for result in results:
        assert math.isfinite(result["reward"])
        assert 1 <= result["length"] <= 4


def test_resume(tmp_path):
    cfg = task_config("pendulum")
    cfg["environment"].update(num_envs=2, max_episode_steps=4)
    cfg["training"]["iterations"] = 1
    cfg["runner"]["num_steps_per_env"] = 8
    cfg["runner"]["algorithm"].update(num_learning_epochs=1, num_mini_batches=2)
    first = train(cfg, tmp_path / "first")
    resumed = train(cfg, tmp_path / "resumed", resume=first)
    saved = torch.load(resumed, weights_only=False, map_location="cpu")
    assert saved["iter"] == 1
    assert saved["actor_state_dict"]["obs_normalizer.count"].item() == 32


@pytest.mark.parametrize("schedule", ["adaptive", "fixed"])
def test_walker2d_diagnostics(tmp_path, schedule):
    import copy

    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    cfg = task_config("walker2d")
    cfg["environment"].update(num_envs=2, max_episode_steps=4)
    cfg["training"]["iterations"] = 2
    cfg["runner"]["num_steps_per_env"] = 8
    cfg["runner"]["algorithm"].update(
        num_learning_epochs=2, num_mini_batches=2, schedule=schedule
    )
    observed_dir = tmp_path / "observed"
    observed = train(cfg, observed_dir)
    events = EventAccumulator(str(observed_dir)).Reload()
    tags = events.Tags()["scalars"]

    def values(tag):
        return [item.value for item in events.Scalars(tag)]

    for prefix, components, total in [
        ("Reward", ["forward", "survive", "ctrl"], "Reward/total"),
        ("EpisodeReward", ["forward", "survive", "ctrl"], "Training/mean_reward"),
    ]:
        sums = [sum(items) for items in zip(*(values(f"{prefix}/{key}") for key in components))]
        assert len(sums) == 2
        assert sums == pytest.approx(values(total), abs=1e-5)

    for tag in ["Action/saturation_fraction", "Motion/no_foot_contact_fraction",
                "Action/mean_abs_applied_action"]:
        assert len(values(tag)) == 2
        assert all(0 <= value <= 1 for value in values(tag))
    assert all(math.isfinite(value) for value in values("Motion/forward_velocity"))
    assert all(value >= 0 for value in values("Motion/abs_vertical_velocity"))

    if schedule == "adaptive":
        means = values("Optimizer/kl_mean")
        maxima = values("Optimizer/kl_max_minibatch")
        assert len(means) == len(maxima) == 2
        assert all(math.isfinite(mean) and -1e-6 <= mean <= maximum + 1e-6
                   for mean, maximum in zip(means, maxima))
    else:
        assert "Optimizer/kl_mean" not in tags
        assert "Optimizer/kl_max_minibatch" not in tags

    # Instrumentation does not change model weights, normalization, or training
    # with the same initial seed, task and PPO hyperparameters.
    original_cfg = copy.deepcopy(cfg)
    original_cfg["runner"]["actor"]["class_name"] = "MLPModel"
    original_cfg["runner"]["algorithm"]["class_name"] = "PPO"
    original = train(original_cfg, tmp_path / "original")
    left = torch.load(observed, weights_only=False, map_location="cpu")
    right = torch.load(original, weights_only=False, map_location="cpu")
    for group in ("actor_state_dict", "critic_state_dict"):
        assert left[group].keys() == right[group].keys()
        for key in left[group]:
            torch.testing.assert_close(left[group][key], right[group][key], atol=0, rtol=0)


def test_walker2d_reward_shaping_logging_and_play(tmp_path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from common import load_config

    cfg = task_config("walker2d")
    cfg["environment"].update(
        num_envs=2, max_episode_steps=4,
        ctrl_cost_weight=0.05, vertical_velocity_weight=0.5,
    )
    cfg["training"]["iterations"] = 2
    cfg["runner"]["num_steps_per_env"] = 8
    cfg["runner"]["algorithm"].update(num_learning_epochs=1, num_mini_batches=2)
    path = tmp_path / "shaped"
    checkpoint = train(cfg, path)
    cfg_path = path / "config.yaml"
    assert load_config(cfg_path)["environment"]["ctrl_cost_weight"] == 0.05
    assert load_config(cfg_path)["environment"]["vertical_velocity_weight"] == 0.5
    events = EventAccumulator(str(path)).Reload()
    for prefix, total in [("Reward", "Reward/total"), ("EpisodeReward", "Training/mean_reward")]:
        def values(tag):
            return [item.value for item in events.Scalars(tag)]
        terms = [values(f"{prefix}/{key}") for key in ("forward", "survive", "ctrl", "vertical")]
        assert all(value < 0 for value in terms[-1])
        assert [sum(row) for row in zip(*terms)] == pytest.approx(values(total), abs=1e-5)
    assert len(evaluate(checkpoint, cfg_path, episodes=2)) == 2


def test_command_tracking_training_and_eval(tmp_path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    cfg = task_config("walker2d")
    cfg["environment"].update(num_envs=2, max_episode_steps=4, forward_reward_weight=0,
                              ctrl_cost_weight=0.05, vertical_velocity_weight=0.1)
    cfg["environment"]["walk"].update(
        tracking_reward_weight=1, command_speed_range=[0.5, 1.5], command_resample_steps=2,
        action_rate_weight=0.05, torso_pitch_weight=0.2, torso_angular_velocity_weight=0.01,
        height_weight=0.1, gait_weight=0.3,
    )
    cfg["training"]["iterations"] = 2
    cfg["runner"]["num_steps_per_env"] = 8
    cfg["runner"]["algorithm"].update(num_learning_epochs=1, num_mini_batches=2, schedule="fixed")
    path = tmp_path / "tracking"
    checkpoint = train(cfg, path)
    events = EventAccumulator(str(path)).Reload()
    tags = events.Tags()["scalars"]
    for total, prefix in [("Reward/total", "Reward"), ("Training/mean_reward", "EpisodeReward")]:
        keys = [k for k in tags if k.startswith(prefix + "/") and k != total]
        terms = [[p.value for p in events.Scalars(k)] for k in keys]
        assert [sum(row) for row in zip(*terms)] == pytest.approx(
            [p.value for p in events.Scalars(total)], abs=1e-5
        )
    assert all(math.isfinite(p.value) and p.value >= -1e-6 for p in events.Scalars("Optimizer/kl_final"))
    results = evaluate(checkpoint, path / "config.yaml", episodes=2, target_speed=1.25)
    for r in results:
        assert r["Motion/command_speed"] == pytest.approx(1.25)
        assert r["Motion/abs_speed_error"] >= 0
        assert 0 <= r["Motion/gait_match"] <= 1
