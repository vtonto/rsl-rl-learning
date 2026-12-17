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
