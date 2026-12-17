import gymnasium as gym
import numpy as np
import pytest
import torch

from envs import GymnasiumVecEnvWrapper


class CounterEnv(gym.Env):
    """Deterministic test task: positive action terminates, TimeLimit truncates."""

    observation_space = gym.spaces.Box(-100.0, 100.0, (1,), dtype=np.float32)
    action_space = gym.spaces.Box(-1.0, 1.0, (1,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return np.array([0.0], dtype=np.float32), {}

    def step(self, action):
        self.t += 1
        assert self.action_space.contains(action)
        return np.array([self.t], dtype=np.float32), float(action[0]), bool(action[0] > 0.5), False, {}


@pytest.fixture
def env():
    task = "LearningCounter-v0"
    if task not in gym.registry:
        gym.register(task, entry_point=CounterEnv, max_episode_steps=2)
    wrapper = GymnasiumVecEnvWrapper(task, 3)
    try:
        yield wrapper
    finally:
        wrapper.close()


def test_shapes_and_dtypes(env):
    obs = env.get_observations()
    assert obs.batch_size == torch.Size([3])
    assert obs["policy"].shape == (3, 1)
    assert obs["policy"].dtype == torch.float32
    obs, rewards, dones, extras = env.step(torch.zeros(3, 1))
    assert rewards.shape == dones.shape == extras["time_outs"].shape == (3,)
    assert rewards.dtype == torch.float32
    assert dones.dtype == extras["time_outs"].dtype == torch.bool
    assert env.episode_length_buf.tolist() == [1, 1, 1]


def test_independent_reset_and_timeout_precedence(env):
    # Env 0 terminates; two others keep running.
    initial = env.get_observations()
    obs, _, dones, extras = env.step(torch.tensor([[1.], [0.], [0.]]))
    assert dones.tolist() == [True, False, False]
    assert extras["time_outs"].tolist() == [False, False, False]
    assert obs["policy"].flatten().tolist() == [0., 1., 1.]
    assert extras["final_obs"]["policy"][0].item() == 1
    assert initial["policy"].flatten().tolist() == [0., 0., 0.]
    assert env.episode_length_buf.tolist() == [0, 1, 1]

    # Env 1 both terminates AND truncates; Env 2 only truncates.
    second, _, dones, extras = env.step(torch.tensor([[0.], [1.], [0.]]))
    assert dones.tolist() == [False, True, True]
    assert extras["terminated"].tolist() == [False, True, False]
    assert extras["truncated"].tolist() == [False, True, True]
    assert extras["time_outs"].tolist() == [False, False, True]
    assert second["policy"].flatten().tolist() == [1., 0., 0.]
    assert extras["final_obs"]["policy"].flatten().tolist() == [1., 2., 2.]
    assert obs["policy"].flatten().tolist() == [0., 1., 1.]
    assert env.episode_length_buf.tolist() == [1, 0, 0]


def test_action_clipping_does_not_mutate_sample(env):
    actions = torch.tensor([[5.], [-5.], [0.]])
    _, rewards, _, _ = env.step(actions)
    assert rewards.tolist() == [1., -1., 0.]
    assert actions.flatten().tolist() == [5., -5., 0.]


def test_invalid_actions(env):
    with pytest.raises(ValueError, match="action shape"):
        env.step(torch.zeros(3))
    with pytest.raises(ValueError, match="NaN"):
        env.step(torch.full((3, 1), float("nan")))


@pytest.mark.parametrize("env_id, obs_dim, action_dim", [
    ("Pendulum-v1", 3, 1),
    ("Walker2d-v5", 17, 6),
])
def test_real_task_shapes(env_id, obs_dim, action_dim):
    wrapper = GymnasiumVecEnvWrapper(env_id, num_envs=2, seed=1)
    try:
        obs, rewards, dones, _ = wrapper.step(torch.zeros(2, action_dim))
        assert obs["policy"].shape == (2, obs_dim)
        assert rewards.shape == (2,)
        assert dones.shape == (2,)
        assert torch.isfinite(rewards).all()
    finally:
        wrapper.close()
