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


def test_walker2d_metrics_on_autoreset():
    from envs.walker2d_metrics import Walker2dContactInfo

    wrapper = GymnasiumVecEnvWrapper("Walker2d-v5", 2, seed=17, max_episode_steps=1)
    single = Walker2dContactInfo(gym.make("Walker2d-v5", max_episode_steps=1))
    try:
        single.reset(seed=17)
        actions = torch.tensor([[2., -2., 0., 0., 0., 0.], [0., 0., 0., 0., 0., 0.]])
        _, expected_reward, _, _, info = single.step(np.clip(actions[0].numpy(), -1, 1))
        _, rewards, dones, extras = wrapper.step(actions)
        assert dones.all()
        assert extras["truncated"].all()
        parts = extras["reward_components"]
        torch.testing.assert_close(sum(parts.values()), rewards)
        assert rewards[0].item() == pytest.approx(expected_reward)
        assert parts["ctrl"].tolist() == pytest.approx([-0.002, 0])
        log = extras["log"]
        assert log["Action/saturation_fraction"].tolist() == pytest.approx([2/6, 0])
        assert log["Action/mean_abs_applied_action"].tolist() == pytest.approx([2/6, 0])
        assert log["Motion/no_foot_contact_fraction"][0].item() == info["no_foot_contact"]
        assert log["Motion/abs_vertical_velocity"][0].item() == pytest.approx(info["abs_vertical_velocity"])
        assert log["Motion/forward_velocity"][0].item() == pytest.approx(info["x_velocity"])
        torch.testing.assert_close(log["Reward/total"], rewards)
    finally:
        wrapper.close()
        single.close()


def test_step_info_selects_terminal_and_live_metrics():
    from envs.walker2d_metrics import step_info

    done = np.array([False, True, False])
    infos = {
        "metric": np.array([1., 99., 3.]),
        "_metric": np.ones(3, dtype=bool),
        "final_info": {
            "metric": np.array([0., 2., 0.]),
            "_metric": done,
        },
    }
    np.testing.assert_array_equal(step_info(infos, "metric", done), [1., 2., 3.])


@pytest.mark.parametrize("vertical_weight", [0.0, 0.5])
def test_walker2d_reward_weights(vertical_weight):
    settings = dict(forward_reward_weight=0.7, healthy_reward=1.5, ctrl_cost_weight=0.05)
    wrapper = GymnasiumVecEnvWrapper(
        "Walker2d-v5", 1, seed=12, max_episode_steps=1,
        vertical_velocity_weight=vertical_weight, **settings,
    )
    # The single environment gives the terminal physics values before reset.
    single = gym.make("Walker2d-v5", max_episode_steps=1, **settings)
    try:
        single.reset(seed=12)
        action = np.ones(6, dtype=np.float32)
        _, gym_reward, _, _, gym_info = single.step(action)
        expected_vertical = -vertical_weight * float(single.unwrapped.data.qvel[1]) ** 2
        _, rewards, dones, extras = wrapper.step(torch.tensor(action).unsqueeze(0))
        assert dones.item()
        parts = extras["reward_components"]
        assert parts["forward"].item() == pytest.approx(0.7 * gym_info["x_velocity"])
        assert parts["survive"].item() == pytest.approx(1.5)
        assert parts["ctrl"].item() == pytest.approx(-0.3)
        assert parts["vertical"].item() == pytest.approx(expected_vertical)
        assert rewards.item() == pytest.approx(gym_reward + expected_vertical)
        torch.testing.assert_close(sum(parts.values()), rewards)
    finally:
        wrapper.close()
        single.close()


@pytest.mark.parametrize("kwargs", [
    {"ctrl_cost_weight": -0.01},
    {"vertical_velocity_weight": float("nan")},
])
def test_invalid_walker2d_reward_weights(kwargs):
    with pytest.raises(ValueError, match="finite and non-negative"):
        GymnasiumVecEnvWrapper("Walker2d-v5", 1, **kwargs)


def test_pendulum_rejects_walker2d_reward_weights():
    with pytest.raises(ValueError, match="only supported for Walker2d"):
        GymnasiumVecEnvWrapper("Pendulum-v1", 1, ctrl_cost_weight=0.05)


def test_walk_commands_and_history_same_step_reset():
    env = GymnasiumVecEnvWrapper(
        "Walker2d-v5", 2, seed=42, max_episode_steps=2, forward_reward_weight=0,
        walk=dict(tracking_reward_weight=1.0, command_speed_range=[0.5, 1.5],
                  command_resample_steps=1, action_rate_weight=0.05, gait_weight=0.5),
    )
    try:
        start = env.get_observations()["policy"]
        assert start.shape == (2, 26)  # 17 + 1 command + 6 action history + 2 phase
        assert torch.all(start[:, 18:24] == 0)
        action = torch.full((2, 6), 0.5)
        obs, rewards, done, extras = env.step(action)
        assert not done.any()
        torch.testing.assert_close(extras["log"]["Motion/command_speed"], start[:, 17])
        assert not torch.equal(obs["policy"][:, 17], start[:, 17])
        torch.testing.assert_close(obs["policy"][:, 18:24], action)
        torch.testing.assert_close(extras["reward_components"]["action_rate"], torch.full((2,), -0.075))
        err = extras["log"]["Motion/forward_velocity"] - start[:, 17]
        torch.testing.assert_close(extras["reward_components"]["tracking"], torch.exp(-(err / 0.5) ** 2))
        torch.testing.assert_close(sum(extras["reward_components"].values()), rewards)
        second, rewards, done, extras = env.step(action)
        assert done.all()
        assert torch.all(second["policy"][:, 18:24] == 0)
        torch.testing.assert_close(extras["final_obs"]["policy"][:, 18:24], action)
        torch.testing.assert_close(extras["log"]["Motion/command_speed"], obs["policy"][:, 17])
        torch.testing.assert_close(extras["reward_components"]["action_rate"], torch.zeros(2))
        torch.testing.assert_close(sum(extras["reward_components"].values()), rewards)
        logs = extras["log"]
        torch.testing.assert_close(
            sum(logs[f"Motion/{key}_contact_fraction"] for key in ("no_foot", "right_only", "left_only", "both")),
            torch.ones(2),
        )
    finally:
        env.close()


def test_all_walk_rewards_match_actual_physics():
    from envs.walker2d_metrics import Walker2dContactInfo, Walker2dWalkConfig

    cfg = Walker2dWalkConfig(tracking_reward_weight=1, action_rate_weight=0.05,
                             torso_pitch_weight=0.2, torso_angular_velocity_weight=0.1,
                             height_weight=0.3, gait_weight=0.4)
    env = Walker2dContactInfo(gym.make("Walker2d-v5", forward_reward_weight=0),
                             vertical_velocity_weight=0.1, walk=cfg)
    try:
        obs, _ = env.reset(seed=42)
        assert env.observation_space.contains(obs)
        action = np.full(6, 0.5, dtype=np.float32)
        next_obs, total, _, _, info = env.step(action)
        assert env.observation_space.contains(next_obs)
        d = env.unwrapped.data
        assert info["reward_vertical"] == pytest.approx(-0.1 * d.qvel[1]**2)
        assert info["reward_torso_pitch"] == pytest.approx(-0.2 * d.qpos[2]**2)
        assert info["reward_torso_angular_velocity"] == pytest.approx(-0.1 * d.qvel[2]**2)
        assert info["reward_height"] == pytest.approx(-0.3 * (d.qpos[1]-1.2)**2)
        assert info["reward_gait"] == pytest.approx(-0.4 * (1-info["gait_match"]))
        assert total == pytest.approx(sum(v for k,v in info.items() if k.startswith("reward_")))
    finally:
        env.close()


def test_disabled_walk_options_preserve_baseline_exactly():
    original = GymnasiumVecEnvWrapper("Walker2d-v5", 2, seed=42, max_episode_steps=4)
    explicit = GymnasiumVecEnvWrapper("Walker2d-v5", 2, seed=42, max_episode_steps=4,
                                     walk=dict(tracking_reward_weight=0, gait_weight=0))
    try:
        for _ in range(8):
            action = torch.full((2, 6), .4)
            l, lr, ld, _ = original.step(action)
            r, rr, rd, _ = explicit.step(action)
            torch.testing.assert_close(l["policy"], r["policy"], atol=0, rtol=0)
            torch.testing.assert_close(lr, rr, atol=0, rtol=0)
            assert torch.equal(ld, rd)
    finally:
        original.close()
        explicit.close()



def test_observations_can_stay_constant_during_ablation():
    env = GymnasiumVecEnvWrapper("Walker2d-v5", 1, seed=42, walk=dict(
        tracking_reward_weight=2, observe_previous_action=True, observe_gait_phase=True,
    ))
    try:
        assert env.get_observations()["policy"].shape == (1, 26)
        obs, _, _, extras = env.step(torch.ones(1, 6) * 0.5)
        assert "Motion/gait_match" in extras["log"]
        assert "gait" not in extras["reward_components"]
        assert "action_rate" not in extras["reward_components"]
        torch.testing.assert_close(obs["policy"][:, 18:24], torch.full((1, 6), 0.5))
    finally:
        env.close()


def test_walker2d_tracking_camera_follows_torso_without_display():
    from types import SimpleNamespace
    import mujoco
    from envs.gymnasium_vec_env import configure_walker2d_tracking_camera

    # Do not open a GUI in the test environment. Use real MuJoCo scene updates
    # to verify that the same camera configuration tracks the body.
    env = gym.make("Walker2d-v5")
    try:
        env.reset(seed=42)
        configure_walker2d_tracking_camera(env)
        unwrapped = env.unwrapped
        model, data = unwrapped.model, unwrapped.data
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        renderer = unwrapped.mujoco_renderer
        renderer.viewer = SimpleNamespace(cam=cam)
        renderer._set_cam_config()
        assert cam.type == mujoco.mjtCamera.mjCAMERA_TRACKING
        assert cam.trackbodyid == model.body("torso").id

        scene = mujoco.MjvScene(model, maxgeom=1000)
        opt = mujoco.MjvOption()
        for _ in range(100):
            mujoco.mjv_updateScene(model, data, opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL, scene)
        initial_x = float(cam.lookat[0])
        data.qpos[0] += 10
        mujoco.mj_forward(model, data)
        for _ in range(100):
            mujoco.mjv_updateScene(model, data, opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL, scene)
        assert cam.lookat[0] - initial_x == pytest.approx(10, abs=0.05)
    finally:
        env.close()
