# 从 Day 1–5 源码到项目实践

这个项目可以作为源码学习的验证平台。建议按照下面的顺序逐个理解函数，暂时不用重新写一套 PPO。

## Day 6 — 环境适配器和训练入口

先打开 envs/gymnasium_vec_env.py。

| 方法 | 需要理解的要点 |
|---|---|
| `__init__()` | N 个环境如何创建；为何先 Reset；怎样获得动作维数及时间上限 |
| `_to_obs()` | NumPy 转 Torch；TensorDict.batch_size 为什么是 [N] |
| `get_observations()` | 只返回当前观测，不推进仿真 |
| `step()` | Action 限幅、同步推进、Done/Timeout、Reset、旧观测保持不变 |

例如，16 个 Walker2d 环境与默认观测配置：

| 数据 | Shape |
|---|---|
| observations["policy"] | (16, 17) |
| actions | (16, 6) |
| rewards | (16,) |
| dones | (16,) |
| extras["time_outs"] | (16,) |
| episode_length_buf | (16,) |

对 Pendulum 则分别是 3 维观测和 1 维动作。Pendulum-v1 的观测是 cos(θ)、sin(θ)、角速度，动作是力矩。

在 Python 交互环境中试一下：

```python
import torch
from envs import GymnasiumVecEnvWrapper

env = GymnasiumVecEnvWrapper("Pendulum-v1", num_envs=3, max_episode_steps=2)
try:
    old_obs = env.get_observations()
    print(old_obs)
    actions = torch.zeros(3, 1)
    for _ in range(3):
        obs, rewards, dones, extras = env.step(actions)
        print("obs:", obs["policy"].shape)
        print("rewards:", rewards)
        print("dones:", dones)
        print("time_outs:", extras["time_outs"])
        print("episode lengths:", env.episode_length_buf)
finally:
    env.close()
```

第二次 step() 应发生 TimeLimit 截断。自动 Reset 后，计数器回到零，并返回下一 Episode 的初始观测。

## Day 1–5 对应源码

| 已学习模块 | RSL-RL v6.1.0 文件 | 本项目中的使用入口 |
|---|---|---|
| Day 1 Runner | runners/on_policy_runner.py | train.py |
| Day 2 VecEnv | env/vec_env.py | envs/gymnasium_vec_env.py |
| Day 3 Model 与 Distribution | models/mlp_model.py、modules/distribution.py | configs/*.yaml |
| Day 4 RolloutStorage | storage/rollout_storage.py | Runner 内部初始化、采样时写入 |
| Day 5 PPO | algorithms/ppo.py | runner.learn() |

数据流：

```mermaid
flowchart TD
    A["Gymnasium task"] --> B["VecEnv + TensorDict"]
    B --> C["OnPolicyRunner / PPO"]
    C --> D["Actor / Critic"]
    D --> E["RolloutStorage"]
    E --> F["GAE + Returns"]
    F --> G["PPO Mini-batch Update"]
    G --> D
    D -->|Actions| B
```

查看 configs/pendulum.yaml。RSL-RL 根据返回的 Observation 和 num_actions 自动确定 MLP 输入输出维度。Actor 使用 GaussianDistribution，Critic 默认直接输出标量。

## Day 7 — 观察一轮训练

默认 Pendulum 配置：

| 参数 | 数值 |
|---|---:|
| N / num_envs | 16 |
| T / num_steps_per_env | 64 |
| Rollout batch size | 1,024 |
| num_mini_batches | 4 |
| Mini-batch size | 256 |
| num_learning_epochs | 5 |
| 每轮优化器更新次数 | 20 |

第一轮 Rollout 使用初始化的 Actor、Critic 与归一化统计量。GAE 使用整轮数据计算 Return 和 Advantage。PPO Update 期间，旧动作、旧概率分布参数与训练目标保存固定值，每次 Mini-batch 重新前向计算当前网络的输出。

PPO Update 结束后，RSL-RL 合入本轮原始 Observation 更新累计统计量，清空 RolloutStorage 写入索引。尚未结束的 Episode 延续到下一轮采样。

可按需在本地安装的 RSL-RL 源码中设置断点：

```bash
python -c "import rsl_rl; print(rsl_rl.__file__)"
```

依次观察：

1. `OnPolicyRunner.learn()` 中第一次 `alg.act(obs)`。
2. `PPO.process_env_step()` 的 Reward、Done 和 Timeout。
3. `RolloutStorage.add_transition()` 的 step 及 Tensor Shape。
4. `PPO.compute_returns()` 中 Last Value、Delta、Advantage。
5. `PPO.update()` 中 Batch、Ratio、KL 与 Loss。
6. `self.optimizer.step()` 前后网络参数的变化。
7. `update_normalization()` 与 `storage.clear()`。

调试时使用少量环境、少量步数和 1–2 轮 Iteration。无需使用真实训练规模。

## 推荐的对照实验

一次只修改一个配置，使用相同 Seed 并保存各自的运行目录。

- 固定 16 个环境，将每环境采样步数从 64 改为 128，理解 Rollout 大小。
- 修改 num_mini_batches，观察每批样本数量和 Optimizer Step 次数。
- 将 schedule 从 adaptive 改为 fixed，观察 learning_rate 曲线。
- 通过独立评估对比启用和关闭 observation normalization。
- 对照之前手写 Walker2d PPO，比较采样、GAE、Update 和 Checkpoint 的组织方式。

多环境 CPU 采样和训练速度受到本机性能、环境复杂程度与线程数影响。用实际运行结果决定后续是否增加规模。
