# RSL-RL Learning

在 Mac（Apple Silicon）上学习和实践 RSL-RL v6.1.0 的小型项目。先用 Pendulum 跑通训练闭环，再切换到 MuJoCo Walker2d。目标是理解框架并为 Isaac Lab 做准备。

项目使用 RSL-RL 官方 PPO，实现一个 Gymnasium 到 VecEnv 的适配器。CPU 默认运行，无需 CUDA、Isaac Sim 或云 GPU。

## 1. 安装

建议使用 Python 3.11 或 3.12，并创建独立的虚拟环境。

```bash
git clone https://github.com/vtonto/rsl-rl-learning.git
cd rsl-rl-learning
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -c "import torch; from importlib.metadata import version; print(torch.__version__, version('rsl-rl-lib'), version('gymnasium'))"
```

如只安装了 Python 3.12，将 `python3.11` 换为 `python3.12`。RSL-RL 固定为 6.1.0，Gymnasium 固定为 1.2.3，以便复现源码接口。PyTorch 由 RSL-RL 的依赖约束安装（>=2.6）。

Linux CPU 环境也可先安装 CPU 版 PyTorch，再安装 requirements：

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.6,<3'
python -m pip install -r requirements.txt
```

## 2. 按顺序实践

### Step 1 — 先理解 VecEnv 并运行测试

打开 [envs/gymnasium_vec_env.py](envs/gymnasium_vec_env.py)，读构造函数、`_to_obs()`、`get_observations()` 和 `step()`。测试验证 Shape、独立 Reset、终止与截断、动作限幅及旧观测的内存安全。

```bash
python -m pytest tests/test_vec_env.py -v
```

读完适配器后看 [docs/source_map.md](docs/source_map.md)，将接口与 Day 1–5 的源码对应起来。

### Step 2 — Pendulum smoke test

先执行两轮训练，确认采样、GAE、PPO Update 和 Checkpoint 都能正常运行。

```bash
python train.py --task pendulum --num-envs 4 --steps-per-env 8 --iterations 2 --run-dir logs/pendulum-smoke
```

这次总计 64 条 transition（4 × 8 × 2），每轮有 20 次 Optimizer Step。如此少的训练数据不会让策略学会摆起倒立摆。

### Step 3 — 加载 Checkpoint 独立评估

```bash
python play.py --checkpoint logs/pendulum-smoke/last.pt --episodes 3
```

这个脚本使用独立的新环境，加载 Actor 和训练好的 Observation Normalizer，默认用高斯均值输出确定性动作，统计未修正的环境 Reward 和实际 Episode Length。

你可以加上 `--render` 观看倒立摆。无显示设备时请省略这个选项。macOS 上如果 MuJoCo 人工渲染需要主线程环境，可尝试使用 MuJoCo 安装提供的 `mjpython`，先确保它属于当前虚拟环境。

### Step 4 — 正式训练 Pendulum

```bash
python train.py --task pendulum --run-dir logs/pendulum-baseline
```

默认 16 个环境，每轮每环境 64 步，300 轮训练，总计 307,200 条 transition。先看奖励是否有改善，再加载模型观察摆起和保持平衡的能力。训练是否收敛需要实际观察，默认超参数没有针对任务做性能优化。

```bash
python play.py --checkpoint logs/pendulum-baseline/last.pt --episodes 10
python play.py --checkpoint logs/pendulum-baseline/last.pt --episodes 3 --render
```

### Step 5 — 切换到 Walker2d

```bash
python train.py --task walker2d --num-envs 4 --steps-per-env 8 --iterations 2 --run-dir logs/walker2d-smoke
python play.py --checkpoint logs/walker2d-smoke/last.pt --episodes 2
```

确认接口之后，可以进行一段较短的训练。例如 100 轮。

```bash
python train.py --task walker2d --iterations 100 --run-dir logs/walker2d-short
python play.py --checkpoint logs/walker2d-short/last.pt --episodes 5
```

再根据运行耗时、奖励与实际步态决定是否运行默认的 1000 轮。16 个环境使用 SyncVectorEnv 的同步串行物理步进，神经网络仍然批量计算。CPU 实验的目标是理解框架，没必要追求出色的步态。

### Step 6 — 训练日志

```bash
tensorboard --logdir logs
```

打开 TensorBoard 输出的本地地址。重点看：

| 指标 | 解释 |
|---|---|
| Training/mean_reward | 最近完成的 Episode 的平均累计原始奖励 |
| Training/mean_episode_length | 最近完成的 Episode 的平均步数 |
| Loss/value | Critic 损失 |
| Loss/surrogate | Actor 的 PPO 代理损失 |
| Loss/entropy | 负熵损失（注意符号） |
| Optimizer/learning_rate | 基于 KL 调整后的学习率 |
| Model/mean_policy_std | 策略的平均动作标准差 |

Smoke test 可能没有完整 Episode，此时奖励和 Episode Length 的日志可能还未出现。

每次训练会保存 config.yaml、TensorBoard events、周期性 model_*.pt 和最终 last.pt。用 `--run-dir` 指定新目录，避免覆盖之前的实验。若不指定，会在 logs 下自动创建时间戳目录。

### Step 7 — Resume（可选）

```bash
python train.py --resume logs/pendulum-baseline/last.pt --iterations 100 --run-dir logs/pendulum-resumed
```

加载与 Checkpoint 同目录的 config.yaml，恢复 Actor、Critic、Optimizer、Normalizer 和 Iteration 编号，再训练额外 100 轮。Gymnasium 物理状态与随机数状态会重新初始化，因此它不是逐步精确复现原运行。

只加载自己训练或确认可信的 Checkpoint。RSL-RL 的加载函数使用 torch.load(weights_only=False)。

## 3. 文件结构

| 文件 | 作用 |
|---|---|
| envs/gymnasium_vec_env.py | VecEnv、TensorDict、动作映射、Reset、Timeout |
| configs/pendulum.yaml | 倒立摆任务与 PPO 参数 |
| configs/walker2d.yaml | Walker2d 任务与 PPO 参数 |
| common.py | YAML 配置、随机种子和基础检查 |
| train.py | Runner 创建、训练、Checkpoint 保存与恢复 |
| play.py | 独立评估和可选渲染 |
| tests/test_vec_env.py | 环境接口测试 |
| tests/test_training.py | 两种任务的短训练与加载评估、Resume 测试 |
| docs/source_map.md | Day 1–5 源码对应关系与练习 |

## 4. 关键处理约定

- Observation 使用 TensorDict(`policy`)，Actor 与 Critic 当前共享观测来源，各自维护网络参数和归一化统计量。
- Gymnasium SAME_STEP 模式负责独立 Reset。Done 环境返回的 obs 是新 Episode 的初始观测；extras 中保留 Reset 前的 final_obs。
- `dones = terminated | truncated`，`time_outs = truncated & ~terminated`。同时摔倒和超时的样本按真正终止处理。
- 本项目使用官方 PPO v6.1.0，保持其 Timeout 的 Reward Bootstrap 近似，即 γ V(s_t)。理论上更精确的截断处理使用 Reset 前最终状态的 V(s_{t+1})。适配器提供 final_obs 以供观察，官方 PPO 此处仍不使用它。
- 原始高斯动作由 PPO 保存，环境端使用 Box 上下限限制实际动作；该映射不会原地修改历史动作。
- Gymnasium 的 TimeLimit 维护自身步数，不启用 Runner 的随机 Episode 长度初始化。
- 不修改 RSL-RL 核心算法，不依赖 GPU，不包含 SAC 或复杂机器人任务扩展。

## 5. 完整验证

```bash
python -m pytest -v
```

集成测试包含 Pendulum 和 Walker2d 的短训练、保存、独立加载评估，以及继续训练。测试验证接口与训练闭环，不要求策略收敛。

### 本次实际验证记录

在 Linux + CPU、Python 3.12、PyTorch 2.16.0+cpu、RSL-RL 6.1.0、Gymnasium 1.2.3 环境中：

- 9 项 pytest 全部通过，依赖检查通过。
- Pendulum 与 Walker2d 各完成两轮 Smoke Test，并成功加载 Checkpoint 独立评估。
- Pendulum 默认 300 轮训练跑通（307,200 transitions，训练 seed=42）。使用相同评估 seed=1000 各测试 5 个 Episode，Smoke Test 模型平均回报约 -1105.61，正式训练模型平均回报约 -285.10；后者仍有失败回合。因此这只是可用的学习基线，不能据此宣称稳定收敛。
- Mac 实机运行与 GUI 渲染尚未验证；Walker2d 未做完整收敛训练。

## 6. 学习完成标准

- [ ] 能解释适配器如何在 Gymnasium 和 RSL-RL 之间转换数据。
- [ ] 能说清 Obs、Action、Reward、Done、Timeout 的 Shape 以及 Reset 时机。
- [ ] 能修改配置切换任务并运行训练。
- [ ] 能从 Checkpoint 加载确定性策略，并独立评估完整 Episode。
- [ ] 能结合实际奖励与运动表现分析训练曲线。

参考：[RSL-RL v6.1.0](https://github.com/leggedrobotics/rsl_rl/tree/v6.1.0)、[Gymnasium Vector API](https://gymnasium.farama.org/api/vector/)、[Gymnasium Pendulum](https://gymnasium.farama.org/environments/classic_control/pendulum/)、[Gymnasium Walker2d](https://gymnasium.farama.org/environments/mujoco/walker2d/)。
