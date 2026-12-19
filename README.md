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

Walker2d 的 `--render` 默认使用跟随躯干的 MuJoCo tracking camera，不影响训练或评估结果。鼠标可调整视角和缩放；如果手动按 Tab 切换视角，可切到模型自带的 `track` 相机。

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

#### Walker2d 专用诊断面板

默认 Walker2d 配置会额外记录以下标量，横坐标仍是 PPO iteration：

| 指标 | 统计口径 / 含义 |
|---|---|
| Reward/forward | 当前 rollout 每步平均前进奖励（默认等于 x 方向速度） |
| Reward/survive | 当前 rollout 每步平均存活奖励 |
| Reward/ctrl | 当前 rollout 每步平均控制惩罚（负数） |
| Reward/vertical | 自定义竖直速度平方惩罚，默认关闭（为 0） |
| Reward/total | 当前 rollout 所有环境、所有步的平均环境奖励，等于所有启用奖励项之和 |
| EpisodeReward/forward、survive、ctrl、vertical | 最近 100 个已结束 Episode（不足 100 则用已有记录）的分项累计奖励平均，所有启用分项相加等于 Training/mean_reward |
| Motion/forward_velocity | 当前 rollout 平均水平前进速度（m/s） |
| Motion/abs_vertical_velocity | 当前 rollout 平均竖直速度绝对值（m/s），帮助观察上下跳动 |
| Motion/no_foot_contact_fraction | 当前 rollout 无任意足部与地面接触的环境步比例（0–1）；不等同于严格腾空，因为可能有其他身体部位触地 |
| Action/saturation_fraction | 当前 rollout 所有动作维度中，应用动作达到上下限的比例（0–1） |
| Action/mean_abs_applied_action | 当前 rollout 限幅后动作的平均绝对值（默认动作范围为 −1 到 1） |
| Optimizer/kl_final | 更新完成（含归一化更新）后完整 rollout 的 KL(old \|\| final)，fixed/adaptive 均记录 |
| Optimizer/kl_mean | 当前 PPO update 中 adaptive scheduler 实际计算的各 mini-batch KL 均值的平均 |
| Optimizer/kl_max_minibatch | 当前 PPO update 中最大的 mini-batch 平均 KL（不是单样本最大值） |

例如，默认 16 个环境 × 64 步，每个 Reward 指标在每轮对 1024 个 transition 求平均。EpisodeReward 则按完整回合累计，统计窗口不同；它与 Training/mean_reward 的关系应在关闭 TensorBoard smoothing 时核对。奖励包含 Gymnasium 原生分项与可选的运动质量/速度跟踪/步态奖励，不含 PPO 的 timeout bootstrap 修正。脚部接触信息在 same-step reset 前采集，避免将下一回合初始状态误记为上一回合终止状态。

默认设置下新增记录不改变训练奖励、PPO 损失、动作采样、优化器或默认超参数。默认 adaptive 调度记录实际 KL；fixed 调度不计算这个 KL，因此两个 mini-batch KL 图不出现，但仍有 kl_final。使用旧自定义 Walker2d YAML 或按旧 checkpoint 的配置恢复训练时，如需完整诊断，复制默认配置中的 `runner.actor.class_name: diagnostics.ObservedMLPModel` 和 `runner.algorithm.class_name: diagnostics.ObservedPPO`（仅替换原本使用 MLPModel/PPO 的配置，其他参数保留）。模型参数结构不变。历史 TensorBoard events 不会补出过去未采集的指标。

建议先运行短实验确认指标出现，再运行 2000 轮基线：

```bash
python train.py --task walker2d --iterations 10 --run-dir logs/walker2d-metrics-smoke
python train.py --task walker2d --iterations 2000 --run-dir logs/walker2d-adaptive-2000-metrics
```

观察 mean_reward 是否主要由存活时间增长推动，还是每步 forward reward 也在提高；结合竖直速度和足地接触比例分析跳跃步态；结合 KL、学习率和动作饱和比例判断更新幅度与控制输出。指标无法独立证明步态自然或策略收敛，仍需实际渲染及独立评估。

#### Walker2d 奖励参数实验

可直接通过命令行修改奖励权重，或复制 `configs/walker2d.yaml`，编辑其中的 `environment` 段。命令行优先于 YAML，最终使用的全部配置会保存在运行目录的 config.yaml 中；play.py 默认读取该文件。

| YAML (`environment`) | CLI | 默认值 | 含义 |
|---|---|---:|---|
| forward_reward_weight | --forward-reward-weight | 1.0 | 水平前进速度奖励权重 |
| healthy_reward | --healthy-reward | 1.0 | 健康状态每步奖励 |
| ctrl_cost_weight | --ctrl-cost-weight | 0.001 | 限幅后动作平方和的惩罚权重 |
| vertical_velocity_weight | --vertical-velocity-weight | 0.0 | 附加的竖直速度平方惩罚权重 |

前三项由 Gymnasium 原生 Walker2d 处理；第四项由项目 wrapper 在 reset 前使用实际竖直速度计算 `-weight * v_z**2`，默认关闭，不改变原始基线。新指标 Reward/vertical 和 EpisodeReward/vertical 分别记录每步及回合累计惩罚。

```bash
# 控制惩罚实验：从头训练，其他参数保持基线不变
python train.py --task walker2d --iterations 2000 --ctrl-cost-weight 0.01 --run-dir logs/walker2d-ctrl-0.01
python train.py --task walker2d --iterations 2000 --ctrl-cost-weight 0.05 --run-dir logs/walker2d-ctrl-0.05
python train.py --task walker2d --iterations 2000 --ctrl-cost-weight 0.1 --run-dir logs/walker2d-ctrl-0.1

# 查看 0.05 实验的确定性策略
python play.py --checkpoint logs/walker2d-ctrl-0.05/last.pt --episodes 10
python play.py --checkpoint logs/walker2d-ctrl-0.05/last.pt --episodes 3 --render

# 控制惩罚选定后，再单独增加竖直速度惩罚（示例，非已验证最优值）
python train.py --task walker2d --iterations 2000 --ctrl-cost-weight 0.05 --vertical-velocity-weight 0.1 --run-dir logs/walker2d-ctrl-0.05-vz-0.1
```

实验应固定训练轮数、环境数量、随机种子和 PPO 参数。改变奖励权重后不能直接以不同定义的总 reward 排名；重点比较实际前进速度、存活时间、动作饱和比例、竖直速度、足地接触比例和渲染步态。不要用 resume 跑上述从头训练的对照实验。

#### 速度跟踪、步态和学习率实验

新增 [Walker2d 正常行走实验手册](docs/walker2d_locomotion_experiments.md)，包含奖励公式、逐项可开关的权重、单变量实验命令、固定/随机速度指令训练、checkpoint 评估和固定/自适应学习率对比。
- `configs/walker2d.yaml`：旧基线不变。
- `configs/walker2d-tracking.yaml`：1 m/s 跟踪基线。
- `configs/walker2d-walk.yaml`：综合步态候选配方（没有完整收敛验证）。
- 新配置预先包含上一动作和步态相位，便于改变权重时保持模型输入维度不变；旧 17 维 checkpoint 不能直接加载到 26 维网络。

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
| envs/walker2d_metrics.py | Walker2d 原始奖励、动作与接触诊断 |
| diagnostics.py | 继承官方 PPO/MLP，添加 EpisodeReward 与 adaptive KL 日志 |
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

集成测试包含 Pendulum 和 Walker2d 的短训练、保存、独立加载评估，以及继续训练。新增测试核对 Walker2d reset 前的指标、奖励分解恒等式、TensorBoard 标量和相同 seed 下诊断前后的模型参数一致性。测试验证接口与训练闭环，不要求策略收敛。

### 本次实际验证记录

在 Linux + CPU、Python 3.12、PyTorch 2.16.0+cpu、RSL-RL 6.1.0、Gymnasium 1.2.3 环境中：

- 初版 9 项 pytest 全部通过，依赖检查通过；新增 Walker2d 诊断后，13 项 pytest 全部通过（包含 adaptive/fixed 两种调度下模型参数完全一致的对照测试）；开放奖励权重后，19 项 pytest 全部通过，另完成 CLI 覆盖权重、配置保存及独立评估的 smoke test。新增速度指令、步态和动作质量奖励之后，24 项 pytest 全部通过，并完成综合配置 fixed 学习率下短训练与指定速度独立评估；未执行完整收敛训练。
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
