# Pendulum 倒立摆 PPO 调参流程手册

**适用项目**：vtonto/rsl-rl-learning（RSL-RL 6.1.0，Gymnasium 1.2.3）  
**目标**：在 Mac 上独立完成训练、观察、分析、调参、评估的闭环，找到能够从多数随机初始状态摆起并保持稳定的策略。无需修改 PPO 源码，无需 GPU。

## 0. 实验规则

1. 先保留已有的 `logs/pendulum-baseline` 及其 `config.yaml`（本次实际使用的参数）。
2. 每次实验只改变一个因素。对照实验从头训练，使用相同训练 seed、环境数量和采样规模。
3. 每次使用不同的 `--run-dir`。项目会拒绝覆盖既有目录；需要重跑时换一个新目录名即可。
4. 训练期间的 Mean Reward 用于观察趋势；是否真正训练好，以固定策略的独立评估和实际运动表现为准。
5. 用相同的评估 seed=1000、20 个 Episode 筛选配置与 Checkpoint，最终用未参与选择的 seed=2000、30 个 Episode 验证。不要反复针对验证 seed 调参。

本手册的参数是有目的的试验值，不是针对 Pendulum 调优得到的保证收敛参数。

## 1. 准备实验环境

在 Mac 的第一个终端执行：

```bash
cd ~/Documents/rsl-rl-learning
source .venv/bin/activate
ls logs/pendulum-baseline
```

确认有 `config.yaml`、`last.pt` 和 `model_*.pt`。如果之前只有 smoke test，则先运行一次正式基准训练（若目录已经存在，不要重复执行）：

```bash
python train.py --task pendulum --seed 42 --iterations 300 \
  --run-dir logs/pendulum-baseline
```

在第二个终端启动 TensorBoard：

```bash
cd ~/Documents/rsl-rl-learning
source .venv/bin/activate
tensorboard --logdir logs --port 6006
```

浏览器打开 http://localhost:6006 。使用 Scalars 面板的 Step 横坐标，在 Runs 中选择要比较的实验。Smoothing 可先设为约 0.6，需要检查局部变化时调为 0。

### 需要保持一致的参数

| 参数 | 基准值 |
|---|---:|
| 训练 seed | 42 |
| num_envs | 16 |
| num_steps_per_env | 64 |
| Rollout size | 1024 |
| num_learning_epochs | 5 |
| num_mini_batches | 4 |
| 每轮 Optimizer Step | 20 |
| gamma / lam | 0.99 / 0.95 |
| clip_param | 0.2 |
| 初始 learning_rate | 0.0003 |
| schedule | adaptive |
| desired_kl | 0.01 |
| entropy_coef | 0.001 |
| Actor init_std | 0.8 |
| Actor/Critic obs_normalization | true |
| max_episode_steps | 200 |

## 2. 实验 A：复盘现有 Baseline（先不调参）

### A1. 对照训练曲线

TensorBoard 选择 `pendulum-baseline`，记录以下指标。

| 指标 | 观察问题 |
|---|---|
| Training/mean_reward | 上升、平台还是回落？最佳点和最后阶段的奖励相差多少？ |
| Loss/value | 与 Reward 退化是否同时出现异常升高？ |
| Model/mean_policy_std | 探索是否过早变小？后期是否突然增大？ |
| Loss/entropy | 负熵损失是否与 Std 的变化一致？ |
| Optimizer/learning_rate | 是否频繁变化，是否长时间达到上限 0.01？ |
| Loss/surrogate | 是否在零附近波动或出现异常尖峰？不能把其大小直接等同于策略性能。 |
| Performance/steps_per_second | 比较训练效率。 |
| Training/mean_episode_length | Pendulum 固定 200 步，不能用于判断是否学会平衡。 |

### A2. 独立评估中间 Checkpoint

在训练终端依次运行：

```bash
for i in 0 50 100 150 200 250 299; do
  echo "===== Checkpoint iteration $i ====="
  python play.py --checkpoint "logs/pendulum-baseline/model_${i}.pt" \
    --episodes 20 --seed 1000
done
```

如果因保存间隔不同而缺少某个文件，跳过该文件或替换为实际存在的模型。记录每个模型的 Mean reward、最差回合奖励以及奖励不低于 -300 的回合数。根据同一评估 seed 的结果选择最好模型（不是只看训练 Reward 的最高点）。

之前 Linux CPU 实验的参考值：

| Checkpoint | 独立评估平均奖励 | Reward ≥ -300 的回合数 |
|---|---:|---:|
| model_0.pt | -1310.89 | 0/20 |
| model_50.pt | -929.12 | 0/20 |
| model_100.pt | -252.39 | 14/20 |
| model_150.pt | -185.27 | 16/20 |
| model_200.pt | -194.78 | 15/20 |
| model_250.pt | -604.65 | 10/20 |
| model_299.pt | -534.74 | 12/20 |

注意：你的 Mac 的结果不一定相同。这只是先前真实实验的对照参考。

### A3. 渲染对比

以 150 轮模型和最终模型为例（可以替换成 A2 选出的最好模型）：

```bash
python play.py --checkpoint logs/pendulum-baseline/model_150.pt \
  --episodes 5 --seed 1000 --render

python play.py --checkpoint logs/pendulum-baseline/last.pt \
  --episodes 5 --seed 1000 --render
```

重点观察：能否从下方摆起？是否出现反复大幅振荡？摆起后能否保持竖直？失败是否集中于某些初始角度或速度？

## 3. 实验 B：固定学习率（第一优先级）

**假设**：自适应学习率变化幅度较大，可能导致后期更新不稳定。固定较小学习率也可能减慢学习。这是待验证的假设，不是已知结论。

复制基准的实际配置：

```bash
cp -n logs/pendulum-baseline/config.yaml configs/pendulum-fixed-3e-4.yaml
nano configs/pendulum-fixed-3e-4.yaml
```

在 `runner.algorithm` 的原有缩进位置，仅修改：

```yaml
schedule: fixed
```

确认 `learning_rate: 0.0003` 未变；`desired_kl` 可以保留，fixed 模式不会使用它调整学习率。不要替换整个 algorithm 配置块。nano 中 Ctrl+O、Enter 保存，Ctrl+X 退出。

运行 300 轮：

```bash
python train.py --config configs/pendulum-fixed-3e-4.yaml \
  --iterations 300 --seed 42 --run-dir logs/pendulum-fixed-3e-4-300
```

TensorBoard 同时选中 A 与 B。重点比较 Reward、Value Loss、Learning Rate。B 的学习率应始终是 0.0003。

```bash
for i in 50 100 150 200 250 299; do
  echo "===== Fixed LR iteration $i ====="
  python play.py --checkpoint "logs/pendulum-fixed-3e-4-300/model_${i}.pt" \
    --episodes 20 --seed 1000
done
```

**结果判断**

- B 的最终奖励更好、曲线回落更小：固定学习率是值得保留的候选方案，但需要多 seed 验证。
- B 的奖励还在上升但尚未达到 A：可能学习速度较慢，进入实验 C。
- B 在 300 轮内完全没有明显改善：先核对配置和学习率曲线，再考虑实验 C。不要同时修改熵、网络和 Rollout。

## 4. 实验 C：延长训练时间（保持参数不变）

分别把 A 和 B 从头运行到 1000 轮，比较相同的采样预算（1,024,000 transitions）。训练预算本身不是算法参数，不要同时修改其他参数。

```bash
python train.py --config logs/pendulum-baseline/config.yaml \
  --iterations 1000 --seed 42 --run-dir logs/pendulum-adaptive-1000

python train.py --config configs/pendulum-fixed-3e-4.yaml \
  --iterations 1000 --seed 42 --run-dir logs/pendulum-fixed-3e-4-1000
```

为了公平比较，可对两组在同样的 Checkpoint 网格上评估。下面每组评估 7 个模型：

```bash
for run in pendulum-adaptive-1000 pendulum-fixed-3e-4-1000; do
  for i in 150 300 450 600 750 900 999; do
    echo "===== $run / $i ====="
    python play.py --checkpoint "logs/$run/model_${i}.pt" \
      --episodes 20 --seed 1000
  done
done
```

如果在早期已达到满意效果，不必运行到更大规模。要比较 1000 轮训练效果时，两组都应完成 1000 轮。

关注：Adaptive 是否更快达到较高奖励但容易回落？Fixed 是否更平稳但需要更多采样？好的中间模型能否在后期仍保持表现？

**不要用 resume 作为严格对照**：resume 恢复模型和优化器等状态，但 Gymnasium 环境和随机数状态会重新初始化。可以用于继续探索，不能保证与不间断训练逐步一致。

## 5. 实验 D（可选）：固定学习率大小

只有当 B/C 结果显示 3e-4 的 Fixed 方案有希望但训练偏慢，或者需要研究学习率敏感性时才做。

```bash
cp -n configs/pendulum-fixed-3e-4.yaml configs/pendulum-fixed-1e-3.yaml
nano configs/pendulum-fixed-1e-3.yaml
```

仅将 `runner.algorithm.learning_rate` 修改为 `0.001`，继续保持 `schedule: fixed`。

```bash
python train.py --config configs/pendulum-fixed-1e-3.yaml \
  --iterations 1000 --seed 42 --run-dir logs/pendulum-fixed-1e-3-1000
```

按照 C 的相同 Checkpoint 网格和评估 seed 比较。若 1e-3 更快但后期退化明显，说明较大更新步长可能存在稳定性代价；若其表现更好，继续验证，不要预设结论。

## 6. 实验 E（可选）：按实际现象调参

先选择 A–D 中最有希望的一组作为新的参考。一次只测试下表的一项，其余参数保持一致；每个实验使用相同采样预算和 seed。

| 观察现象 | 可以尝试 | 研究目的 |
|---|---|---|
| Std 过早降得很小、许多初始状态仍无法摆起 | entropy_coef: 0.001 → 0.005 | 增强熵奖励，观察是否改善探索 |
| 训练后期动作仍非常随机，但确定性评估表现不错 | entropy_coef: 0.001 → 0.0001 | 检验较低熵奖励是否有助于稳定控制 |
| 策略更新波动很强 | clip_param: 0.2 → 0.1 | 比较更强的 PPO Ratio 截断（并非硬性 KL 约束） |
| 希望理解归一化影响 | Actor 和 Critic obs_normalization 同时从 true 改为 false | 对照这一项机制，不与其他改动混合 |

上表假设参考配置仍具有列出的起始值。若起始值已变，先记录实际参数；熵奖励与 Std 的关系不是一对一控制，改变参数不保证发生预期现象。

Rollout size、GAE lambda、网络规模属于后续专题。暂时不要一口气调整所有参数。

## 7. 最终验证：确定是否真的训练好了

### 7.1 候选配置复现

使用自己选择的最佳配置重新训练两次，训练 seed 分别为 43 与 44。以下以 fixed 3e-4、1000 轮为例；如果最终选择了其他配置，替换配置和轮数：

```bash
python train.py --config configs/pendulum-fixed-3e-4.yaml \
  --iterations 1000 --seed 43 --run-dir logs/pendulum-selected-seed43

python train.py --config configs/pendulum-fixed-3e-4.yaml \
  --iterations 1000 --seed 44 --run-dir logs/pendulum-selected-seed44
```

使用 seed=1000 的相同评估流程检查复现。至少评估主要阶段及最终模型，避免仅挑选一个偶然好的结果。

### 7.2 独立验证

锁定候选 Checkpoint 后，再使用未参与选择的 seed=2000。以下以 fixed 3e-4 的最终模型为例，将路径替换为你锁定的实际模型：

```bash
python play.py --checkpoint logs/pendulum-fixed-3e-4-1000/last.pt \
  --episodes 30 --seed 2000
```

再分别评估 seed43/44 训练的锁定模型，同样使用 30 个 Episode 和 seed=2000。在观察验证结果前选好模型，不根据这个 seed 再筛选最优 Checkpoint。

**阶段性学习完成标准（非官方解决标准）**

- 平均 Episode 回报达到约 -200 或更好。
- 至少 27/30 个 Episode 的回报达到 -300 或更好（只是成功代理指标，不等同于严格的平衡成功率）。
- 多个随机初始状态中都能完成摆起并稳定控制，失败回合有清楚记录。
- 不同训练 seed 的结果大体一致，不依赖一次偶然成功。
- 能解释为什么选择当前参数和 Checkpoint。

渲染观察是必要的：回报只是一个综合代价，不能证明单独的角度或角速度要求已经满足。如果需要严格成功率，下一步可在评估脚本中加入例如末尾连续若干步角度与角速度误差阈值，而不是把 Reward 阈值直接当作物理成功率。

## 8. 实验记录表（每完成一个实验填写一行）

| Run | 改动 | 训练 seed / 轮数 | 最佳 Checkpoint | 20 回合平均回报 | 最差回合 | ≥ -300 回合数 | 最终模型均值 | 现象与结论 |
|---|---|---|---|---:|---:|---:|---:|---|
| Baseline | adaptive | 42 / 300 | | | | /20 | | |
| B | fixed 3e-4 | 42 / 300 | | | | /20 | | |
| C-A | adaptive | 42 / 1000 | | | | /20 | | |
| C-B | fixed 3e-4 | 42 / 1000 | | | | /20 | | |
| D（可选） | fixed 1e-3 | 42 / 1000 | | | | /20 | | |

## 9. 推荐执行顺序

- 第一阶段：只完成 A、B，记录实际曲线和评估数值，形成初步判断。
- 第二阶段：根据 A/B 的结果完成 C，必要时才执行 D。
- 第三阶段：如仍有具体问题，再从 E 选一个最相关的实验。
- 第四阶段：复现和独立验证。满足阶段性标准后进入 Walker2d。

不必一次性跑完所有实验。每做完一组，先尝试用自己的语言解释：观察到了什么？什么支持假设？什么不支持？下一次需要改变哪个变量？
