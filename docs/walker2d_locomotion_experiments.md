# Walker2d 正常行走与速度跟踪：奖励设计和调参实验手册

目的：把自己从“能运行 PPO”推进到“能独立定义运动目标、诊断失败、调整训练”。候选初值并非已验证最优值，也不保证自然步态。每次只改变一个权重，保留训练日志、配置、评估种子和渲染结果。训练默认 16 env × 64 step × 2000 iteration。

## 1. 奖励与观察量

总奖励 = Gymnasium 存活、原生前进、控制惩罚 + 可选自定义项。奖励取自 reset 前的当前 transition，不包含 PPO timeout bootstrap。

| YAML 字段 | CLI | 每步奖励 | 建议的试验初值 |
|---|---|---|---|
| environment.forward_reward_weight | --forward-reward-weight | w_f v_x | 速度跟踪时设 0 |
| environment.healthy_reward | --healthy-reward | w_h × healthy | 1 |
| environment.ctrl_cost_weight | --ctrl-cost-weight | −w_c Σa_i² | 0.05（已做过对照） |
| environment.vertical_velocity_weight | --vertical-velocity-weight | −w_z v_z² | 0.1（候选，已有垂向惩罚实验经验） |
| environment.walk.tracking_reward_weight | --tracking-reward-weight | w_t exp(−((v_x−cmd)/σ)²) | 2 |
| environment.walk.tracking_sigma | --tracking-sigma | 跟踪核宽度（m/s） | 0.7 |
| environment.walk.action_rate_weight | --action-rate-weight | −w_a Σ(a_i−a_prev,i)² | 0.01 |
| environment.walk.torso_pitch_weight | --torso-pitch-weight | −w_p pitch² | 0.2 |
| environment.walk.torso_angular_velocity_weight | --torso-angular-velocity-weight | −w_ω pitch_rate² | 0.01 |
| environment.walk.height_weight | --height-weight | −w_hgt(z−target_height)² | 0.1 |
| environment.walk.target_height | --target-height | 躯干目标高度（m） | 1.2 |
| environment.walk.gait_weight | --gait-weight | −w_g × 两只脚与目标接触状态不匹配的比例 | 0.35 |
| environment.walk.gait_period | --gait-period | 步态周期（s） | 0.6 |
| environment.walk.stance_fraction | --stance-fraction | 每条腿目标支撑占比 | 0.6 |

权重为 0 时关闭相应奖励。每个启用的项都有 Reward/xxx（rollout 每步平均）和 EpisodeReward/xxx（最近完整回合的累计均值）。统计全部启用分项之和应等于总奖励；奖励定义不同的 run 不能仅按总 reward 绝对值排名。

- 速度指令：固定值 --target-speed 1.0；随机区间 --speed-range 0.5 1.5；--command-resample-steps 250 表示每 250 个控制步更换一次指令（0 表示每回合仅采样一次）。策略始终看见当前命令，环境当前步按动作执行前的命令打分。
- 步态：用相差半周期的左右足目标支撑窗口（支撑比例 0.6 时允许约 20% 双支撑）；惩罚实际接触与目标接触不一致。它鼓励交替支撑，不等同于镜像策略对称性，也不保证真实自然步态。命令需为积极行走速度，不能用它要求静止站立。
- Action 是限幅后的控制指令，不是实际能耗；action rate 惩罚是相邻控制步的动作差平方和，而非除以 dt 的导数。Walker2d 是二维平面，torso pitch 不是三维机器人完整的姿态约束。
- Observation：原始 17 维；速度跟踪 +1，上一实际动作 +6，相位 sin/cos +2。当相关奖励开启时自动加入必要观察量。两个实验配置固定 history/phase 观察量，即使对应权重为 0，确保从 0 到非零的奖励消融不改变网络输入维度（共 26 维）。老 17 维 checkpoint 不可直接 resume 到 26 维模型；旧配置可正常 play。

## 2. 实验顺序

从项目根目录运行。每个 run-dir 必须是不存在的新目录。建议先跑 10 轮 smoke test，再正式训练。以下实验均为从头训练，不使用 --resume。

### A. 速度跟踪基线

```bash
python train.py --config configs/walker2d-tracking.yaml --iterations 10 --run-dir logs/walk-tracking-smoke
python train.py --config configs/walker2d-tracking.yaml --run-dir logs/walk-track1-base
python play.py --checkpoint logs/walk-track1-base/last.pt --episodes 20 --target-speed 1.0
python play.py --checkpoint logs/walk-track1-base/last.pt --episodes 3 --target-speed 1.0 --render
```

主要看 Motion/abs_speed_error、Motion/forward_velocity、episode length、双腿接触和渲染。若训练初期站立不动，可先放宽 sigma（例 1.0）或增大 tracking 权重，不要一开始同时加严所有惩罚。

### B. 步态与动作质量的单变量对照

用 A 的固定配置，分别运行各行。初期每项只尝试一个数量级合适的初值，比较基线；若发现有效，再针对性调整。不要默认每一项都会改善。

```bash
python train.py --config configs/walker2d-tracking.yaml --action-rate-weight 0.01 --run-dir logs/walk-track1-rate
python train.py --config configs/walker2d-tracking.yaml --torso-pitch-weight 0.2 --run-dir logs/walk-track1-pitch
python train.py --config configs/walker2d-tracking.yaml --torso-angular-velocity-weight 0.01 --run-dir logs/walk-track1-pitchrate
python train.py --config configs/walker2d-tracking.yaml --height-weight 0.1 --run-dir logs/walk-track1-height
python train.py --config configs/walker2d-tracking.yaml --gait-weight 0.35 --run-dir logs/walk-track1-gait
```

动作率与动作幅值不同：前者关注抖动；后者关注大控制量。步态匹配率高不一定健康，也不代表实际稳定交替行走，还要结合左右脚接触、轨迹、速度误差与生存时间。

### C. 通用速度指令

```bash
python train.py --config configs/walker2d-tracking.yaml --speed-range 0.5 1.5 --command-resample-steps 250 --run-dir logs/walk-command-base
# 综合候选配方，不能代替单变量实验；根据 B 的实际结果修改权重
python train.py --config configs/walker2d-walk.yaml --run-dir logs/walk-command-shaped
for speed in 0.5 1.0 1.5; do
  python play.py --checkpoint logs/walk-command-shaped/last.pt --episodes 20 --target-speed "$speed"
done
```

上述 play 用固定目标进行多个评估点（训练内改变速度指令，在评估时覆盖为固定值）。也可不指定 --target-speed，按训练时的随机/切换指令回放。

### D. 学习率实验

选定同一个奖励配置（示例用 walker2d-walk.yaml；也可复制你自己的胜出 run 的 config.yaml），只改变 schedule 与 learning_rate。固定学习率建议先比较 1e-5、3e-5、1e-4。adaptive 以 3e-4 开始（之后按 KL 自适应）。

```bash
python train.py --config configs/walker2d-walk.yaml --schedule adaptive --learning-rate 0.0003 --run-dir logs/walk-lr-adaptive
python train.py --config configs/walker2d-walk.yaml --schedule fixed --learning-rate 0.00001 --run-dir logs/walk-lr-1e-5
python train.py --config configs/walker2d-walk.yaml --schedule fixed --learning-rate 0.00003 --run-dir logs/walk-lr-3e-5
python train.py --config configs/walker2d-walk.yaml --schedule fixed --learning-rate 0.0001 --run-dir logs/walk-lr-1e-4
```

观察：
- Optimizer/kl_final：PPO 完成所有 mini-batch 更新及 observation normalization 更新之后，对当前 rollout 的全部观测求 KL(old||final) 平均；fixed 与 adaptive 都记录，可横向比较。
- Optimizer/kl_mean、kl_max_minibatch：仅 adaptive 内实际调度用 KL 的汇总，和 kl_final 不是同一统计量。
- 观察 learning_rate、模型 STD、value loss、surrogate loss 及运动表现。KL 偏小不代表训练一定好，value loss 也不必趋近于零。
- 最佳候选再用 --seed 43 和 --seed 44 从头训练，确认结果不是训练 seed 偶然性。

## 3. TensorBoard 与评估

```bash
tensorboard --logdir logs --port 6006
```

| 目的 | 看哪些指标 |
|---|---|
| 任务完成 | episode length、评估完成 1000 步比例、速度 MAE |
| 平滑控制 | Action/saturation_fraction、mean_abs_applied_action、squared_delta |
| 躯干运动 | Motion/abs_vertical_velocity、abs_torso_pitch、abs_torso_pitch_rate、torso_height |
| 步态 | Motion/right_only_contact_fraction、left_only_contact_fraction、both_contact_fraction、no_foot_contact_fraction、gait_match |
| PPO | Optimizer/kl_final、learning_rate、Loss/value、Loss/surrogate、Model/mean_policy_std |

Motion/abs_speed_error 是每步绝对速度误差的 rollout 平均，squared_speed_error 是均方误差；独立评估先按每个完整 episode 求均值，再对 episodes 平均。不要混淆统计窗口。所有脚接触比例以物理控制步为单位，脚未触地不保证完全腾空。

建议在同一命令、同一评估随机种子上比较 1000、1500、1999 等 checkpoint，不默认 last.pt 最好。评估成功标准可先设为：20 回合中较高比例到达 1000 步、速度 MAE 较小、两足有规律地交替支撑、动作饱和率和竖直振荡相对上一版有所降低。是否真的自然行走必须用渲染确认；不要以某个阈值单独宣称训练成功。

## 4. 实验记录模板

| Run / checkpoint | 训练 seed | 实际改动与假设 | 速度 MAE | 均值长度 / 1000 步完成率 | 左右独立支撑占比 | 饱和率 / Δa² | 渲染观察 | 下一步 |
|---|---|---|---|---|---|---|---|---|
| 示例 | 42 | 只加 action rate，预期减少抖动 | | | | | | |

一轮实验结束后优先写明假设是否支持、有哪些取舍，再决定下一个实验。选一套实际效果好的配置即可进入 MjLab / Isaac Lab，不必把全部参数网格搜完。
