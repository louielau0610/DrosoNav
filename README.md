# DrosoNav

A **912-parameter recurrent policy** that steers a quadruped around moving obstacles. At 10 Hz it converts the goal direction, estimated body motion and up to eight obstacle tracks into forward speed and yaw rate. A separate, frozen gait controller handles the joints.

[PyTorch policy](drosonav/policy.py) · [PPO training](drosonav/train.py) · [MuJoCo evaluation](drosonav/evaluate.py) · [ONNX export](drosonav/runtime.py) · [中文说明](#中文说明)

## Where the policy works and where it struggles

On **blind300**, the robot cleared the obstacle zone safely in **1,362 of 1,500 simulated trials (90.8%)**. The 95% confidence interval from resampling base layouts was 87.8–93.7%. The evaluation pairs two mirrored cases for each of 150 layouts and repeats them across five independently trained policies.

![Safe passage ranged from 67.2% on continuous crossings to 100% on symmetric walls and stalled obstacles.](results/blind300-patterns.svg)

Continuous crossings accounted for **59 of the 138 unsuccessful trials**. Across all patterns there were 127 collisions, nine timeouts and two boundary violations. The [summary](results/summary.json) reports the pattern breakdown and a separate delay study on heldout100. These are simulation results.

## Verify the recorded outcomes

Run the [audit](tools/verify_results.py) from the repository root with Python 3.12. It uses only the standard library and reads the [trial table](results/blind300.csv) and [summary](results/summary.json). It checks both mirror directions for each seed, terminal outcomes and mean minimum clearance. The [simulation tests](tests/test_results.py) additionally check scenario identities against the generator.

```bash
python tools/verify_results.py
python -m unittest discover -s tests -p test_results_audit.py -v
```

Expected output includes `Safe passages: 1362/1500 (90.8%)` and `Mean minimum clearance: 165.15 mm`. This verifies saved records without rerunning physics or estimating a new confidence interval.

## Run a small evaluation

Use Python 3.12 in a clean virtual environment. Five [checkpoints](drosonav/checkpoints) ship with the package. This command runs one of them on 24 scenarios using the OpenVINO backend.

```bash
python -m pip install -e '.[paper,paper-cpu]'
python -m drosonav.evaluate --suite pilot24 --seeds 101 --output runs/pilot24
```

For the full simulation use `--suite blind300`, omit `--seeds 101` and choose a fresh output directory. The evaluator saves per-trial records and `benchmark_summary.json`. Use `--resume` with the original arguments to continue an interrupted run.

## 中文说明

以下保留完整训练、推理、评估与资源说明。仅核对已发布的 1,500 条记录时，可直接运行 `python tools/verify_results.py`。

DrosoNav 是面向动态障碍环境的四足机器人局部导航策略。它以 10 Hz 读取目标方位、机身运动估计和最多八条局部障碍物轨迹，输出前进速度和偏航角速度。五个可微模块完成局部感知、通行方向选择、目标比较、双侧转向和动态让行。策略含 **912 个部署参数**，跨控制周期保存六个张量，共 81 个状态标量。[策略实现](drosonav/policy.py)

## 安装与推理

以下命令在仓库根目录执行，使用 Python 3.12。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[paper,paper-cpu]'
```

五份定稿权重随包安装。下面的单步示例给出正前方目标、静止机身和空障碍物列表。连续运行时，将返回的状态传给下一拍。[观测编码](drosonav/observations.py) · [定稿权重](drosonav/checkpoints)

```python
import torch
from drosonav import load_policy

policy = load_policy(seed=101)
ego = torch.tensor([[1.6, 0., 0., 1., 0., 0., 0., 0., 0.08, 0.9, 0.9, 0.1, 0.9]])
tracks = torch.zeros(1, 8, 13)
state = policy.initial(batch=1)
with torch.inference_mode():
    command, state, _ = policy.step(ego, tracks, state)
print(command[0].tolist())  # 前进速度 (m/s)、偏航角速度 (rad/s)
```

## 训练与评估

训练使用循环 PPO。默认运行五个独立种子，每个种子在五个阶段各训练 40 轮，共 3,276,800 次环境转移。评估使用固定的第 200 轮权重，在 MuJoCo 中连接冻结的 12 自由度 Go2 步态控制器。评估默认使用论文实验的 OpenVINO CPU 后端。

```bash
# 用随包权重运行单种子、24 场景评估
python -m drosonav.evaluate --suite pilot24 --seeds 101 --output runs/pilot24

# 用五份定稿权重运行全部 1,500 场盲测
python -m drosonav.evaluate --suite blind300 --output runs/blind300

# 从头训练；用 --models 指定新权重来评估训练结果
python -m drosonav.train --device cuda --output runs/training
python -m drosonav.evaluate --suite blind300 --models runs/training/trained_models --output runs/retrained

# 导出含电机命令和下一拍状态的 ONNX 模型
python -m drosonav.runtime --checkpoint drosonav/checkpoints/flynav_core_v2_s101.pt --motor-only --output runs/drosonav.onnx
```

评估目录包含场景清单、逐场记录与 `benchmark_summary.json`。中断后可用相同参数加 `--resume` 继续。控制指令延迟实验使用 `--suite heldout100 --delay-ms 100` 或 `200`，每个条件使用独立输出目录。[评估入口](drosonav/evaluate.py)

## 论文结果

在 MuJoCo 盲测中，DrosoNav **安全通过 1,362 / 1,500 场（90.8%）**。150 个基础布局各测试两个镜像方向和五个训练种子，按基础布局分层重采样的 95% 置信区间为 **87.8%–93.7%**。未通过的场次包括 127 次碰撞、9 次超时和 2 次越界。安全通过要求机身尾缘越过障碍区，且在此之前无碰撞、越界、倾斜超限或摔倒。[逐场数据](results/blind300.csv) · [结果汇总](results/summary.json)

| MuJoCo 评估集 | 布局 × 镜像 × 训练种子 | 安全通过 |
| --- | ---: | ---: |
| heldout100 | 50 × 2 × 5 | 461 / 500（92.2%） |
| confirmatory200 | 100 × 2 × 5 | 951 / 1,000（95.1%） |
| blind300 | 150 × 2 × 5 | 1,362 / 1,500（90.8%） |

## 仿真资源

Go2 机身模型、网格和预训练步态控制器随仓库提供。资源清单记录上游来源，并指向相应的许可文件。[资源来源](drosonav/platform/go2/sources.json) · [随附许可](drosonav/platform/go2/vendor)
