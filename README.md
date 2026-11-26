# DrosoNav

DrosoNav 是本仓库唯一维护的导航策略。它从延迟到达的局部障碍物观测、目标方位和机身运动状态中，每拍生成前进速度和偏航角速度。PyTorch 实现保留类名 `FlyNavCore`，便于直接加载现有模型。[策略实现](channel_competition/flynav_core.py)

五个模块分别负责感知、通道选择、目标比较、快慢转向和按来车方向让行。策略有 **905 个部署参数**，以六个显式递归张量保存跨拍状态。

## 训练与评估

项目使用 Python 3.12。训练采用三组种子，每个种子运行 130 轮、2,129,920 次环境转移和 8,320 次优化器更新。从仓库根目录执行以下命令可在 CUDA 工作站启动一次独立训练。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[paper,paper-cpu]' pytest
python -m channel_competition.train_e2e --models flynav_core \
  --seeds 101 202 303 --device cuda --output runs/drosonav/training
```

在足式 Go2 的 MuJoCo 评测中，完整策略安全通过 **271/300** 场，按布局分层的 95% 区间为 **84.0%–95.7%**。三个训练种子共享五个场景家族，每家族十个基础布局，各有两个镜像。统计时保留镜像和训练种子的配对关系。超参数在验证或校准布局上锁定。[三种子结果](channel_competition/evidence/flynav_core/legged_results.json) · [主策略消融](channel_competition/evidence/flynav_core/table2_ablations.json)

## 仿真与现场证据

旧机 MID-360 记录支持因果离线回放及运动学穿越实验。新机 PandarXT-16 已有静态延迟测量，在线闭环穿越仍待实测。[训练、对照实验与论文进度](https://github.com/louielau0610/DrosoNav/issues/2)

导出、仿真评测和离线回放的命令见[模块说明](channel_competition/README.md)。实验交接、Stage-1 定稿论文与完整复算包保存在[工作站交接分支](https://github.com/louielau0610/DrosoNav/tree/workstation/rss-stage1-handoff)、[Stage-1 终稿 Release](https://github.com/louielau0610/DrosoNav/releases/tag/rss-stage1-final-2026-11-26) 和[工作站续训 Release](https://github.com/louielau0610/DrosoNav/releases/tag/rss-workstation-2026-11-26)。
