# 独立支线：S/P 解码与低层转向耦合探针

本目录为**独立支线实验模块**（`research/dna_steering/side_branch_yaw`），按研究边界与主线严格隔离：

- **不修改** `research/dna_steering/policy.py`、`research/dna_steering/go2/control.py` 或任何主线 `e0_*.py`、`e1_*.py` 源码。
- 主线控制器与网络完全不导入本支线模块。
- 本支线仅用于量化对比：**主线不变 S/P 接口下的偏航可达性** vs **放宽单向步幅解码或横向落足耦合后的物理上限**。

## 数学依据：主线单向步幅端点定理

在主线 `go2/control.py` 中，纵向足端轨迹为：

$$\ell(S, P, c) = -0.03 S + (0.03 - 0.03 S + 0.04 P) c, \qquad S, P \in [0, 1]$$

支撑相 $u \in [0, 0.70)$ 内，$c$ 从触地（$u=0, c=+1$）单调降至抬足（$u=0.70, c=-1$）：

1. 触地端点：$\ell_{\text{TD}} = 0.03 - 0.06 S_{\text{TD}} + 0.04 P_{\text{TD}} \ge -0.03$
2. 抬足端点：$\ell_{\text{LO}} = -0.03 - 0.04 P_{\text{LO}} \le -0.03$
3. 整段支撑相净位移：
   $$\Delta \ell_{\text{stance}} = \ell_{\text{LO}} - \ell_{\text{TD}} = -0.06(1 - S_{\text{TD}}) - 0.04(P_{\text{TD}} + P_{\text{LO}}) \le 0$$

因此，在主线固定支撑时间表下，无论 $(S(t), P(t))$ 如何随相位或时间变化，单次完整支撑相均无法产生正向前移（即无法向后蹬地产生净反向步幅）。静止转向必然表现为**单侧支点转向（pivot turn）**，带来约 $0.04\text{–}0.06\text{ m/s}$ 的质心前移耦合。

## 支线探针变体

| 变体 ID | 定义 | 检验问题 |
|---|---|---|
| `mainline_unidirectional` | 原 `Go2Plant`：$\ell = -0.03 S + (0.03 - 0.03 S + 0.04 P)c$ | 主线不变动作域基准 |
| `branch_b1_bistride` | 双向 $S$ 解码：$\ell = -0.03 S + (0.03 - 0.05 S + 0.04 P)c$ | 在相同 $[0,1]^2$ 动作域内允许 $S \in (0.6, 1.0]$ 产生最高 $-0.02$ 的反向步幅，是否消除静止转向的前向漂移并提升原地偏航 |
| `branch_b2_lateral` | 横向落足耦合：由左右腿 S/P 驱动差无目标调制横向落足偏置 | 减小滑移转向侧向阻力是否有增量 |
| `branch_b3_duty58` | 支撑占空比 `duty = 0.58`（主线 `0.70`） | 减少三足/四足同时着地重叠时间是否改善偏航速率 |
| `branch_b4_bistride_lateral` | 组合 `branch_b1_bistride` + `branch_b2_lateral` | 双向步幅与横向落足的联合效应 |

## 运行命令

```powershell
.\.venv-go2\Scripts\python.exe -m research.dna_steering.side_branch_yaw.branch_probe research/dna_steering/results/go2_side_branch_yaw_20261103_01 --workers 12
```
