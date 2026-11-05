# Go2 DNA-Steering E2 阶段交接文档（Handoff）

> 历史归档：本文保留本阶段的结果、协议与当时计划；当前任务以[当前主线](../../../current_mainline.md)为准。模型、原始数据与命令工作目录保持原位。

日期：2026-11-04  
当前支线状态：**E2（未知单腿执行效能辨识与跨腿功能原语重分配支线）已完成全部实验、独立确认集验证与三项因果机制消融**  
主线冻结保护：`policy.py`、`go2/control.py`、`go2/e0_*.py`、`go2/e1_*.py` 以及已打开的确认集（`743301`、`843301`）保持 100% 零改动。

---

## 1. 本阶段核心结论速览

1. **未知单腿执行效能变化是否构成有意义的适应问题？—— 是，但必须区分“无水平阻力打滑”与“支撑接触下的执行效能损失”。**
   - E0/E1 中的单足打滑（`foot_slip`，`foot_friction = 0.05`）在平地对角小跑中几乎不产生水平支撑阻力，健康腿仅靠瞬时全身误差 `g` 即可维持 `>96.9%` 的转向角（`directed_yaw_15 = 0.433–0.446 rad` vs 标称 `0.447–0.459 rad`），因此不构成真正的历史辨识问题。
   - 当某条腿保持地面支撑接触（`contact = 1`），但其步幅推进效能（`prop_loss`）、步幅缩短制动效能（`brake_loss`）或大腿关节 PD 扭矩输出能力（`joint_paralysis`）发生未知退化时，现有冻结 E1 控制器转向角损失达 **`15%–38%`**，响应代价恶化 **`19%–63%`**。
   - 物理分解实验证明：仅放大故障腿自身指令（`fault_only`）恢复率接近 **0%**；而重协调其余三条健康腿（`healthy_only`）可在数秒连续运动中恢复 **100% 以上的标称转向能力**。

2. **历史信息与功能坐标是否提供独立价值？—— 功能坐标仍是跨腿适应的必要前提，但现有“逐腿独立网络”存在结构性跨腿信息盲区。**
   - 在独立确认集 `943301` 上，功能坐标网络在所有层级均大幅超越非对齐普通网络：`functional_memory`（181p）相比 `generic_memory`（181p）降低故障 `response_cost` **`0.443`**（95% CI `[+0.318, +0.611]`），相比 `generic_gru`（170p）降低 **`0.633`**；跨腿 `functional_pooled_memory`（221p）相比跨腿 `generic_cross_gru`（206p）降低 **`0.669`**（95% CI `[+0.566, +0.811]`）。
   - **关键边界/负面发现**：仅在现有逐腿架构（`InterfacePolicy` 161p/181p 或 `OrdinaryGRU` 170p）上使用 E2 故障数据重训，无法突破单腿故障适应瓶颈（`functional_memory` vs 冻结 `e1_functional_repaired_frozen` 的故障 `response_cost` 差异仅 `-0.023`，95% CI `[-0.096, +0.057]`）。原因在于：**只有故障腿 $k$ 能从自身局部传感器看到动作-结果偏差，但它的执行器已受损；而真正拥有补偿能力的 3 条健康腿在逐腿架构中完全看不到腿 $k$ 的局部历史，只能对未归因的全身误差 `g` 做同向对称放大**（甚至导致故障腿 `fault_P` 高于健康伙伴腿 `partner_P`）。

3. **是否存在值得引入新神经计算机制（TER）的真实缺口？—— 存在，但可归结为极简的“因果动作-结果效能归因 + 跨腿通道需求路由”（仅比逐腿网络多 40 个参数）。**
   - 在功能坐标中直接加入 4 个原始跨腿状态/动作池化特征（`functional_pooled_memory`，221p）即可显著优于逐腿 `functional_memory`（181p，故障 `response_cost` 改善 `+0.171`），证明**跨腿信息共享**是第一要素；但原始跨腿池化受限于 `2.2 Hz` 步态相位调制与全身俯仰共模耦合，在 `brake_loss`（需跨侧解调内侧腿制动失效）上完全失效（`directed_yaw_15 = 0.323 rad`）。
   - 在**严格等参数量与等网络拓扑（221 参数，`20 -> 10 -> 1`）**下，将 4 个原始跨腿特征替换为基于 S/P 解码器解析雅可比与跨腿截尾共模消去的显式时序效能表征（`ter_efficacy_recruitment`，221p），在独立确认集 `943301` 上进一步显著超越 `functional_pooled_memory`：
     - 故障 `response_cost`：**`2.257` vs `2.363`**（收益 **`+0.106`**，95% CI **`[+0.036, +0.172]`**）；
     - 故障转向 `directed_yaw_15`：**`0.382` vs `0.362 rad`**（收益 **`+0.019 rad`**，95% CI **`[+0.010, +0.029]`**）；
     - 故障转向 `response_delay`：**`0.441` vs `0.463 s`**（快 **`22 ms`**，95% CI **`[+0.004, +0.040]`**）；
     - 最差种子故障 `response_cost`（`2.270`）甚至优于 `functional_pooled_memory` 的最优种子（`2.305`）。
   - 三项固定权重因果消融（`ter_no_eta`、`ter_scrambled_leg`、`ter_healthy_clamped`）证实：TER 的收益 **99.97%** 来自基于精确单腿效能归因的**健康腿跨腿重分配**（抹除 $\hat{\eta}$ 或钳制健康腿均使 `response_cost` 退化回 `2.572`；错位腿归因更恶化至 `2.622`）。

---

## 2. 复现命令与产物路径

```powershell
cd malecns_fusion_nav\malecns_fusion_nav
# 1. 预检（校验 Torch-NumPy < 3e-7 等价性、221 参数对齐与在线因果效能辨识）
.\.venv-go2\Scripts\python.exe -m research.dna_steering.go2.e2_run preflight --out research/dna_steering/results/go2_e2_adaptation_20261104_01

# 2. 第一阶段：三维物理与控制探针（80 诊断场景 x 15 策略/种子 = 1200 episodes）
.\.venv-go2\Scripts\python.exe -m research.dna_steering.go2.e2_run probe --out research/dna_steering/results/go2_e2_adaptation_20261104_01 --workers 10

# 3. 第二与第三阶段：7 架构 x 5 种子训练 + 独立确认集 943301 评测与因果消融
.\.venv-go2\Scripts\python.exe -m research.dna_steering.go2.e2_run train --out research/dna_steering/results/go2_e2_adaptation_20261104_01 --workers 10 --device cuda

# 4. 生成统计对比表与机制分析图
.\.venv-go2\Scripts\python.exe -m research.dna_steering.go2.e2_run analyze --out research/dna_steering/results/go2_e2_adaptation_20261104_01
```

---

## 3. 下一阶段建议（Stage E3 / 主线合入判断）

1. **是否值得推进 TER？—— 值得，但应坚持“轻量级因果效能残差 + 功能坐标跨腿路由（221 参数）”路线，不引入重型黑箱跨腿递归网络。**
   - 实验已经证明，无需复杂图神经网络或大参数量跨腿 Transformer，仅需将 S/P 解码器的正向运动学预期与实际局部反馈做一步指数平滑残差对比（`CausalEfficacyTracker`），并以 4 个功能对齐的跨腿未满足需求特征输入 `20 -> 10 -> 1`（221 参数）浅层网络，即可稳定实现可解释的跨腿运动职责重分配。
2. **下一阶段可探索的两个具体方向**：
   - **端到端可学习效能滤波器（Learnable Efficacy Filter）**：将 `CausalEfficacyTracker` 中固定时间常数与死区阈值替换为仅含 4–6 个标量参数的单通道可学习一阶因果滤波器，检验网络能否纯靠闭环运动反馈自主习得动作-结果预测器；
   - **渐变/部分效能退化与复合地形泛化**：在连续变化的 $\eta \in [0.1, 1.0]$ 及崎岖/斜坡地面上检验跨腿截尾共模消去对地形坡度干扰的鲁棒性，验证达到主线合入标准后再决定是否并入项目主线。
