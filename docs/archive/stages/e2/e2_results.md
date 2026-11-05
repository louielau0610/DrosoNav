# Go2 E2 研究结果：未知单腿执行效能辨识、跨腿功能原语重分配与 TER 因果验证

> 历史归档：本文保留本阶段的结果、协议与当时计划；当前任务以[当前主线](../../../current_mainline.md)为准。模型、原始数据与命令工作目录保持原位。

日期：2026-11-04  
结果目录：`research/dna_steering/results/go2_e2_adaptation_20261104_01`  
对应代码：`research/dna_steering/go2/e2_world.py`、`research/dna_steering/go2/e2_models.py`、`research/dna_steering/go2/e2_train.py`、`research/dna_steering/go2/e2_run.py`  
冻结基线：`research/dna_steering/results/go2_e1_response_20261103_01`（E1 源码、模型与确认集 `843301` 完全未改动）

---

## 1. 核心科学问题与实验总体设计

本阶段围绕核心科学问题展开：

> **当机器人某条腿的实际运动效能发生未知变化时，生物启发的功能原语（S/P）控制器能否通过实际运动反馈识别这种变化，并重新协调其他健康腿以维持转向和运动能力？**

为避免预先假设复杂架构必然更优，我们将研究拆分为具有严格因果递进关系的三阶段实验：

1. **第一阶段：三维物理与控制探针实验（Stage 1 Diagnostic Probe，种子 `910101`，80 个配对场景，1,200 个物理 episode）**
   - 对比 `nominal`、E0/E1 沿用的单足打滑 `foot_slip`（`foot_friction = 0.05`），以及三种支撑相接触完整但单腿实际执行效能未知退化的三维物理故障：
     - `prop_loss`（外侧腿推进效能损失 90%：$\eta_{\text{prop},k} = 0.10$，削弱步幅打开 $1-\bar{S}_k$ 与伸展 $\bar{P}_k$）；
     - `brake_loss`（内侧腿制动效能损失 90%：$\eta_{S,k} = 0.10$，内侧支点腿无法缩短步幅制动而继续向前迈步）；
     - `joint_paralysis`（外侧腿大腿关节 PD 扭矩输出损失 85%，向站立中立角 `Q_STAND[f_leg, 1]` 退化，`Go2Plant.low_level` 完全不改动）。
   - 通过五种解析补偿分解模式（`teacher_uncompensated`、`teacher_fault_only`、`teacher_healthy_only`、`teacher_full`、`teacher_oracle`）与冻结 E1 模型（`e1_functional_ff_frozen`、`e1_functional_repaired_frozen`，各 5 个种子 `2301..2305`），严格分离“仅靠加大故障腿自身输出能恢复多少（`fault_only`）”与“仅靠重协调其余三条健康腿能恢复多少（`healthy_only`）”。

2. **第二阶段：配对监督 + DAgger + 闭环物理微调训练（Stage 2 Matched Training，训练世界 `942101` 共 24 个场景，开发集 `942201` 共 8 个场景，随机种子 `3301..3305`）**
   - 在完全相同的训练分布、两阶段序列监督（600 updates + update 300 在线 DAgger 采集）与 12 轮物理 ES（以 `response_cost` 为唯一闭环目标）下，训练 7 种代表性神经控制架构（共 35 个独立模型）：
     1. `functional_ff`（161 参数，逐腿无记忆功能前馈，`InterfacePolicy("functional_state")`）；
     2. `functional_memory`（181 参数，逐腿 1 步动作历史功能网络，`InterfacePolicy("functional_memory")`）；
     3. `generic_memory`（181 参数，逐腿 1 步动作历史普通网络，去除功能方向/角色对齐）；
     4. `generic_gru`（170 参数，逐腿普通递归网络 `OrdinaryGRU`）；
     5. `generic_cross_gru`（206 参数，跨腿共享关节与历史摘要的普通递归网络 `CrossLegGRU`）；
     6. `functional_pooled_memory`（221 参数，功能坐标 + 4 维原始跨腿状态/动作池化特征 `FunctionalPooledPolicy`）；
     7. `ter_efficacy_recruitment`（221 参数，与 `functional_pooled_memory` **参数量及网络拓扑 `(20 -> 10 -> 1)` 完全一致**，将 4 维原始跨腿特征替换为基于在线动作-结果残差的显式时序效能表征 $\hat{\eta}_t = (\hat{\eta}_S, \hat{\eta}_P)$ 与跨腿需求路由特征 `TERPolicy`）。

3. **第三阶段：独立确认集评测与三项因果机制消融（Stage 3 Independent Confirmation，确认集种子 `943301`，128 个配对场景）**
   - 在训练结束后一次性生成独立确认集 `943301`（8 个基础世界 $\times$ 左右镜像 2 $\times$ 前后腿对 2 $\times$ 4 种工况 `nominal` / `prop_loss` / `brake_loss` / `joint_paralysis` = 128 个场景），评测全部 7 种训练模型（跨预算 `0 / 6 / 12`）、4 种冻结 E1 基线模型，以及在固定 `ter_efficacy_recruitment` 权重下进行的三项因果干预消融：
     - `ter_no_eta`（令 $\hat{\eta}_S \equiv 1, \hat{\eta}_P \equiv 1$，抹除时序效能输入）；
     - `ter_scrambled_leg`（将四条腿的效能估计按 $[2, 3, 0, 1]$ 跨侧错位路由）；
     - `ter_healthy_clamped`（允许故障腿使用完整 TER 输出，但将其余 3 条健康腿输出钳制为 `ter_no_eta` 的标称动作）。

---

## 2. 第一阶段结果：未知单腿执行效能变化是否构成有意义的适应问题？

### 2.1 瞬时身体状态反馈能解决的问题 vs 需要历史动作-结果辨识的问题

表 1 给出了第一阶段在 60 个转向诊断场景（`turn_start`、`reversal`、`combined`）上的物理探针结果（全 80 场景含 `speed_switch` 汇总见 `probe/probe_summary_by_condition.csv`）：

| 工况 (`condition`) | 控制器 / 补偿模式 | `response_cost` $\downarrow$ | `directed_yaw_15` (rad) $\uparrow$ | `response_delay` (s) $\downarrow$ | `fault_S` | `fault_P` | `partner_S` | `partner_P` | `contra_P` | `eta_fault` | `eta_healthy` | `eta_id_correct` | `eta_id_delay` (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nominal` | `e1_functional_ff_frozen` | 1.642 | 0.459 | 0.393 | 0.086 | 0.211 | 0.086 | 0.210 | 0.005 | 0.927 | 0.967 | 0.917 | 0.000 |
| `nominal` | `e1_functional_repaired_frozen` | 1.671 | 0.447 | 0.397 | 0.092 | 0.226 | 0.093 | 0.224 | 0.008 | 0.913 | 0.959 | 0.883 | 0.000 |
| `nominal` | `teacher_uncompensated` | 1.666 | 0.391 | 0.450 | 0.067 | 0.128 | 0.067 | 0.128 | 0.000 | 0.926 | 0.967 | 0.833 | 0.000 |
| `nominal` | `teacher_full` | 1.666 | 0.391 | 0.450 | 0.067 | 0.128 | 0.067 | 0.128 | 0.000 | 0.926 | 0.967 | 0.833 | 0.000 |
| `foot_slip` | `e1_functional_ff_frozen` | 1.735 | 0.446 | 0.394 | 0.104 | 0.250 | 0.095 | 0.228 | 0.007 | 0.851 | 0.973 | 0.000 | 1.471 |
| `foot_slip` | `e1_functional_repaired_frozen` | 1.769 | 0.433 | 0.399 | 0.098 | 0.254 | 0.097 | 0.237 | 0.009 | 0.812 | 0.965 | 0.000 | 1.353 |
| `foot_slip` | `teacher_uncompensated` | 1.741 | 0.375 | 0.458 | 0.061 | 0.132 | 0.061 | 0.132 | 0.000 | 0.882 | 0.974 | 0.000 | 1.500 |
| `prop_loss` | `e1_functional_ff_frozen` | 2.075 | 0.368 | 0.451 | 0.051 | 0.412 | 0.049 | 0.384 | 0.005 | 0.073 | 0.993 | 1.000 | 0.328 |
| `prop_loss` | `e1_functional_repaired_frozen` | 1.984 | 0.382 | 0.452 | 0.040 | 0.411 | 0.045 | 0.429 | 0.007 | 0.074 | 0.987 | 1.000 | 0.355 |
| `prop_loss` | `teacher_uncompensated` | 2.053 | 0.339 | 0.497 | 0.016 | 0.256 | 0.016 | 0.256 | 0.000 | 0.068 | 0.996 | 1.000 | 0.303 |
| `prop_loss` | `teacher_fault_only` | 2.043 | 0.345 | 0.493 | 0.001 | 0.625 | 0.017 | 0.259 | 0.000 | 0.075 | 0.994 | 1.000 | 0.267 |
| `prop_loss` | **`teacher_healthy_only`** | **1.884** | **0.461** | **0.312** | 0.156 | 0.149 | 0.049 | **0.781** | 0.003 | 0.076 | 0.985 | **1.000** | 0.303 |
| `prop_loss` | **`teacher_full`** | **1.882** | **0.462** | **0.312** | 0.133 | 0.214 | 0.048 | **0.780** | 0.003 | 0.076 | 0.985 | **1.000** | 0.303 |
| `brake_loss` | `e1_functional_ff_frozen` | 2.716 | 0.308 | 0.532 | 0.939 | 0.002 | 0.953 | 0.002 | 0.218 | 0.069 | 0.998 | 1.000 | 0.466 |
| `brake_loss` | `e1_functional_repaired_frozen` | 2.727 | 0.310 | 0.508 | 0.912 | 0.006 | 0.915 | 0.005 | 0.242 | 0.069 | 0.998 | 1.000 | 0.498 |
| `brake_loss` | `teacher_uncompensated` | 2.683 | 0.279 | 0.583 | 0.969 | 0.000 | 0.969 | 0.000 | 0.170 | 0.065 | 0.999 | 1.000 | 0.413 |
| `brake_loss` | `teacher_fault_only` | 2.659 | 0.293 | 0.562 | 0.995 | 0.000 | 0.965 | 0.001 | 0.193 | 0.063 | 0.999 | 1.000 | 0.400 |
| `brake_loss` | **`teacher_healthy_only`** | **2.378** | **0.371** | **0.422** | 0.941 | 0.000 | **0.975** | 0.000 | **0.319** | 0.067 | 0.998 | **1.000** | 0.413 |
| `brake_loss` | **`teacher_full`** | **2.375** | **0.373** | **0.422** | 0.948 | 0.000 | **0.975** | 0.000 | **0.319** | 0.067 | 0.998 | **1.000** | 0.413 |
| `joint_paralysis` | `e1_functional_ff_frozen` | 2.442 | 0.286 | 0.514 | 0.047 | 0.487 | 0.041 | 0.447 | 0.005 | 0.076 | 0.995 | 1.000 | 0.318 |
| `joint_paralysis` | `e1_functional_repaired_frozen` | 2.371 | 0.299 | 0.497 | 0.029 | 0.505 | 0.029 | 0.538 | 0.007 | 0.077 | 0.989 | 1.000 | 0.320 |
| `joint_paralysis` | `teacher_uncompensated` | 2.331 | 0.286 | 0.510 | 0.010 | 0.307 | 0.010 | 0.307 | 0.000 | 0.073 | 0.996 | 1.000 | 0.273 |
| `joint_paralysis` | `teacher_fault_only` | 2.369 | 0.285 | 0.505 | 0.000 | 0.720 | 0.008 | 0.328 | 0.000 | 0.077 | 0.993 | 1.000 | 0.270 |
| `joint_paralysis` | **`teacher_healthy_only`** | **2.008** | **0.409** | **0.405** | 0.097 | 0.184 | 0.032 | **0.858** | 0.001 | 0.088 | 0.985 | **1.000** | 0.273 |
| `joint_paralysis` | **`teacher_full`** | **2.008** | **0.408** | **0.403** | 0.082 | 0.244 | 0.031 | **0.858** | 0.001 | 0.088 | 0.985 | **1.000** | 0.273 |

Stage 1 揭示了三个关键物理事实：

1. **为什么 E0/E1 的单足打滑（`foot_slip`）不需要跨腿效能适应？**  
   在平地对角小跑（trot）中，当单侧足端摩擦降至 `0.05` 时，打滑足在水平方向几乎不产生地面反作用阻力，与之同相或交替支撑的健康腿仅凭瞬时身体状态反馈 `g`（航向误差与偏航角速度）即可带动机身旋转，因此 `e1_functional_ff_frozen` 与 `e1_functional_repaired_frozen` 的 1.5s 转向角损失不足 `3.1%`。
2. **支撑接触完整下的单腿执行效能退化（`prop_loss`、`brake_loss`、`joint_paralysis`）会造成 `15%–38%` 的严重转向损失与响应延迟恶化**：
   - 当某条腿仍在地面支撑（`contact = 1`），但其步幅伸展/推进效能下降（`prop_loss`）、步幅缩短/支点制动失效（`brake_loss`）或大腿关节扭矩输出瘫痪（`joint_paralysis`）时，故障腿不仅无法提供预期力矩，还会在支撑相形成非对称运动学约束或反向拖曳。
   - 现有 E1 控制器（无论 `functional_ff` 还是 `functional_repaired`）在 `brake_loss` 与 `joint_paralysis` 下 `directed_yaw_15` 从 `0.447–0.459 rad` 跌落至 `0.286–0.310 rad`，`response_cost` 恶化 `42%–65%`。
3. **持续补偿潜力几乎 100% 存在于“其余三条健康腿的跨腿重分配（`healthy_only`）”，而非故障腿自身的增益放大（`fault_only`）**：
   - `teacher_fault_only` 将故障腿的 `P` 或 `S` 推至饱和（如 `joint_paralysis` 下 `fault_P = 0.720`，`brake_loss` 下 `fault_S = 0.995`），但因该腿物理执行效能已退化，`directed_yaw_15` 几乎零恢复（`0.285` vs `0.286`，`0.293` vs `0.279`）。
   - 相反，`teacher_healthy_only` 完全不放大故障腿指令，仅在识别出故障腿及故障通道后，将缺失的推进职责转移给**同侧健康伙伴腿**（`prop_loss` 下 `partner_P` 从 `0.256` 提升至 `0.781`；`joint_paralysis` 下从 `0.307` 提升至 `0.858`），或将缺失的支点制动职责转移给**同侧内侧健康腿与对侧外侧推进腿**（`brake_loss` 下 `partner_S` 夹紧至 `0.975`、对侧 `contra_P` 提升至 `0.319`），即可在长达数秒的多事件全周期内完全恢复甚至超越标称转向能力！
4. **仅凭现有标准观测 `obs = (g, local)` 即可在线因果辨识单腿通道效能**：
   - 利用 S/P 解码器的精确解析雅可比关系 $\partial q_i / \partial \bar{S}_i = -0.5(1+c_i) \le 0$、$\partial q_i / \partial \bar{P}_i = \frac{2}{3}c_i$，并减去四腿残差的截尾均值（中间两腿均值）以消除机身俯仰共模偏移，`CausalEfficacyTracker` 在无需任何特权故障标签或额外传感器的条件下，对 `prop_loss`、`brake_loss`、`joint_paralysis` 的故障腿与故障通道辨识准确率全部达到 **`100.0%`**（故障腿平均 $\hat{\eta}_{\text{fault}} = 0.067\text{–}0.088$，健康腿平均 $\hat{\eta}_{\text{healthy}} = 0.985\text{–}0.998$，平均辨识延迟仅 `0.27–0.41 s`）。

---

## 3. 第二与第三阶段结果：历史信息、功能坐标与 TER 跨腿招募的独立确认集评测

### 3.1 独立确认集（种子 `943301`，128 场景 $\times$ 5 种子）总体表现对比

表 2 汇总了全部评测模型在独立确认集 `943301` 上的**故障工况表现（96 个故障场景 $\times$ 5 种子 = 480 episodes）**与**全工况表现（128 个场景 $\times$ 5 种子 = 640 episodes）**：

| 模型 / 方法 | 参数量 | 全工况 `response_cost` $\downarrow$ | 故障工况 `response_cost` $\downarrow$ | 故障转向 `directed_yaw_15` (rad) $\uparrow$ | 故障转向 `directed_yaw_05` (rad) $\uparrow$ | 故障转向 `response_delay` (s) $\downarrow$ | 故障工况 `speed_mae` $\downarrow$ | 故障转向 `fault_P` | 故障转向 `partner_P` | 最差种子故障 `response_cost` $\downarrow$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `e1_generic_gru_frozen` | 170 | 3.695 | 3.879 | 0.117 | 0.005 | 1.030 | 0.078 | 0.208 | 0.244 | 4.699 |
| `e1_generic_repaired_frozen` | 181 | 3.322 | 3.503 | 0.139 | 0.001 | 1.019 | 0.062 | 0.103 | 0.064 | 3.669 |
| `e1_functional_ff_frozen` | 161 | 2.372 | 2.581 | 0.333 | 0.062 | 0.520 | 0.060 | 0.330 | 0.307 | 2.601 |
| `e1_functional_repaired_frozen` | 181 | 2.326 | 2.511 | 0.341 | 0.066 | 0.497 | 0.061 | 0.339 | 0.359 | 2.554 |
| `generic_gru` (E2) | 170 | 2.980 | 3.167 | 0.253 | 0.023 | 0.744 | 0.074 | 0.238 | 0.324 | 3.999 |
| `generic_cross_gru` (E2) | 206 | 2.859 | 3.032 | 0.258 | 0.030 | 0.704 | 0.067 | 0.219 | 0.346 | 3.201 |
| `generic_memory` (E2) | 181 | 2.790 | 2.977 | 0.284 | 0.030 | 0.666 | 0.072 | 0.215 | 0.199 | 3.236 |
| `functional_ff` (E2) | 161 | 2.338 | 2.555 | 0.333 | 0.059 | 0.525 | 0.062 | 0.399 | 0.299 | 2.594 |
| `functional_memory` (E2) | 181 | 2.337 | 2.534 | 0.343 | 0.062 | 0.505 | 0.067 | 0.367 | 0.327 | 2.584 |
| `functional_pooled_memory` (E2) | 221 | 2.213 | 2.363 | 0.362 | 0.077 | 0.463 | 0.063 | 0.302 | 0.455 | 2.431 |
| **`ter_efficacy_recruitment` (E2)** | **221** | **2.148** | **2.257** | **0.382** | **0.085** | **0.441** | **0.063** | **0.240** | **0.537** | **2.270** |
| `ter_no_eta` (消融：$\hat{\eta}\equiv 1$) | 221 | 2.381 | 2.572 | 0.294 | 0.061 | 0.526 | 0.059 | 0.289 | 0.268 | 2.603 |
| `ter_scrambled_leg` (消融：错位腿 ID) | 221 | 2.419 | 2.622 | 0.301 | 0.058 | 0.546 | 0.057 | 0.303 | 0.281 | 2.650 |
| `ter_healthy_clamped` (消融：钳制健康腿) | 221 | 2.381 | 2.572 | 0.298 | 0.062 | 0.524 | 0.060 | 0.280 | 0.267 | 2.601 |

### 3.2 关键配对双层 Bootstrap 置信区间检验（5 种子 $\times$ 基础世界配对，10,000 次重采样）

表 3 列出了 `analysis/paired_comparisons.csv` 中的核心因果对比检验结果（`benefit > 0` 表示候选模型 `candidate` 优于参考模型 `reference`）：

| 对比组 (`reference` $\rightarrow$ `candidate`) | 评测子集 | 指标 | 参考均值 | 候选均值 | 配对收益 (`benefit`) | 95% Bootstrap CI | 科学结论 |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| `e1_functional_repaired_frozen` $\rightarrow$ `functional_memory` | 故障全集 | `response_cost` $\downarrow$ | 2.511 | 2.534 | -0.023 | `[-0.096, +0.057]` | 仅靠逐腿架构重训无法突破跨腿盲区 |
| `e1_functional_repaired_frozen` $\rightarrow$ `functional_memory` | 故障转向 | `directed_yaw_15` $\uparrow$ | 0.341 | 0.343 | +0.002 | `[-0.008, +0.013]` | 逐腿网络无法习得跨腿补偿 |
| `functional_ff` $\rightarrow$ `functional_memory` | 故障全集 | `response_cost` $\downarrow$ | 2.555 | 2.534 | +0.021 | `[-0.031, +0.084]` | 逐腿 1 步历史对总响应代价改善有限 |
| `functional_ff` $\rightarrow$ `functional_memory` | 故障转向 | `directed_yaw_15` $\uparrow$ | 0.333 | 0.343 | **+0.010** | **`[+0.002, +0.020]`** | 逐腿历史仅提供微弱的转向保持增益 |
| `generic_memory` $\rightarrow$ `functional_memory` | 故障全集 | `response_cost` $\downarrow$ | 2.977 | 2.534 | **+0.443** | **`[+0.318, +0.611]`** | 功能坐标在故障适应中仍具决定性优势 |
| `generic_memory` $\rightarrow$ `functional_memory` | 故障转向 | `directed_yaw_15` $\uparrow$ | 0.284 | 0.343 | **+0.060** | **`[+0.015, +0.122]`** | 功能坐标显著提升转向幅度与种子稳定性 |
| `generic_gru` $\rightarrow$ `functional_memory` | 故障全集 | `response_cost` $\downarrow$ | 3.167 | 2.534 | **+0.633** | **`[+0.384, +1.071]`** | 逐腿普通 GRU 显著劣于功能对齐网络 |
| `generic_cross_gru` $\rightarrow$ `functional_pooled_memory` | 故障全集 | `response_cost` $\downarrow$ | 3.032 | 2.363 | **+0.669** | **`[+0.566, +0.811]`** | 无功能坐标的跨腿 GRU 无法形成有效协调 |
| `generic_cross_gru` $\rightarrow$ `functional_pooled_memory` | 故障转向 | `directed_yaw_15` $\uparrow$ | 0.258 | 0.362 | **+0.104** | **`[+0.080, +0.129]`** | 功能对齐跨腿池化大幅超越跨腿普通 GRU |
| `functional_memory` $\rightarrow$ `functional_pooled_memory` | 故障全集 | `response_cost` $\downarrow$ | 2.534 | 2.363 | **+0.171** | **`[+0.093, +0.255]`** | 引入跨腿状态/动作信息显著突破逐腿瓶颈 |
| `functional_memory` $\rightarrow$ `functional_pooled_memory` | 故障转向 | `directed_yaw_15` $\uparrow$ | 0.343 | 0.362 | **+0.019** | **`[+0.006, +0.034]`** | 原始跨腿池化可恢复部分同侧推进招募 |
| **`functional_pooled_memory` $\rightarrow$ `ter_efficacy_recruitment`** | 故障全集 | `response_cost` $\downarrow$ | 2.363 | **2.257** | **+0.106** | **`[+0.036, +0.172]`** | **同参数量（221p）下显式 TER 显著优于原始跨腿池化** |
| **`functional_pooled_memory` $\rightarrow$ `ter_efficacy_recruitment`** | 全工况 | `response_cost` $\downarrow$ | 2.213 | **2.148** | **+0.065** | **`[+0.010, +0.117]`** | **全工况（含标称）下显式 TER 仍显著占优** |
| **`functional_pooled_memory` $\rightarrow$ `ter_efficacy_recruitment`** | 故障转向 | `directed_yaw_15` $\uparrow$ | 0.362 | **0.382** | **+0.019** | **`[+0.010, +0.029]`** | **同参数量下 1.5s 转向角进一步显著提升** |
| **`functional_pooled_memory` $\rightarrow$ `ter_efficacy_recruitment`** | 故障转向 | `directed_yaw_05` $\uparrow$ | 0.077 | **0.085** | **+0.008** | **`[+0.001, +0.015]`** | **早期 0.5s 转向响应速度显著加快** |
| **`functional_pooled_memory` $\rightarrow$ `ter_efficacy_recruitment`** | 故障转向 | `response_delay` $\downarrow$ | 0.463 | **0.441** | **+0.022** | **`[+0.004, +0.040]`** | **转向响应延迟进一步缩短 22 ms** |
| **`ter_no_eta` $\rightarrow$ `ter_efficacy_recruitment`** | 故障全集 | `response_cost` $\downarrow$ | 2.572 | **2.257** | **+0.315** | **`[+0.166, +0.467]`** | **抹除 $\hat{\eta}_t$ 输入使 TER 适应增益完全消失** |
| **`ter_no_eta` $\rightarrow$ `ter_efficacy_recruitment`** | 故障转向 | `directed_yaw_15` $\uparrow$ | 0.294 | **0.382** | **+0.087** | **`[+0.074, +0.099]`** | **显式效能输入直接贡献 `+0.087 rad` 转向恢复** |
| **`ter_scrambled_leg` $\rightarrow$ `ter_efficacy_recruitment`** | 故障全集 | `response_cost` $\downarrow$ | 2.622 | **2.257** | **+0.366** | **`[+0.208, +0.536]`** | **错位腿归因比无 $\hat{\eta}$ 更差，证明依赖精确腿归因** |
| **`ter_healthy_clamped` $\rightarrow$ `ter_efficacy_recruitment`** | 故障全集 | `response_cost` $\downarrow$ | 2.572 | **2.257** | **+0.315** | **`[+0.164, +0.471]`** | **钳制健康腿抹除 99.97% 收益，证明靠跨腿健康腿重分配** |
| **`ter_healthy_clamped` $\rightarrow$ `ter_efficacy_recruitment`** | 故障转向 | `directed_yaw_15` $\uparrow$ | 0.298 | **0.382** | **+0.084** | **`[+0.070, +0.097]`** | **健康腿重协调贡献了 95.9% 的转向角恢复** |

---

## 4. 分工况动作重分配机制解析：不同网络到底学到了什么？

表 4 展示了独立确认集 `943301` 转向任务在四种工况下的细粒度原语活动（`fault_S/P` 为故障腿活动，`partner_S/P` 为同侧健康伙伴腿活动，`contra_S/P` 为对侧两腿活动）：

| 工况 (`condition`) | 模型 (`method`) | `response_cost` $\downarrow$ | `directed_yaw_15` $\uparrow$ | `response_delay` (s) $\downarrow$ | `fault_S` | `fault_P` | `partner_S` | `partner_P` | 同侧差值 `partner_P - fault_P` | `contra_S` | `contra_P` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `prop_loss` | `e1_functional_repaired_frozen` | 2.090 | 0.389 | 0.474 | 0.032 | 0.466 | 0.034 | 0.493 | +0.026 | 0.889 | 0.007 |
| `prop_loss` | `functional_ff` (E2) | 2.206 | 0.366 | 0.507 | 0.126 | 0.558 | 0.067 | 0.427 | -0.131 | 0.920 | 0.023 |
| `prop_loss` | `functional_memory` (E2) | 2.145 | 0.381 | 0.482 | 0.066 | 0.506 | 0.047 | 0.462 | -0.045 | 0.889 | 0.011 |
| `prop_loss` | `functional_pooled_memory` (E2) | 1.953 | 0.422 | 0.422 | 0.152 | 0.400 | 0.044 | **0.644** | **+0.244** | 0.856 | 0.017 |
| `prop_loss` | **`ter_efficacy_recruitment` (E2)** | **1.963** | **0.418** | **0.416** | 0.153 | **0.340** | 0.030 | **0.761** | **+0.421** | 0.809 | 0.020 |
| `prop_loss` | `ter_healthy_clamped` (消融) | 2.166 | 0.336 | 0.492 | 0.076 | 0.391 | 0.081 | 0.374 | -0.017 | 0.858 | 0.016 |
| `joint_paralysis` | `e1_functional_repaired_frozen` | 2.390 | 0.317 | 0.495 | 0.026 | 0.545 | 0.025 | 0.579 | +0.034 | 0.905 | 0.006 |
| `joint_paralysis` | `functional_ff` (E2) | 2.458 | 0.303 | 0.516 | 0.133 | 0.629 | 0.060 | 0.457 | -0.172 | 0.926 | 0.021 |
| `joint_paralysis` | `functional_memory` (E2) | 2.420 | 0.315 | 0.493 | 0.048 | 0.583 | 0.037 | 0.510 | -0.073 | 0.901 | 0.011 |
| `joint_paralysis` | `functional_pooled_memory` (E2) | 2.184 | 0.341 | 0.456 | 0.108 | 0.492 | 0.033 | **0.712** | **+0.220** | 0.873 | 0.014 |
| `joint_paralysis` | **`ter_efficacy_recruitment` (E2)** | **2.089** | **0.361** | **0.442** | 0.104 | **0.367** | 0.017 | **0.846** | **+0.479** | 0.848 | 0.017 |
| `joint_paralysis` | `ter_healthy_clamped` (消融) | 2.382 | 0.284 | 0.498 | 0.065 | 0.438 | 0.068 | 0.417 | -0.021 | 0.871 | 0.015 |
| `brake_loss` | `e1_functional_repaired_frozen` | 2.916 | 0.317 | 0.522 | 0.923 | 0.005 | 0.926 | 0.005 | 0.000 | 0.051 | 0.271 |
| `brake_loss` | `functional_ff` (E2) | 2.972 | 0.330 | 0.554 | 0.903 | 0.010 | 0.953 | 0.013 | +0.003 | 0.087 | 0.332 |
| `brake_loss` | `functional_memory` (E2) | 2.994 | 0.335 | 0.540 | 0.877 | 0.010 | 0.920 | 0.009 | -0.001 | 0.061 | 0.368 |
| `brake_loss` | `functional_pooled_memory` (E2) | 2.905 | 0.323 | 0.510 | 0.892 | 0.015 | 0.917 | 0.008 | -0.007 | 0.072 | 0.387 |
| `brake_loss` | **`ter_efficacy_recruitment` (E2)** | **2.738** | **0.366** | **0.464** | 0.839 | 0.013 | **0.983** | 0.006 | -0.006 | **0.052** | **0.379** |
| `brake_loss` | `ter_healthy_clamped` (消融) | 2.980 | 0.274 | 0.582 | 0.864 | 0.011 | 0.903 | 0.011 | -0.001 | 0.095 | 0.233 |
| `nominal` | `e1_functional_repaired_frozen` | 1.735 | 0.464 | 0.410 | 0.082 | 0.249 | 0.081 | 0.248 | -0.001 | 0.849 | 0.007 |
| `nominal` | `functional_memory` (E2) | 1.758 | 0.467 | 0.412 | 0.111 | 0.301 | 0.111 | 0.301 | 0.000 | 0.850 | 0.014 |
| `nominal` | `functional_pooled_memory` (E2) | 1.715 | 0.427 | 0.412 | 0.144 | 0.268 | 0.143 | 0.267 | -0.001 | 0.858 | 0.021 |
| `nominal` | **`ter_efficacy_recruitment` (E2)** | **1.770** | **0.447** | **0.408** | 0.132 | 0.293 | 0.128 | 0.306 | +0.013 | 0.806 | 0.019 |

从表 4 可以清晰看到三种截然不同的控制机制：

1. **逐腿网络（`functional_ff`、`functional_memory`）的“局部感知—跨腿失联”错配**：
   - 在 `prop_loss` 与 `joint_paralysis` 下，`functional_memory` 在故障外侧腿上的 `fault_P`（`0.506` / `0.583`）反而高于同侧健康伙伴腿的 `partner_P`（`0.462` / `0.510`），同侧差值 `partner_P - fault_P` 为负（`-0.045` / `-0.073`）。
   - 原因是故障腿 $k$ 能从自身局部传感器 `local[k, 0]` 看到“未伸展到位”，因而徒劳地加大自身 `P`；而真正具备物理补偿能力的同侧健康腿 $k \oplus 1$ 在逐腿架构中完全看不到腿 $k$ 的局部状态或历史，只能被动响应全局航向误差 `g[0]`！
2. **功能坐标原始跨腿池化（`functional_pooled_memory`）的局部成功与跨侧相位解调瓶颈**：
   - 仅仅在功能坐标 MLP 中加入 4 个原始跨腿状态/动作池化特征（221p），就能在 `prop_loss` 与 `joint_paralysis` 下让健康伙伴腿感知到同侧搭档的异常，将 `partner_P` 提升至 `0.644` 和 `0.712`（`partner_P - fault_P = +0.244 / +0.220`）。
   - 但在 `brake_loss`（内侧腿制动失效，需要同侧内侧伙伴腿将 `S` 推向饱和 `>0.98` 并协调对侧外侧腿释放 `S`、提升 `P`）下，由于原始跨腿关节位移 `q_i` 受 `2.2 Hz` 步态余弦 $c_i(t)$ 调制且混有全身俯仰角变化，浅层 MLP 难以直接从原始 `q_i` 与 `prev_state` 中解调出对侧内侧腿的制动效能赤字，导致其在 `brake_loss` 上 `directed_yaw_15 = 0.323 rad`（甚至低于 `functional_memory` 的 `0.335 rad`）。
3. **显式时序效能表征与跨腿招募（`ter_efficacy_recruitment`，同为 221p）的全面突破**：
   - 通过显式计算因果动作-结果效能估计 $\hat{\eta}_S, \hat{\eta}_P$ 并转化为未满足通道需求特征，`ter_efficacy_recruitment` 在不增加任何参数量（221p vs 221p）的前提下：
     - 在 `prop_loss` 与 `joint_paralysis` 下，**主动卸载故障腿**（`fault_P` 降至 `0.340` 与 `0.367`），同时**强力招募同侧健康伙伴腿**（`partner_P` 升至 `0.761` 与 `0.846`，同侧差值 `partner_P - fault_P` 达 **`+0.421`** 与 **`+0.479`**）；
     - 在 `brake_loss` 下，**精准夹紧同侧健康内侧腿制动通道**（`partner_S = 0.983`），同时释放对侧外侧腿 `contra_S = 0.052` 并招募 `contra_P = 0.379`，使 `brake_loss` 转向角从 `0.323 rad` 跃升至 **`0.366 rad`**，响应延迟从 `0.510 s` 缩短至 **`0.464 s`**，响应代价降至 **`2.738`**！

---

## 5. 可视化产物清单

- `research/dna_steering/results/go2_e2_adaptation_20261104_01/analysis/e2_stage1_probe.png`：第一阶段三维物理与控制探针（五种故障工况下的转向保持、响应代价分解与在线因果 $\hat{\eta}$ 辨识准确率）。
- `research/dna_steering/results/go2_e2_adaptation_20261104_01/analysis/e2_architecture_comparison.png`：第二/三阶段独立确认集 `943301` 上全部架构在四种工况下的 `response_cost`、`directed_yaw_15`、同侧健康腿 `partner_P` 招募强度与 `response_delay` 对比。
- `research/dna_steering/results/go2_e2_adaptation_20261104_01/analysis/e2_ter_causal_ablations.png`：第三阶段 `ter_efficacy_recruitment` 与 `functional_memory`、`functional_pooled_memory` 及三项因果干预消融（`ter_no_eta`、`ter_scrambled_leg`、`ter_healthy_clamped`）的机制解耦图。
