# E1偏航响应修复与同S/P域可达性：正式结果

> 历史归档：本文保留本阶段的结果、协议与当时计划；当前任务以[当前主线](../../../current_mainline.md)为准。模型、原始数据与命令工作目录保持原位。

[E1交接与决策](e1_handoff.md) | [E0交接](../e0/e0_handoff.md) | [支线解码研究（独立未合入主线）](../../../../research/dna_steering/side_branch_yaw/REPORT.md)

结果目录：`research/dna_steering/results/go2_e1_response_20261103_01`（预检：`preflight.json`；阶段0可达性：`reachability/`；阶段1/2训练与独立确认：`formal/`与`analysis/`）。主线代码`policy.py`、`go2/control.py`与已打开E0确认集`743301`均未修改。

---

## 1. 支撑相端点位移定理与阶段0同域可达性（40配对情景，200物理回合）

### 1.1 主线`control.py`支撑相单向性定理

在未修改的`Go2Plant.step`（`go2/control.py:124-137`）中，足端局部纵向位置由
$$\ell(S, P, c) = -0.03 S + (0.03 - 0.03 S + 0.04 P)c$$
决定，其中完整支撑相$u \in [0, 0.70]$满足$c(0)=+1$（触地TD）与$c(0.70)=-1$（离地LO）。因此对任意时变轨迹$(S(t), P(t)) \in [0, 1]^2$，单次完整支撑相端点纵向位移恒为：
$$\Delta \ell_{\text{stance}} = \ell_{\text{LO}} - \ell_{\text{TD}} = -0.06(1 - S_{\text{TD}}) - 0.04(P_{\text{TD}} + P_{\text{LO}}) \le 0$$
网格穷举验证（`reachability/result.json`）：
- 最大完整支撑相位移：`0.00000 m`（仅在$S_{\text{TD}}=1, P_{\text{TD}}=P_{\text{LO}}=0$即完全制动锁腿时取到）
- 最小完整支撑相位移：`-0.21000 m`（外侧腿全速后划推进躯干前进）
- **物理推论**：主线S/P解码下内侧腿无法在完整支撑相向后倒步，因此原地快速转向必然是以内侧腿锁止（$S_{\text{in}}=1, P_{\text{in}}=0$）为支点、外侧腿大幅后划（$S_{\text{out}}=0, P_{\text{out}} \in [0.28, 1]$）的**支点转向（pivot turn）**，伴随约`0.053 m/s`的几何前漂。E0的`early_speed_iae / 0.04`直接惩罚该前漂，导致快速支点转向在E0旧`task_cost`下反而比不转向劣`+0.398`。

### 1.2 阶段0同域可达性汇总（种子`810101`，20基础世界×2镜像=40情景/控制器）

源文件：`results/go2_e1_response_20261103_01/reachability/summary.csv`、`paired_comparisons.csv`。

| 控制器 | 类别 | `response_cost`↓ | 旧`task_cost`↓ | `directed_yaw_05` (rad)↑ | `directed_yaw_15` (rad)↑ | `response_delay` (s)↓ | `censored`↓ | `speed_mae` (m/s)↓ | `pivot_adj_speed_mae`↓ | `mean_S` | `mean_P` | `fall` | `response_pass`↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `reference_original` | E0原始教师 | 2.13401 | 2.18719 | 0.02137 | 0.15086 | 0.66188 | 0.00000 | 0.02304 | 0.02108 | 0.45225 | 0.00380 | 0.0 | 0.200 |
| `reference_tuned_e0` | E0旧目标调参教师 | 2.47628 | **2.12309** | 0.00832 | 0.07025 | 1.01938 | 0.40625 | 0.02059 | 0.01979 | 0.48071 | 0.00037 | 0.0 | 0.200 |
| `responsive_static_sp` | 同观测因果教师（E1采用） | 1.47226 | 2.58534 | 0.10156 | **0.41489** | 0.35312 | 0.00000 | 0.04316 | 0.04162 | 0.46841 | 0.06077 | 0.0 | 0.850 |
| `responsive_phase_sp` | 同观测相位调制S/P | 1.42215 | 2.52578 | 0.12103 | **0.41650** | 0.31875 | 0.00000 | 0.04329 | 0.04174 | 0.41370 | 0.06023 | 0.0 | 0.850 |
| `privileged_shooting_sp` | 特权短时窗物理打靶上界 | **1.39694** | 2.50385 | **0.12730** | **0.45077** | **0.31094** | 0.00000 | 0.04165 | 0.04090 | 0.43413 | 0.09084 | 0.0 | **1.000** |

**配对区间（相对`reference_original`，20基础世界分层配对）**：
- `reference_tuned_e0`（E0旧`task_cost`调参）：旧`task_cost`变化`-0.06410`（95% CI `[-0.09720, -0.02585]`），但`directed_yaw_15`下降`-0.08061 rad`（95% CI `[-0.10102, -0.05886]`），`response_delay`恶化`+0.35750 s`（95% CI `[+0.27625, +0.42939]`）。直接证实E0旧`task_cost`把教师推向“降增益少转弯”。
- `responsive_static_sp`（E1因果教师）：`directed_yaw_15`提升**`+0.26403 rad`**（95% CI **`[+0.20819, +0.31437]`**），`directed_yaw_05`提升**`+0.08019 rad`**（95% CI **`[+0.06716, +0.09196]`**），`response_delay`缩短**`-0.30875 s`**（95% CI **`[-0.44500, -0.19623]`**），`response_cost`降低**`-0.66176`**（95% CI **`[-0.83626, -0.46256]`**）。
- `turn_start`原地vs行进拆解（`reachability/turn_start_standstill_vs_moving.csv`）：
  - **行进中转向（moving）**：`responsive_static_sp`的1.5s偏航从`0.20460 rad`升至**`0.50358 rad`**（特权打靶`0.54293 rad`），`speed_mae = 0.02813 m/s`，延迟`0.330 s`。
  - **原地转向（standstill）**：`responsive_static_sp`的1.5s偏航从`0.05958 rad`升至**`0.32080 rad`**（特权打靶`0.43111 rad`），延迟从`1.270 s`降至**`0.330 s`**，0跌倒。

---

## 2. 阶段1与阶段2：主线6方法×5新种子独立确认（7,200确认回合，最终预算4,800回合）

确认集使用全新种子`843301`（10独立基础世界×2镜像×4动力学条件×2相位=160情景/模型；6方法×5种子`2301–2305`=30个独立模型，每模型600次监督更新+16轮物理ES搜索，在检查点`0, 8, 16`共运行7,200物理确认回合）。

### 2.1 最终预算（16轮ES）全条件汇总

源文件：`results/go2_e1_response_20261103_01/analysis/summary_overall.csv`。

| 方法 | 架构与参数 | 训练教师与闭环目标 | `response_cost`↓ | 旧`task_cost`↓ | `directed_yaw_05` (rad)↑ | `directed_yaw_15` (rad)↑ | `response_delay` (s)↓ | `censored`↓ | `event_rel_heading_iae`↓ | `speed_mae` (m/s)↓ | `progress_def_05`↓ | `prestop_def`↓ | `mean_S` | `mean_P` | `fall`↓ | `response_pass`↑ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `functional_e0_control` | 功能记忆 181p | E0原教师 + E0 `task_cost` | 2.35386 | **2.36070** | 0.01478 | 0.13440 | 0.75191 | 0.04219 | 0.79969 | **0.02790** | 0.60927 | 0.11737 | 0.46437 | 0.02187 | **0.0000** | 0.16375 |
| `functional_teacher_only` | 功能记忆 181p | E1新教师 + E0 `task_cost` | 1.78567 | 2.80329 | 0.07402 | 0.32397 | 0.43861 | **0.02031** | 0.63507 | 0.05124 | 0.12264 | 0.00472 | 0.44185 | 0.08922 | **0.0000** | **0.80000** |
| `functional_repaired` | 功能记忆 181p | E1新教师 + E1 `response_cost` | 1.77666 | 2.83999 | **0.08099** | 0.34175 | 0.42783 | 0.02188 | 0.61819 | 0.05312 | 0.08488 | 0.00023 | 0.44799 | 0.10126 | **0.0000** | 0.76875 |
| `functional_ff` | 功能前馈 161p | E1新教师 + E1 `response_cost` | **1.74843** | 2.82456 | 0.08061 | **0.35408** | **0.42419** | **0.02031** | **0.61260** | 0.05168 | **0.07824** | **0.00018** | 0.47446 | 0.10165 | **0.0000** | 0.71500 |
| `generic_repaired` | 普通记忆 181p | E1新教师 + E1 `response_cost` | 2.65853 | 2.92567 | 0.00876 | 0.19480 | 0.69470 | 0.03516 | 0.76913 | 0.06049 | 0.59625 | 0.09250 | 0.41894 | 0.04692 | 0.0025 | 0.19875 |
| `generic_gru` | 普通GRU 170p | E1新教师 + E1 `response_cost` | 2.81003 | 3.03487 | 0.02047 | 0.16351 | 0.76219 | 0.20156 | 0.75871 | 0.07231 | 0.53649 | 0.10681 | 0.53568 | 0.13884 | **0.0000** | 0.14750 |

### 2.2 主比较与次级比较（5训练种子×基础世界分层配对Bootstrap区间）

源文件：`results/go2_e1_response_20261103_01/analysis/primary_comparisons.json`、`secondary_comparisons.csv`。正`benefit`均表示候选方法（右侧）优于参考方法（左侧）。

| 比较对（参考 vs 候选） | 指标 | 候选净收益 (`benefit`) | 置信区间 (`[low, high]`) | 置信度 | 因果含义 |
|---|---|---:|---:|---:|---|
| `functional_e0_control` vs `functional_repaired` | `response_cost` (↓) | **`+0.57720`** | **`[+0.24239, +0.91236]`** | 98.33% | 教师+目标联合修复主效应显著为正 |
| `functional_teacher_only` vs `functional_repaired` | `response_cost` (↓) | `+0.00901` | `[-0.02504, +0.04501]` | 98.33% | 综合响应代价的大头（98.4%）来自教师解锁 |
| `generic_repaired` vs `functional_repaired` | `response_cost` (↓) | **`+0.88187`** | **`[+0.45015, +1.37241]`** | 98.33% | 高偏航需求下功能坐标先验显著优于同参数普通记忆 |
| `functional_e0_control` vs `functional_repaired` | `directed_yaw_15` (rad ↑) | **`+0.20735`** | **`[+0.14135, +0.26848]`** | 95.00% | 1.5s定向偏航进展从`0.13440`升至`0.34175 rad`（2.54倍） |
| `functional_e0_control` vs `functional_repaired` | `directed_yaw_05` (rad ↑) | **`+0.06621`** | **`[+0.03944, +0.09008]`** | 95.00% | 0.5s早期偏航进展从`0.01478`升至`0.08099 rad`（5.48倍） |
| `functional_e0_control` vs `functional_repaired` | `response_delay` (s ↓) | **`+0.32408`** | **`[+0.16369, +0.55766]`** | 95.00% | 响应延迟从`0.75191 s`降至`0.42783 s` |
| `functional_e0_control` vs `functional_repaired` | 旧`task_cost` (↓) | `-0.47929` | `[-0.65966, -0.29037]` | 95.00% | 印证旧`task_cost`与真实快速偏航负相关 |
| `functional_teacher_only` vs `functional_repaired` | `directed_yaw_15` (rad ↑) | **`+0.01778`** | **`[+0.01046, +0.02521]`** | 95.00% | 闭环目标修复单独避免ES回退偏航幅度 |
| `functional_teacher_only` vs `functional_repaired` | `directed_yaw_05` (rad ↑) | **`+0.00697`** | **`[+0.00386, +0.01036]`** | 95.00% | 闭环目标修复单独提升早期启动速度 |
| `functional_teacher_only` vs `functional_repaired` | `response_delay` (s ↓) | **`+0.01078`** | **`[+0.00539, +0.01662]`** | 95.00% | 闭环目标修复单独缩短响应延迟 |
| `generic_repaired` vs `functional_repaired` | `directed_yaw_15` (rad ↑) | **`+0.14695`** | **`[+0.07983, +0.21508]`** | 95.00% | 功能坐标比同参数普通记忆多转`+0.14695 rad` |
| `generic_gru` vs `functional_repaired` | `response_cost` (↓) | **`+1.03337`** | **`[+0.52326, +1.62086]`** | 95.00% | 功能坐标显著优于170p普通GRU |
| `generic_gru` vs `functional_repaired` | `directed_yaw_15` (rad ↑) | **`+0.17824`** | **`[+0.08955, +0.27944]`** | 95.00% | 功能坐标比普通GRU多转`+0.17824 rad` |
| `functional_ff` vs `functional_repaired` | `response_cost` (↓) | `-0.02823` | `[-0.06496, +0.00468]` | 95.00% | 161p前馈与181p记忆代价基本持平 |
| `functional_ff` vs `functional_repaired` | `directed_yaw_15` (rad ↑) | `-0.01233` | `[-0.01596, -0.00908]` | 95.00% | 161p前馈1.5s偏航略高于181p记忆（无需递归记忆） |

### 2.3 任务族分解（`by_task_family.csv`）

在真正考验偏航响应的三个核心任务族（`turn_start`、`reversal`、`combined`）以及急停任务族（`turn_stop`）上：

| 任务族 | 方法 | `response_cost`↓ | 旧`task_cost`↓ | `directed_yaw_05`↑ | `directed_yaw_15`↑ | `response_delay`↓ | `event_rel_heading_iae`↓ | `prestop_def`↓ | `poststop_hold`↓ | `response_pass`↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `turn_start` | `functional_e0_control` | 2.92618 | **2.94351** | 0.02049 | 0.12865 | 1.03888 | 1.35895 | 0.00000 | 0.00000 | 0.00000 |
| `turn_start` | `functional_teacher_only` | 1.91450 | 3.34812 | 0.10156 | 0.39760 | 0.40250 | 1.00739 | 0.00000 | 0.00000 | **0.95000** |
| `turn_start` | `functional_repaired` | 1.87581 | 3.35706 | 0.10952 | **0.42149** | 0.39500 | 0.97346 | 0.00000 | 0.00000 | 0.89375 |
| `turn_start` | `functional_ff` | **1.86616** | 3.33832 | **0.11129** | **0.43600** | **0.39350** | **0.95506** | 0.00000 | 0.00000 | 0.46250 |
| `turn_start` | `generic_repaired` | 3.17806 | 3.63387 | 0.03286 | 0.24697 | 0.74475 | 1.24116 | 0.00000 | 0.00000 | 0.01250 |
| `turn_start` | `generic_gru` | 3.23649 | 3.52850 | 0.02963 | 0.19012 | 0.84263 | 1.28331 | 0.00000 | 0.00000 | 0.09375 |
| `reversal` | `functional_e0_control` | 2.63039 | **2.97908** | 0.02328 | 0.20383 | 0.76075 | 1.30346 | 0.00000 | 0.00000 | 0.00000 |
| `reversal` | `functional_teacher_only` | 2.12020 | 3.76925 | 0.09289 | 0.40440 | 0.52287 | 1.08142 | 0.00000 | 0.00000 | 0.69375 |
| `reversal` | `functional_repaired` | 2.08432 | 3.80447 | 0.10376 | **0.42602** | 0.50125 | 1.05208 | 0.00000 | 0.00000 | 0.58750 |
| `reversal` | `functional_ff` | **2.04854** | 3.78858 | **0.10641** | **0.44091** | **0.48069** | **1.04264** | 0.00000 | 0.00000 | **0.73750** |
| `reversal` | `generic_repaired` | 3.00544 | 3.81135 | 0.01143 | 0.24479 | 0.83650 | 1.28998 | 0.00000 | 0.00000 | 0.00000 |
| `reversal` | `generic_gru` | 3.26414 | 3.85337 | 0.03087 | 0.21555 | 0.88100 | 1.24936 | 0.00000 | 0.00000 | 0.00625 |
| `combined` | `functional_e0_control` | 3.15704 | **3.60289** | 0.02107 | 0.17070 | 0.85450 | 1.33603 | 0.00000 | 0.00000 | 0.00000 |
| `combined` | `functional_teacher_only` | **2.23680** | 4.12426 | 0.10067 | 0.40018 | 0.54112 | 1.08652 | 0.00000 | 0.00000 | **0.46250** |
| `combined` | `functional_repaired` | 2.24683 | 4.17099 | **0.10757** | 0.41898 | **0.53319** | 1.06544 | 0.00000 | 0.00000 | 0.38750 |
| `combined` | `functional_ff` | 2.25641 | 4.19668 | 0.10601 | **0.42574** | 0.53425 | **1.06530** | 0.00000 | 0.00000 | 0.37500 |
| `combined` | `generic_repaired` | 3.25000 | 4.00968 | 0.01570 | 0.22623 | 0.85706 | 1.31452 | 0.00000 | 0.00000 | 0.00000 |
| `combined` | `generic_gru` | 3.45438 | 4.22807 | 0.03605 | 0.21436 | 0.88962 | 1.26089 | 0.00000 | 0.00000 | 0.00000 |
| `turn_stop` | `functional_e0_control` | 1.67458 | **1.24598** | -0.00573 | 0.03443 | 0.35350 | 0.00000 | 0.58685 | **0.50788** | 0.00000 |
| `turn_stop` | `functional_teacher_only` | 1.15224 | 1.70565 | 0.00096 | 0.09369 | 0.28794 | 0.00000 | 0.02358 | 0.88391 | **1.00000** |
| `turn_stop` | `functional_repaired` | **1.14012** | 1.78825 | **0.00311** | 0.10051 | **0.28188** | 0.00000 | 0.00115 | 0.91945 | **1.00000** |
| `turn_stop` | `functional_ff` | 1.14970 | 1.77548 | -0.00130 | **0.11368** | 0.28831 | 0.00000 | **0.00092** | 1.02537 | **1.00000** |
| `turn_stop` | `generic_repaired` | 2.33189 | 1.95089 | -0.02495 | 0.06121 | 0.34050 | 0.00000 | 0.46248 | 1.21283 | 0.05000 |
| `turn_stop` | `generic_gru` | 2.39146 | 2.06083 | -0.01467 | 0.03402 | 0.43550 | 0.00000 | 0.53406 | 1.03043 | 0.18125 |

### 2.4 动力学扰动条件与最差种子表现（`summary_by_condition.csv`、`worst_seed_by_method.csv`）

- **四类动力学条件下的1.5s偏航进展（`directed_yaw_15`）与响应代价（`response_cost`）**（注：按冻结源码`e1_world.py:269-275`勘误实际配置：`traction`为单腿`(j%2)+2*mirror`在`[onset, 4.75]s`足端摩擦降至`foot_friction=0.05`；`motor`为全局执行器时间常数在`onset+0.10s`增至`motor_tau=0.022/0.026s`；`combined`为二者同时叠加）：
  - `nominal`（名义摩擦`0.8`/执行器`motor_tau=0.008s`）：`functional_repaired`达到`0.39150 rad`（`response_cost = 1.61697`），`functional_ff`达到`0.40288 rad`（`response_cost = 1.59182`），而`functional_e0_control`仅为`0.13274 rad`（`response_cost = 2.31903`）。
  - `traction`（单腿足端摩擦降至`0.05`）：`functional_repaired`达到`0.38601 rad`（`response_cost = 1.66454`），`functional_ff`达到`0.39807 rad`（`response_cost = 1.62672`），0跌倒。
  - `motor`（全局执行器时间常数慢化至`0.022/0.026s`）：`functional_repaired`达到`0.27974 rad`（`response_cost = 1.93432`），仍显著高于`functional_e0_control`的`0.13954 rad`（`response_cost = 2.34938`）。
  - `combined`（全局慢电机`0.022/0.026s`+单腿低摩擦`0.05`同时发生）：`functional_repaired`达到`0.30976 rad`（`response_cost = 1.89082`），`functional_ff`达到`0.32437 rad`（`response_cost = 1.86365`），0跌倒。
- **最差种子稳定性（`worst_seed_by_method.csv`）**：
  - `functional_repaired`在5个种子（`2301–2305`）中的最差种子（`2305`）`response_cost = 1.78482`、`directed_yaw_15 = 0.34338 rad`、`fall = 0.0`，种子间极差仅`0.02544`。
  - `functional_ff`最差种子（`2301`）`response_cost = 1.77421`、`directed_yaw_15 = 0.35586 rad`、`fall = 0.0`。
  - 相比之下，`generic_repaired`最差种子（`2301`）`response_cost = 2.89553`且发生2次跌倒（`fall = 0.0125`）；`generic_gru`最差种子（`2302`）`response_cost = 3.41288`、`directed_yaw_15 = 0.03428 rad`（`46.1%`右删失）。

### 2.5 预算0→8→16闭环轨迹分离（`nominal_turning_progression.csv`）

在名义条件三类转向任务族（`turn_start`、`reversal`、`combined`）上，`functional_teacher_only`与`functional_repaired`从完全相同的监督起点（`budget = 0`：`directed_yaw_15 = 0.49088 rad`，`response_delay = 0.40533 s`）出发：
- **`functional_teacher_only`（沿用E0 `task_cost`做ES）**：旧`task_cost`从`3.72242`降至`3.68590`，但1.5s偏航进展从`0.49088 rad`回退至`0.45989 rad`（損失`-0.03099 rad`），延迟从`0.40533 s`升至`0.41500 s`。
- **`functional_repaired`（使用E1 `response_cost`做ES）**：`response_cost`从`1.95971`降至`1.86996`，1.5s偏航进展保持在`0.48823 rad`（几乎无损），延迟保持`0.40467 s`。

---

## 3. 独立支线（`side_branch_yaw`）对照摘要（未合入主线）

详细报告见[支线研究报告](../../../../research/dna_steering/side_branch_yaw/REPORT.md)，结果目录：`research/dna_steering/results/go2_side_branch_yaw_20261103_01`。
在相同40个配对世界（种子`810101`）上：
- 主线单向解码`mainline_unidirectional`原地1.5s偏航为`0.32080 rad`，伴随`speed_mae = 0.05300 m/s`的支点前漂。
- 支线`branch_b1_bistride`（允许$S > 0.72$平滑进入双向倒步，参数`s_reverse_gain = 0.045`）将原地1.5s偏航提升至**`0.45005 rad`**（`+40.3%`），同时将原地前漂`speed_mae`降至**`0.03418 m/s`**（`-35.5%`），全集`response_cost`降低`-0.13049`（95% CI `[-0.18189, -0.07200]`），0跌倒。
- 支线`branch_b4_bistride_lateral`（双向步幅+微小外展耦合）将全集1.5s偏航推至`0.46716 rad`（原地`0.47132 rad`），`response_cost`降低`-0.15928`（95% CI `[-0.21433, -0.09702]`），0跌倒。
- 该支线完全隔离于`research/dna_steering/side_branch_yaw/`，**未合入主线`go2/control.py`**。
