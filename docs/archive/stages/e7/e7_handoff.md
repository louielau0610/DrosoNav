# E7 最终交接：有限控制收尾与视觉决策接口

> 历史归档：本文保留本阶段的结果、协议与当时计划；当前任务以[当前主线](../../../current_mainline.md)为准。模型、原始数据与命令工作目录保持原位。

2026-11-05。[完整中文报告](e7_results.md)｜[协议、全部成功命令](e7_protocol.md)｜[实现索引](../../../modules/e7_implementation.md)｜[原理与边界](../../../modules/e7_principles.md)。

## 1. 已完成与停止决定

完成12672研究分支、128源运行、384完整评价回合、6决策头；研究物理零跌倒，已保存模拟时间35878.00秒含站立。另有1源回合和3条验证分支。两新头来源3701/3702完成初始方案与唯一一次在策略修订，仍只有航向、速度与恢复之间的折中。停止当前控制升级，未训练3703–3705，未生成/打开1443301，未启动新eta。不要自动重启已有批次或再扩大本轮。

修订相对冻结E6：故障速度收益0.002546 m，故障/恢复航向代价0.015092/0.011126 rad·s；恢复速度略差，未恢复1/32。新模型只作研究归档，不替换已冻结基线。结果限于两来源种子开发，95%区间是描述区间；不存在新的E7独立确认结论。

## 2. 暂用运动模块及依赖

暂用**冻结E6 closed_action**作为后续航向跟踪执行模块。速度误差较重要时保留**冻结E5 current**作为参照，人工heuristic继续保留。没有避障安全容差，不能宣称任一方案普遍无代价。

| 对象 | 实际入口，相对research/dna_steering |
|---|---|
| 暂用E6头 | results/go2_e6_frozen_study_20261104_01/models/closed_action/3601.npz至3605.npz |
| E5速度参照 | results/go2_e5_frozen_study_20261104_01/models/current/3501.npz至3505.npz |
| 初始E7归档 | results/go2_e7_initial_models_20261105_01/models/e7_long及e7_short，各3701/3702 |
| 修订E7归档 | results/go2_e7_revised_models_20261105_01/models/e7_revised_long，各3701/3702 |
| 继承干线/低层来源 | results/go2_e3_recovery_adaptation_study_20261104_01、results/go2_e2_adaptation_20261104_01/formal/models |
| 因果校准依赖 | results/go2_e3_phase_calibration_20261104_01/calibration.json |
| 调用适配 | go2/e7_control.py:actor_for；直接旧接口仍是go2/e6_control.py:E6Policy |

新入口3701+i按位置映射E6 3601+i、E5 3501+i与3301+i干线，i为0至4。不能将3701当作旧模型文件编号，也不能将这些模型叫五次全系统从零训练。

```python
from research.dna_steering.go2.e7_control import actor_for

actor = actor_for("closed_action", 3701)  # 加载已有3601，非新E7权重
actor.reset(1)
# 每20毫秒：obs=(global[1,7], local[1,4,5])，仅含当前可读反馈
command = actor(obs)  # [4,2]，FL/RL/FR/RR，每腿[S,P]，范围[0,1]
```

这段说明接口，不是独立机器人启动脚本。真实仿真入口`e7_train evaluate`复用原1秒站立及0.8秒起步；actor沿用0.84秒后允许偏移、在100毫秒边界首次选择的启动逻辑。保留公共活动滤波与低层，不把S/P输出直接当作关节位置或扭矩。

## 3. 实验及数据入口

| 已完成目录（results/下） | 内容 |
|---|---|
| go2_e7_prior_diagnosis_20261105_01 | E6开发六对代表轨迹与既有可行性摘要，无新物理 |
| go2_e7_validation_20261105_01 | 快照重放、短前缀、真实上一拍和效能屏蔽验证 |
| go2_e7_initial_3701_20261105_01、initial_3702_20261105_01 | 1442101，每种子128状态、4224物理分支，完整源轨迹 |
| go2_e7_initial_models_20261105_01 | 四头、训练选择、真实尺度与短/长标签诊断 |
| go2_e7_initial_dev_20261105_01 | 1442201，五方法×两来源×16世界×健康/受损＝320回合 |
| go2_e7_initial_analysis_20261105_01 | 初始开发派生统计，保留原阶段结果 |
| go2_e7_onpolicy_3701_20261105_01、onpolicy_3702_20261105_01 | 分别1442102/1442103，各64新状态、2112分支 |
| go2_e7_revised_models_20261105_01 | 每头192状态的两修订头、训练协议和选择 |
| go2_e7_revised_dev_20261105_01 | 修订两来源×16世界×健康/受损＝64回合，仅新方法 |
| go2_e7_final_analysis_20261105_01 | 合并384回合、健康配对、逐种子/工况、描述区间、图、响应曲线、预算与停止记录 |

所有简写第二目录也有`go2_e7_`前缀。源回合在`sources/`，评价完整轨迹在`traces/<method>/<seed>/NNN_H.npz`，H=0健康、H=1受损。最终episodes.csv的run列指向所属物理批次；不是将轨迹只保存在分析目录。

研究分支的short/long分别是同一物理尾段的前缀与全段；文件中代价八列定义见实现文档，不把两个标签各算一条新分支。模型与校准依赖均保留，不移动或覆盖E0–E6产物，独立side_branch_yaw未合入。

全部采集/拟合/评价实际成功命令见[e7_protocol.md](e7_protocol.md)。这些命令的输出目录已存在，复现实验必须改用新输出目录，不能原样重启。仅重新分析已有384回合可执行下述已验证入口，`--out`必须指定新目录；不运行物理或训练：

```powershell
.\.venv-go2\Scripts\python.exe -m research.dna_steering.go2.e7_analysis --out research/dna_steering/results/go2_e7_reanalysis_new --inputs research/dna_steering/results/go2_e7_initial_dev_20261105_01 research/dna_steering/results/go2_e7_revised_dev_20261105_01
```

`reanalysis_new`是供未来使用的输出名称，未在本轮执行；本轮实际成功的分析输出为`go2_e7_final_analysis_20261105_01`。

## 4. 适用条件、代价和未解决问题

当前证据限于平地三维MuJoCo Go2、既有turn_start/reversal、单腿prop_loss/brake_loss、原强度和ramp/repeat日程。没有实机、跨形态、多腿损伤、视觉避障或任意高速操作保证。

新开发中E6受损调用约0.773 ms/20毫秒，其中外部tracker约0.232 ms；修订约0.772/0.233 ms。含继承的未用tracker，四worker并发分批均值不等于最坏执行时间。传感器端到端时延、通信/实机执行时延未知，不能拿这两个均值直接作碰撞安全预算。物理采集/评价墙钟和1267.90秒；拟合CPU、每头600次更新，全部拟合/分析独立墙钟未分别记录。

E6在本开发中配对未恢复为0/32，但此前五来源独立E6确认仍有5.625%未恢复，不能将新开发零删失当作已经解决恢复。恢复阈值描述回归自身健康轨迹，健康轨迹本身的转向和速度误差仍存在。修订版故障速度局部增益伴随航向、健康质量与删失代价。局部候选可行不保证头能学到、策略能持续实现；训练收敛及唯一瓶颈未知。

本轮没有新eta实验。保留E6故障期效能线索，主要额外故障航向区间跨零、恢复无优势；不将未开展对照写成效能无用。是否需要更长历史、简单自适应或连接组机制留给后续证据判断。

## 5. 一页接口：视觉决策与运动能力

| 接口项 | 当前可交付内容与限制 |
|---|---|
| 目标 | 世界航向目标rad、机体前向速度目标m/s；只在当前时刻进入高层观测，未来目标日程不交给actor |
| 频率与动作 | 观测/原始S/P输出50Hz；33候选再决策10Hz；公共低层100Hz，物理步由既有advance保持；四腿顺序FL/RL/FR/RR，每腿[S,P]∈[0,1] |
| 当前7维全局量 | sin/cos航向误差、机体vx/0.5、vy/0.5、偏航角速度、目标速度/0.5、速度误差/0.5 |
| 每腿5维局部量 | 归一化足端前后位置、机体系足端前后速度、接触、步态相位sin及cos；四腿共20维 |
| 自身因果状态 | 上一次20毫秒真实S/P输出；当前action头的8效能通道为零；继承干线与tracker有各自在线状态，未输入环境故障标签 |
| 仅用于训练/评价 | 真实故障腿/效能/日程、健康配对、分支最优、恢复标签、未来任务；姿态/身体完整状态另存为诊断，当前27维头输入不包含完整姿态 |
| 响应数据 | 完整traces含target、body、raw、previous、filtered、action、correction、eta、excitation；body为xyz、roll/pitch/yaw、机体系线速度、机体系角速度 |
| 时间对齐 | trace.time为20毫秒区间终点；observation/previous/raw/target/action/correction/eta/excitation对应起点time−0.02，body/error/speed_error/filtered/fall为执行后终点；误差仍相对区间起点给定目标。未来建预测数据须保留此因果对齐 |
| 健康/受损配对曲线 | final_analysis的response_reversal_prop_loss、response_turn_start_prop_loss、response_reversal_brake_loss.npz及原始全部traces；保存实际命令、转向、速度与恢复响应，可作限定分布的能力预测数据来源，尚非能力上限标签 |
| 已测调用开销 | 暂用E6本机并发平均约0.773 ms；传感/通信及实机延时未知 |
| 未测能力 | 最大可持续转向率、转向半径、制动距离、碰撞安全边界、不同视觉条件下可行避障动作均未知；不能从当前航向/速度误差换算 |

下一阶段待检验假设：**相同障碍视觉下，机器人当前转向/制动能力变化是否会改变应选择的避障动作；在怎样的碰撞时间压力和实际传感/执行时延下，即时反馈来不及，必须预先预测自身运动能力。** 条件应来自自然场景与实测时延，不为让记忆/效能获胜故意削弱反应式基线。至少比较强反应式控制和合理简单预测；是否引入效能、历史或连接组结构由结果决定。本轮没有运行这一研究。

独立控制论文的核心证据尚不充分，本轮建议并入上述研究作为执行模块与限制说明。生物学解释仅为果蝇运动功能分工启发，未建立MaleCNS特定连接组计算对应关系。无需提交或推送仓库。
