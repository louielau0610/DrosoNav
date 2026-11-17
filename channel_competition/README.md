# 果蝇机制启发的直接神经避障

本目录是项目唯一导航主线。学习网络直接驱动机身速度和转向，拥有完整动作权限；神经回合不依赖公共规划器。2026-11-16 起，全部身体／感知／训练标定／评价／录像接口统一为足式 Go2。当前研究候选仍为 v9 增益 24，导航参数未因底座迁移而更新；轮足历史进度已归档，不能将其成绩写成足式结果。

## 普通GRU配对学习对照

2026-11-17 新增 [DirectionalGRUNetwork](gru_navigation.py#L12)，检查点架构名为 `directional_gru_v1`。它与 v9 共用 `directional_field` 和 `MotionAnticipation`，包含相同的 64 方向场、运动预估、有符号 XY 运动及前后逼近信息；13 维自身／目标观测与这些特征拼成 719 维输入，经 32 维感觉映射进入标准 `GRUCell(32,32)`，直接输出前进／后退和转向。身体、速度上限、定位与对象跟踪、到达及接触评价均沿用足式 Go2。没有给 GRU 未来运动日程、真实位姿或额外动作接管。价值头读取采样前状态和当前感觉特征，并与策略梯度隔离。

这是**从新初始化开始的完整控制器对照**，不拿已有多轮调参／训练的增益 24 权重与新 GRU 比。功能网络仅把运动方向连接初值设为此前选定的 24；此项开发先验明确保留。两者运动编码初值和学习率相同、之后独立学习，因此“共享表示”指代码与可用信息相同，不能声称训练后每个特征数值仍相同。功能网络保留持续意图和制动前探索，GRU 使用普通高斯运动探索、确定性均值部署；它们的探索位置和组织并不等价。本轮能比较整套方法的学习表现，尚不能单独归因于记忆或功能组织。

| 规模 | 功能网络 v9 | 普通 GRU |
| --- | ---: | ---: |
| 可训练参数（含价值头） | 23,224 | 33,676 |
| 部署参数 | 8,181 | 29,449 |
| 循环状态标量 | 193 | 32 |

入口 [gru_comparison.py](gru_comparison.py) 固定三个配对种子 97121–97123。每个模型先做 16 次相同空场可微预热，再做 32 次 PPO 采样更新，每次 32 个世界、320 步；PPO 轮次、回报、学习率和梯度限制共用现有实现。训练采样为 12.5% 近目标、12.5% 纯静态、75% 完整冲突场景，不借用成熟网络的成功轨迹或历史中途起点。任务、观测、意图、运动探索及优化器各用分离的随机流；同种子不意味着不同物理路径上的可见性噪声逐值相同。每八次更新记录固定部署探测，最终统一使用第 32 次权重，不挑最佳种子或中间权重。

训练任务为两个交替静态墙加一个 0.45 m/s 横穿物体及其镜像，目标长 8.8 m。环境起始相位变化 0–0.5 s；物理测试另将横穿日程提前／推迟 2 s，几何与速度不变。三种时刻、两个镜像、三个训练种子、两个方法共 36 例；首个预先选定种子另做四静态墙迁移的四例。普通任务截止 40 s，四静态迁移截止 55 s，均使用最终训练权重。

成功仍要求真实中心进入 8 cm 标记范围且无实际接触、越界或过度倾斜，不要求停稳。另记远离终点时“一秒净位移不足 6 cm”的总时间和最长连续时间；它包含主动等待，只作运动诊断，不增加失败规则。代理的包络穿透失败与物理接触分别报告。谁更快完成只比较安全完成回合；未完成时不把提前失败写成速度优势。学习图的更新 0 已包含共同的 16 次预热，不是未经学习的初始策略。

6 项针对性检查覆盖共享运动信息、循环概率重放、价值梯度隔离、检查点／身体指令接口、一次实际 PPO 更新、无历史轨迹的采样和时刻偏移。原有 [motion_direction_candidate.pt](models/motion_direction_candidate.pt) 与默认模型不替换。

六份训练和 40 个 MuJoCo 回合均已完成，最终权重保存在 [models/gru_comparison_01](models/gru_comparison_01)。主比较的物理结果如下，每格保留全部三个训练种子和两个镜像；“通过”是尾部越过所有物体且此前无接触、越界或过度倾斜，不代替终点完成。

| 相遇日程 | 功能网络：安全通过／完整成功／接触 | GRU：安全通过／完整成功／接触 |
| --- | --- | --- |
| 原日程，6 例／方法 | 6/6；0/6；0/6 | 0/6；0/6；1/6 |
| 提前 2 s，6 例／方法 | 6/6；0/6；0/6 | 0/6；0/6；1/6 |
| 推迟 2 s，6 例／方法 | 6/6；0/6；0/6 | 0/6；0/6；0/6，另 1 例越界 |
| 四静态迁移，仅首种子，2 例／方法 | 1/2；0/2；0/2 | 0/2；0/2；2/2 |

在普通 18 例中，功能网络的最接近终点距离平均 0.437 m，范围 0.244–0.897 m；GRU 平均 6.138 m。功能网络已通过障碍但未在 40 s 内完成 8 cm 到达。GRU 的首个种子存在墙边失败，后两个种子主要在起点附近绕圈：路程约 8 m，最接近终点仍约 7 m。远处一秒净位移不足 6 cm 的平均累计时间为 0.413／2.503 s，但此指标会漏掉持续绕圈，也包含主动等待，不能单独作为“更少停滞”的结论。[全部轨迹图](results/gru_comparison_01/trajectories.png)包含三种日程、两侧镜像及所有种子。

**本轮尚不能回答谁更快学会完整冲突任务。** 所有六份训练的混合任务采样及固定部署探测均没有完整成功；功能网络在 PPO 更新 0（共同预热之后）已经能较多通过第一道静态墙，后续曲线没有建立完整成功。因此物理上的推进差异不能直接解释为 PPO 学得更快。GRU 的代理失败率下降，但后两个种子最后出现无效绕行；“不失败”与“学会完成”必须分开。[学习曲线](results/gru_comparison_01/learning.png)保留这些负结果。没有安全完成样本，完成时间保持缺失，双方普通任务的截止惩罚时间均为 40 s。

功能网络在相遇时刻变化后仍能通过此组障碍，但不能据此断言动态预测更强：全部接触事件发生在静态墙；两者都没有碰到移动物体。功能网络的 18 例中，仅 9 例最近接近时物体仍在移动，提前组的最近接近全部发生在物体停止之后。各例保存最近接近时刻、物体速度和机器人速度。此批属于开发对照，参数量、状态规模、运动连接初值、探索组织及独立学习后的前端权重仍有差别；下一步需要先建立双方可获得完整成功的短冲突课程，再用统一探索或针对功能组织的替代结构逐步辨别来源。

相同的是起点数量、每次最大采样长度及优化器预算，不是有效转移数量：失败后冻结导致功能网络累计 1,066,121 条有效训练转移、GRU 为 819,003 条。六份训练合计 192 次 PPO 采样更新、96 次预热更新、1,248 个实际优化器步骤；分配 2,260,992 条训练转移，其中有效 1,885,124 条。固定探测另有 960 回合、307,200 步容量，不进入训练。训练 worker 墙钟相加 3,149.38 s，存在并行和资源争用，不能当作公平计算速度测量。40 个物理回合合计 1,800 s 仿真（导航 1,660 s，身体初始化 140 s）、521.12 s worker 墙钟。两次离线几何审计、两段渲染及一次合成共 86.86 s 渲染墙钟，无新增物理回放；没有外部导航权重复用或身体重训，费用未知。

[同场景对比视频](results/gru_comparison_01/video/comparison.mp4)选用预先确定的首个种子 97121、正常日程正向例，并非挑选最佳结果。25 fps、1280×1080、42.96 s，共同时钟和 1 倍速；完整保留两个未完成结尾，包络余量与实际接触分开。已查看中间及结尾画面并核对编码帧。场景见 [gru_comparison_01_cases.json](evidence/gru_comparison_01_cases.json)，分项数据、预算和原始记录索引见 [完整证据](evidence/gru_comparison_01.json)。

```powershell
python -m channel_competition.gru_comparison prepare --output channel_competition/results/gru_reproduce
foreach ($method in 'bio','gru') {
    foreach ($trialSeed in 97121,97122,97123) {
        python -m channel_competition.gru_comparison train --output channel_competition/results/gru_reproduce --method $method --seed $trialSeed
    }
}
python -m channel_competition.gru_comparison evaluate --output channel_competition/results/gru_reproduce --workers 3
python -m channel_competition.gru_comparison report --output channel_competition/results/gru_reproduce
```

## 终点标记到达与代理余量修复

2026-11-17 按用户新口径取消停稳要求。当前把“位姿与终点十字重合”落实为机器人中心进入标记圆，半径取现有十字半长 0.08 m；不是整个保守包络擦到终点即到达。速度、朝向、持续停稳均不作为门槛，流畅性沿用已有运动诊断，不另加阈值。共同判据 `common/go2/completion.py::goal_reached` 用于物理评价、PPO 代理和可微回放，录像显示同一标记范围。可微训练的 `settle`／`terminal_motion` 权重改为 0，数值仅保留诊断。

两个训练入口原来都在包络间距 <5 cm 时终止并判失败。现在正净空不足 5 cm 只保留连续风险代价与预警，代理仅在几何穿透／越界时终止，防止穿墙继续拿进度收益；物体穿透与边界越界分列。对用户指出的旧轨迹重放几何，旧规则在 21.20 s 终止，最小代理间距为 0.040559 m；新终止条件全段不触发。附近既有碰撞体审计约 0.1553 m、全程无实际接触。该回放只使用历史轮足的平面位姿，没有恢复轮足底座。

第一次验证还发现观测终止会引入另一种误判：正向混合例在 65.96 s 被估计位置提前结束，真实中心尚未到达。最终改为真实环境位置触发成功与结束，观测到达只作诊断；PPO 也不再因定位估计宣布到达而截断或惩罚误报。真实位置仅在训练奖励／终止和物理评价中使用，不进入策略输入，不接管动作。

同一增益 24 权重的最终足式验证：空场 3.80 s、三动态＋五静态正向例 77.78 s 完成；两例均无实际接触、地图越界或过度倾斜。混合例仍有包络预警，已正常计成功。镜像旧记录最接近终点 0.1129 m，未满足新标记范围，未重跑也未改判成功。没有修改网络权重或追加学习，不能将本次判定修复写成避障行为提升。

`safe_completed` 现按真实到达及无接触／越界／过度倾斜计；旧缓冲口径移到 `legacy_buffered_*` 字段，历史文件不改写。代理仍使用保守平面矩形；即使间距为负，也不等同足式碰撞体实际接触，本次没有重建完整腿部代理几何。实际碰撞仍以 MuJoCo 1 kHz 接触日志为准。

35 项针对性测试通过，覆盖移动中到达、训练／物理判据一致、4 cm 余量继续采样、几何穿透后冻结、观测误报不截断和 PPO 回放。两次小验证共 4 个物理回合、165.34 s 仿真，包含第一次提前结束的结果；训练更新和身体重拟合均为 0。见[全部证据](evidence/goal_marker_proxy_fix_01.json)与[新规则混合场景视频](results/goal_marker_videos_01/right.mp4)。

```bash
python -m channel_competition.bio_experiment --checkpoint channel_competition/models/motion_direction_candidate.pt --cases-file channel_competition/evidence/go2_migration_01_cases.json --limit 2 --workers 2 --deadline 85 --output channel_competition/results/goal_marker_reproduce
```

## 足式Go2迁移与轮足阶段归档

本节保留迁移当时的位置／速度联合到达口径；当前规则见上节。

按用户要求，先保存当前轮足阶段，再迁移全部底座。归档为工作区 `archives/go2w_gain24_2026-11-16/snapshot.zip`，535 个文件、约 438 MB，包含当前代码／模型／证据和九个近期物理／视频目录。最近轮足八例的 8/8 障碍通过、5/8 真实到达，以及原紧凑场景撞墙的限制均保留在[归档索引](evidence/go2w_gain24_archive_01.json)。旧运行包另存于归档的 `wheel_runtime`，旧响应文件存于 `wheel_models`；历史结果原文件不改写。下面的历史轮足章节及其旧实验命令需使用冻结快照复现。

当前唯一底座是 [common/go2](../common/README.md)，模型／策略／网格完整打包，不依赖历史目录。足式身体策略复用本地保留的 `rl_sar go2/robot_lab`：45 维本体观测、12 路腿关节动作、四足接触，无轮速控制。`BioNavigator`、人工基线、PPO、意图探测、混合课程、物理评价、净空审计与录像均改到足式接口。新记录明确 `platform=Go2` 并保存身体预算；旧轮足标定／训练起点／关节回放会被拒绝。工作区和仓库的 `AGENTS.md` 已写入后续统一足式的约定。

新增三段足式空场响应，两个曲线拟合 1,120 个 0.1 s 样本，第三段只检查预测。前进请求范围 −0.25～0.9 m/s，转向请求范围 ±1.1 rad/s；当前 [response.json](models/response.json) 完全来自足式测量。未参与拟合序列的递归 RMSE 为前进 0.0649 m/s、转向 0.1468 rad/s、侧向 0.0498 m/s。小直行请求存在低速死区和历史影响，零请求仍可漂移；此代理未建模完整步态相位。0.9 m/s 直行请求末段前进实速约 0.840 m/s，不应把指令上限当作每个任务的实际速度。详见[身体接口与标定](../common/README.md#足式响应标定)。

冻结同一 [motion_direction_candidate.pt](models/motion_direction_candidate.pt) 增益 24，在三个足式开发任务运行：

| 场景 | 无接触／越界／过度倾斜通过 | 真实到达 | 结束时间／误差 | 行进均速 |
| --- | --- | --- | --- | ---: |
| 2 m 空场 | 无物体；无事件 | 完成 | 4.82 s／0.0237 m | 0.636 m/s |
| 三动态＋五静态，正向 | 8/8 障碍 | 未完成 | 82.22 s／0.0472 m | 0.513 m/s |
| 三动态＋五静态，镜像 | 8/8 障碍 | 未完成 | 85 s／0.1638 m | 0.504 m/s |

正向例在观测宣布到达时结束，但此前没有满足真实位置／速度联合阈值，末拍实速为 0.0468 m/s；镜像例到时未到达。两个混合任务均触发保守包络提示，却没有实体接触，离线采样最小碰撞体距离分别为 0.1467／0.1391 m。不能把这些提示写成碰撞，也不能把障碍通过写成完整任务成功。当前低速响应和终点问题仍需后续学习处理，原紧凑轮足场景也没有在本轮宣称解决。

[正向足式视频](results/go2_migration_videos_01/right.mp4)与[镜像足式视频](results/go2_migration_videos_01/left.mp4)均按 1 倍仿真时间回放；未完成结尾保留。场景见 [go2_migration_01_cases.json](evidence/go2_migration_01_cases.json)，完整测量、接口、成本与视频检查见 [go2_migration_01.json](evidence/go2_migration_01.json)。

本轮 81 项测试通过；新增 1 次底座启动／直行、3 次响应测量和 3 次导航，共 7 个物理回合、339.54 s 仿真；另有 2 次离线净空审计和 2 段录像。身体响应拟合 1 次，导航／身体策略训练更新均为 0。默认历史 H/P 权重未替换，当前实验显式选择增益 24；所有导航权重均通过同一足式底座执行，仿真未调用实机。

```bash
python -m channel_competition.bio_experiment --checkpoint channel_competition/models/motion_direction_candidate.pt --cases-file channel_competition/evidence/go2_migration_01_cases.json --workers 3 --deadline 85 --output channel_competition/results/go2_migration_reproduce_01
python -m common.go2.simulation_video channel_competition/results/go2_migration_reproduce_01/bio_direct_progressive_third_mover_right_s94100.npz --label "Legged Go2 | gain 24" --output channel_competition/results/go2_migration_reproduce_01/video.mp4
```

## 增益24的渐进场景加难

2026-11-16 按用户对增益 24 的认可，保持 [motion_direction_candidate.pt](models/motion_direction_candidate.pt) 不变，增加场景复杂度。结构仍为 `fly_circuit_v9`，保持／重选意图且关闭运动残差；前进指令上限 0.9 m/s、移动障碍速度 0.35 m/s、身体策略和因果感知均沿用上一轮。没有改变网络、奖励或到达阈值，也没有新训练。

先做三组单项变化及其镜像：五道静态墙均提前 1.2 m，使第二移动障碍与第一墙的纵向中心间距从 3.4 降至 2.2 m；只让第二移动障碍反向横穿；只让第一移动障碍在中线停留 1.5 s 再继续。六例均通过后，再从原分离布局增加第三个移动障碍：x=7 m，初始 y=−1.7 m，向相反方向横穿，12 s 到达中线，保留原来两物体的日程和五道墙。四组均有整体 Y／初始航向镜像，使用 94100／94101 种子；不同轨迹与可见性不保证相同感知噪声样本。场景生成入口为 [progressive_motion_cases](exploration.py#L185)，保存为[首批六例](evidence/progressive_motion_01_cases.json)和[第三运动体两例](evidence/progressive_motion_01_third_cases.json)。

| 单项变化 | 无接触／越界／过度倾斜通过全部障碍 | 真实安全到达 | 行进段平均实速范围 |
| --- | ---: | ---: | ---: |
| 动静纵向中心间距缩至 2.2 m | 2/2 | 1/2 | 0.590–0.591 m/s |
| 第二运动体反向横穿 | 2/2 | 1/2 | 0.598–0.601 m/s |
| 第一运动体途中停留 1.5 s | 2/2 | 2/2 | 0.593–0.596 m/s |
| 三运动体＋五静态墙 | 2/2 | 1/2 | 0.572–0.580 m/s |

8/8 均通过所有障碍，5/8 满足真实位置误差 <5 cm 且平移速度 <0.04 m/s 的一次到达。三运动体镜像例在 65.94 s 观测确认结束；正向例在 50.34 s 越过最后一道墙，85 s 时距目标 0.1105 m，未完成。另两例未到达分别是缩距正向在 85 s 时误差 0.0862 m，以及反向横穿镜像在 55.64 s 被观测到达结束、但真实误差仍为 0.0508 m、此前也没有真实到达。终点问题与障碍通过分开，不将三例计为完整成功。实速统计取距目标超过 1 m 的物理记录；第三运动体在最近接近时确实处于运动中，两例均为 0.35 m/s。

[四场景视频](results/progressive_motion_videos_01/comparison.mp4)展示每组正向完整回合，保留未到达结尾；[三动态＋五静态单场景视频](results/progressive_motion_videos_01/third_mover.mp4)提供较大的跟随画面。录像使用共同仿真时间、25 fps、1 倍速，结束画面明确保持。四个正向案例的离线采样最小实际碰撞体距离分别为 0.212、0.207、0.223、0.152 m；实际碰撞仍依据 1 kHz 接触记录判定，不把包络余量当作碰撞。新增视频 `--subtitle` 可明确标注不同场景，避免沿用“同场景”标题。

本轮是已看开发任务的能力扩展，不是独立泛化验证；没有重跑或解决原紧凑混合布局。完整分项结果、场景、录像与成本保存在 [progressive_motion_01.json](evidence/progressive_motion_01.json)。新增 8 个 MuJoCo 回合，合计 539.60 s 物理仿真、207.11 s worker 墙钟；4 次离线几何审计、4 段单场景渲染和 1 次合成。新采样更新／优化器步骤／身体拟合均为 0，费用未知；默认权重未替换。

```bash
python -m channel_competition.bio_experiment --checkpoint channel_competition/models/motion_direction_candidate.pt --cases-file channel_competition/evidence/progressive_motion_01_cases.json --workers 3 --deadline 85 --output channel_competition/results/progressive_motion_reproduce_01
python -m channel_competition.bio_experiment --checkpoint channel_competition/models/motion_direction_candidate.pt --cases-file channel_competition/evidence/progressive_motion_01_third_cases.json --workers 2 --deadline 85 --output channel_competition/results/progressive_motion_reproduce_02
```

## 动静间距与方向竞争诊断

2026-11-16 按用户建议，先冻结上一轮 v6 权重，比较纯动态与拉开距离的混合布局。两组均保留原来的两个运动体、尺寸、0.35 m/s 速度与运动日程；五道静态墙改放在 x=13.2、16.0、18.8、21.6、24.4 m，目标 x=27.2 m。横穿运动体仍在 x=4.2、9.8 m，最近静态墙与第二运动体的纵向中心间距为 3.4 m。每个纯动态／混合配对的起点、目标、边界和种子相同；不同轨迹和可见性不保证感知随机数逐值相同。原紧凑任务保留，不能用新场景替代其失败要求。场景由 [separated_motion_cases](exploration.py#L159) 生成，参数保存在 [初始四例](evidence/separated_motion_01_cases.json)和[最终混合及镜像](evidence/separated_motion_01_followup_cases.json)。

**间距不是原横穿失败的充分解释。** 原 v6 在纯动态和分离混合场景的首次实际接触为 7.604／7.568 s，此时还没有遇到静态墙。机器人向移动障碍正在横穿的一侧偏移，进入其行进带后减速，仍发生接触。两例迎面场景虽没有接触，但两运动体与机器人最近时仍未启动，不能算作主动迎面避让能力证据。

另一个实测缺陷是运动选择过于敏感：真实运动体保持 0.35 m/s，6.74–7.24 s 的估计速度从约 0.424 降到 0.195 m/s，六次运动选择的输出从约 0.858 降到 0.073，前向预估制动从约 0.270 降到 0.022。46 个相同状态重放的原指令误差为零。仅把速度选择尺度从训练后的 0.2948 改成 0.18 m/s，三个横穿条件仍全部接触，静态保留案例正常完成。因此门控波动会削弱反应，但单独修它不能解释或解决绕行失败；最终候选恢复原训练尺度。

本轮唯一新增神经连接是 [FlyMotionDirectionNetwork](fly_navigation.py#L709)，检查点架构名 `fly_circuit_v9`。运动预估方向群体保留每个对象速度的有符号分量，再按目标方向活动汇合，形成相对目标方向的横向运动输入。新增一个可学习连接强度，将相反方向投射到局部目标群体：初始化倾向从横穿运动体身后通过；物体运动反向时偏向相应反转，没有固定左／右规则。已有当前表面抑制、持续意图、目标、速度与转向仍在网络中竞争。没有规划器、候选轨迹枚举、动作否决、未来日程输入或身体策略改动。这是机器人计算假设，不是已确认的果蝇解剖连接。

先试增益 8，再只把同一连接提高到 24。继承的 v6 参数、奖励、采样、感知和身体均未改，没有任何新增 PPO 更新，不能把结果称为训练收益。全部关键结果如下；碰撞取自 1 kHz 实体接触，5 cm 包络缓冲不作碰撞判断。

| 开发条件 | 原 v6 | 新连接增益 8 | 新连接增益 24 |
| --- | --- | --- | --- |
| 两个动态横穿，无静态墙 | 7.604 s 接触 | 6.949 s 接触 | 无接触到达，44.50 s |
| 两个动态横穿＋远处五道静态墙 | 7.568 s 接触 | 7.033 s 接触 | 无接触到达，54.42 s |
| 原紧凑混合布局 | 10.515 s 接触第一个运动体 | 26.479 s 接触第二个运动体；此前越过三道静态墙 | 6.841 s 接触第一道静态墙 |
| 分离混合布局的镜像 | 未测 | 未测 | 全部障碍无接触通过；85 s 截止，距目标 0.135 m |
| 四静态墙保留案例 | 无接触完成 | 无接触通过，终点超时 | 无接触通过，终点超时 |

较强候选在纯动态场景的行进均速为 0.669 m/s，两个分离混合案例为 0.597／0.594 m/s；两例均无越界和过度倾斜。正向混合视频的离线最小碰撞体间距为 0.228 m。这些是已看开发任务上的局部改善，不代表动态运动泛化，也没有证明紧凑多障碍能力。镜像与静态保留案例的终点超时单列为到达问题。

**剩余失败定位到了动态方向驱动与当前静态几何的竞争。** 较弱连接在原紧凑场景避过第一个运动体，较强连接却把局部方向拉向尚未完全清出的第一道墙。对后者首碰前 14 个相同观测、神经状态和意图的单步重放，指令误差为零；5.94 s 暂时去掉新增连接，转向从 +0.833 变成 −0.507 rad/s，局部方向也反转。这个干预证实新增通路直接影响当时的方向竞争，不等于宣称关闭连接就能闭环完成任务。后续应让运动方向驱动受当前占据几何调制，并学习通过时机与速度协同；不继续统一加大运动增益或制动，也不把旧成功轨迹直接当作新的 PPO 样本。

试验候选 [motion_direction_candidate.pt](models/motion_direction_candidate.pt) 保存增益 24；增益 8 的完整记录及权重副本保留在 `results/separated_motion_direction_01`。默认参考、静态巡航权重和上一轮 v6 权重未替换。新增通路支持检查点工厂、正常保持／重选部署和训练入口；记录新增 `anticipated_velocity_columns` 与 `local_motion_logits`，将有符号运动输入与最后动作区分。10 项针对性检查通过，包含镜像方向、梯度、静止输入兼容和权重装载，以及已有相关回归。

[同场景完整视频](results/separated_motion_videos_01/comparison.mp4)按原 v6、增益 8、增益 24 三列比较；全部使用保存的 MuJoCo 关节／运动体状态、1 倍速和同一仿真时钟，失败与结束画面保留。原紧凑布局的失败没有被新视频替代，全部记录见 [separated_motion_diagnosis_01.json](evidence/separated_motion_diagnosis_01.json)。本轮新增 17 个物理回合，累计仿真 1,094.90 s，工作进程用时总和 895.99 s；无策略训练或身体重拟合。四次离线距离审计、四段渲染（含一个紧凑负结果）及两次合成（第二次纠正中文标签编码）的实际成本另存于该证据文件。

复现最终分离布局及镜像：

```powershell
python -m channel_competition.bio_experiment --checkpoint channel_competition/models/motion_direction_candidate.pt --cases-file channel_competition/evidence/separated_motion_01_followup_cases.json --workers 2 --deadline 85 --output channel_competition/results/separated_motion_reproduction
```

## 动态信息通路定位与修复

用户指出多个动态障碍发生碰撞，行为与静态绕行相似。对上一轮最终候选的横穿、反向横穿、迎面三个案例，各取首次实际接触前四秒的 40 个状态，固定观测位置、神经状态和意图，仅清零或反向运动体速度。120 个状态的指令重放最大误差约 0.00000212；两种速度干预下，局部目标方向的变化均严格为零。清零速度后，前进指令平均绝对变化分别只有 0.00211／0.00184／0.00110 m/s。删除整个运动体则明显改变方向和指令，说明这里不是对象完全没有进入网络。见 [同状态诊断](evidence/dynamic_response_diagnosis_01.json)。最初固定时钟 3–7 s 的探测已进一步改为首碰对齐，避免迎面物体约 7 s 才起动时，窗口落在运动前。这个探测定位信息通路，不单独证明闭环因果。

源码中的主要断点是 v5 局部目标只缓存距离和命中标志，运动信息没有进入方向竞争。另一条运动通路主要响应向前内收的角运动；横穿示例接触前多数状态的该通路接近零。径向接近只增强距离衰减后的表面信号，再经方位平均制动，未形成足够提前的减速。当前不将这个缺口归因于意图条件均值、回报窗口长度或未探测到障碍。

新增 `MotionAnticipation` 和 `FlyPredictiveNavigationNetwork`（`fly_circuit_v6`）：仅利用跟踪位置、速度、年龄、形状、不确定度及自身速度，在可学习时间跨度内投射运动体位置。空间群体进入局部目标竞争，考虑自身位移的接近群体进入原有前／后神经制动；时间跨度、感受野宽度、空间范围、运动选择尺度及两条输出增益均可训练。初始跨度为 2 s，宽度为 0.4 m。这是机器人神经计算假设，不是已验证的果蝇连接或外部规划器。网络不读取运动日程，不枚举动作，不设置固定绕行侧。

首次小批次发现静态跟踪速度噪声也被放大：前 15 s 静态对象速度估计中位数约 0.087 m/s，90 分位约 0.173 m/s。因此运动选择采用平滑六次响应，初始速度尺度 0.3 m/s，可随训练调整；没有用真实动态／静态标签过滤对象。v5 数值行为保留，v6 延续保持／重选意图和制动前运动探索。训练器对新增通路使用 0.003 学习率，继承参数仍用 0.0003；奖励、身体策略、标定和到达标准未改。新记录分别保存预估方向群体、前后预估制动及运动可信度，避免只查看最后指令。

四项针对性回归覆盖恒定方位的接近／远离区分、横穿速度对局部目标的影响和梯度、静止输入兼容及权重装载、目标驱动预估在停车时保留危险依据；此前局部目标四项检查也通过。物理结果仍需与接口检查分开判断。

**本轮最终仍未解决动态碰撞。** 在同一批预先选定的四个混合重点案例中，原权重与新通路训练后均为 4/4 实际接触、0/4 无事件完成；两个静态保留案例均无接触通过，完成数从 1/2 变为 2/2，新候选静态行进均速约 0.601 m/s。首次接触时间如下，不能只展示变晚的案例：

| 原开发案例 | 原权重首碰 | 新通路训练后首碰 |
| --- | ---: | ---: |
| 同向横穿 | 7.021 s | 10.515 s |
| 反向横穿 | 7.299 s | 12.655 s |
| 停后重启 | 7.376 s | 10.835 s |
| 迎面运动 | 13.140 s | 8.392 s |

新模型各自首碰前四秒的固定状态干预中，清零运动体速度已经改变局部方向，前进指令平均绝对变化为 0.125／0.098／0.130 m/s。它证明运动信息能够进入动作，不能证明反应正确；两个模型的实际轨迹不同，不把这些片段当成同状态的结构优劣比较。失败回放中出现减速后仍停入运动体扫过区域的情况。几个两案例探测分别减弱局部预估投射、增加预估制动、用单一预测表面代替整段未来占据（v7）、改用目标通路的未制动请求代替当前速度预测接近（v8），都仍为 2/2 接触；这些继承权重干预没有重新训练，不宣称完成了结构比较。

针对训练只用于 v6：24 次采样更新、352 次优化器更新，1 次 KL 提前停止；768 个完整混合训练起点获得 7 次到达，384 个会遇起点仍为零。配对部署代理探测从 0/64 变为 1/64 完整混合到达，物理重点复测没有安全完成收益。没有据此继续追加相同训练或扩大整批物理检查。候选另存为 [motion_anticipation_candidate.pt](models/motion_anticipation_candidate.pt)，默认参考及原巡航模型均未替换。

[同场景三阶段完整视频](results/dynamic_response_videos_01/comparison.mp4)为原权重、运动通路初始化、24 次训练后，66.96 s、25 fps、1920×1080、1 倍速；三组接触均保留。视频使用记录的关节／运动体状态和离线碰撞体距离，实际接触来自 1 kHz 日志，未把保守包络缓冲当成碰撞。完整协议、各试验全部回合、噪声统计与成本见 [dynamic_response_learning_01.json](evidence/dynamic_response_learning_01.json)。

本轮新增 26 个物理回合，累计仿真 1,523.40 s，工作进程用时总和 901.48 s；训练名义转移 983,040，活跃转移 177,449，记录训练用时 1,092.60 s（含初始探测，不含末次探测）。另有 163,840 个无优化开发探测转移。两次新离线距离审计、两段新渲染和一次合成，渲染总用时 180.98 s；旧基线视频复用。没有身体训练、身体重拟合、默认替换或待续进程。下一步的实际能力目标应是让行时保留可通过空间、危险解除后恢复行进；本轮数据尚不支持仅靠加大制动或叠加预测危险即可解决。

实现入口：[运动预估](fly_navigation.py#L540)、[v6 接入](fly_navigation.py#L601)、[v7 表面替代探测](fly_navigation.py#L633)、[v8 目标驱动预估探测](fly_navigation.py#L691)、[训练器](spatial_training.py#L433)。复现已保存候选可用：

```powershell
python -m channel_competition.bio_experiment --checkpoint channel_competition/models/motion_anticipation_candidate.pt --cases-file channel_competition/evidence/mixed_sequence_01_cases.json --workers 4 --deadline 64 --output channel_competition/results/motion_anticipation_reproduction
```

## 多静态与动态混合场景的针对训练

2026-11-16 用户将当前优先级改为直接开展混合避障测试和针对训练。新增 [24 个混合开发任务及 4 个静态保留任务](evidence/mixed_sequence_01_cases.json)：每个混合任务含四／五道交替开口静态障碍和两个运动体，覆盖同向横穿、反向横穿、停后重启、迎面运动，每类六例；包含左右镜像、小幅初始姿态变化和 0.35／0.55／0.75 m/s 的运动体速度。沿用提速候选、同一冻结身体策略、感知配置和 64 s 截止时间，网络保留全部动作权限。

训练前 24 个混合回合有 23 个实际接触，仅 1 个无接触／越界／过度倾斜地完成到达；四个静态保留回合仍全部无接触通过所有障碍、两个完成到达。23 个混合失败均先接触第一个运动体，首次接触在约 6.83–7.97 s。检查第一例横穿时，运动体在接触前三秒已进入跟踪，网络仍输出约 0.6 m/s；这个片段不支持单纯归因于漏检。保守包络余量与实际接触继续分列。

本轮先只改变训练场景和起点分布。`MixedSequenceWorlds` 将同一显式几何及运动日程装入代理：每批 12.5% 到达、12.5% 静态保留、50% 完整混合回合、25% 接触前安全会遇。接触案例的完整回合抽样权重为其他混合案例的三倍，完整回合的环境相位偏移为 0–1 s。从物理记录中提取 66 个安全起点，只复用位姿、速度、上一指令与运动相位；神经状态重置，意图和动作重新采样，不复用旧 PPO 转移或平均左右绕行动作。网络结构、奖励、神经动作权限和身体模型均沿用原设置。

分段日程在 `bio_training.moving_objects:156` 同时处理位置、区间速度、周期重复及非周期结束；`NavigationProxy` 的带速度重置同步初始化差分观测，避免第一拍人为速度尖峰。策略和价值网络只读取因果观测，不读取对象未来日程、任务名称或真值重置标签。三项新增针对性检查通过。

首轮 24 次更新后，物理混合场景为 24/24 接触、0/24 无事件完成，静态保留为 0/4 接触、3/4 完成。训练期间完整混合及安全会遇组均未获得到达。随后冻结首轮权重，只将完整回合的环境起始相位扩到 0–8 s，64 个完整混合代理回合中获得 4 个到达、5 个通过全部静态障碍的样本；这个小探测只证明新分布提供了少量成功经验，并未改善原物理任务。基于此，第二轮从首轮权重继续 24 次更新，使用 `--mixed-phase-span 8`，安全会遇重置仍保持对应物理记录的相位。最终仍测试原始 24 个困难任务，不改物理测试的运动时机。

两轮训练均已完成。第二轮 768 个完整混合训练回合中有 35 个成功，第一轮为 0/768；两轮各 384 个会遇重置均无成功。第二轮固定部署代理探测的完整混合完成数前后均为 3/64，未出现收益。两轮没有 KL 提前停止，最大 actor 梯度范数分别约 1.065／0.925，尚无训练数值崩溃证据。最终物理结果如下；“无事件”指无实际接触、地图越界和过度倾斜，并不使用旧 5 cm 包络缓冲作为碰撞判定。

| 同一批开发任务 | 训练前 | 首轮后 | 第二轮后 |
| --- | ---: | ---: | ---: |
| 24 个混合任务实际接触 | 23 | 24 | 24 |
| 混合任务无事件完整到达 | 1 | 0 | 0 |
| 首次事件前通过全部静态障碍的混合任务 | 1 | 0 | 0 |
| 混合任务地图越界／过度倾斜 | 1／9 | 1／12 | 0／11 |
| 4 个静态保留任务无接触通过全部障碍 | 4 | 4 | 4 |
| 静态保留任务无事件完整到达 | 2 | 3 | 3 |

最终静态保留任务行进均速约 0.618 m/s；混合任务首次事件前均速约 0.602 m/s，这个短前缀速度不是安全完成效率。所有物理回合均核对身体接收的指令等于网络输出，人工规划器调用为零。本轮说明单纯增加混合场景和扩大运动相位采样尚不足，不能宣称动态避障已经学会。后续应围绕实际会遇中的提前减速、改向与其学习信号继续设计，不继续无目的追加相同 PPO 更新。

[三阶段完整对比视频](results/mixed_sequence_videos_01/training_comparison.mp4)固定展示第一例“五静态＋双动态横穿”，三栏分别为训练前、首轮后和第二轮后，1 倍速、25 fps、1920×1080，结束后显式保持画面；没有挑选成功案例。三次首次实际接触分别为 7.074／7.191／7.021 s。碰撞体间距由保存关节状态离线查询，保守包络距另列；动态对象越过平面不等于安全绕行完成。候选保存为 [mixed_sequence_candidate.pt](models/mixed_sequence_candidate.pt)，未替换默认参考或原巡航模型。完整场景、各回合摘要、协议、起点与成本见 [mixed_sequence_learning_01.json](evidence/mixed_sequence_learning_01.json)。

本轮新增 48 次采样／720 次优化器更新；名义训练转移 1,966,080，提前终止前实际活跃转移 323,861。记录的训练用时合计 1,199.59 s，含初始代理探测、不含末次探测。另有 491,520 个无优化的名义开发探测转移，包含一次结果序列化失败后的重复探测。新物理回合共 84 个，4,401.58 s 仿真、1,787.66 s 工作进程用时总和；三次离线距离审计、三段单阶段渲染和一次合成不新增物理回合。没有身体重拟合或身体策略训练，外部预训练与货币费用未知。

```bash
python -m channel_competition.bio_experiment --checkpoint channel_competition/models/local_goal_cruise_candidate.pt --cases-file channel_competition/evidence/mixed_sequence_01_cases.json --deadline 64 --workers 4 --output channel_competition/results/new_mixed_before
python -m channel_competition.spatial_training --architecture fly_circuit_v5 --phase mixed_sequence --resume channel_competition/models/local_goal_cruise_candidate.pt --updates 24 --batch 64 --steps 640 --seed 94201 --device cuda --intent-exploration renewal --response-calibration channel_competition/models/response_low_speed_candidate.json --cases-file channel_competition/evidence/mixed_sequence_01_cases.json --focus-episodes channel_competition/results/new_mixed_before/episodes.json --output channel_competition/results/new_mixed_learning
python -m channel_competition.bio_experiment --checkpoint channel_competition/results/new_mixed_learning/controller.pt --cases-file channel_competition/evidence/mixed_sequence_01_cases.json --deadline 64 --workers 4 --output channel_competition/results/new_mixed_after
python -m channel_competition.spatial_training --architecture fly_circuit_v5 --phase mixed_sequence --resume channel_competition/results/new_mixed_learning/controller.pt --updates 24 --batch 64 --steps 640 --seed 94202 --device cuda --intent-exploration renewal --response-calibration channel_competition/models/response_low_speed_candidate.json --cases-file channel_competition/evidence/mixed_sequence_01_cases.json --focus-episodes channel_competition/results/new_mixed_before/episodes.json --mixed-phase-span 8 --output channel_competition/results/new_mixed_learning_phase2
python -m channel_competition.bio_experiment --checkpoint channel_competition/results/new_mixed_learning_phase2/controller.pt --cases-file channel_competition/evidence/mixed_sequence_01_cases.json --deadline 64 --workers 4 --output channel_competition/results/new_mixed_after_phase2
```

以上任务均为已看、用于针对训练的开发任务。前后物理比较使用同一布局、运动日程和种子，但路径变化会改变可见性相关抽样，不能声称感知噪声逐值相同。训练代理仍沿用保守包络硬终止和已有低速身体标定，训练指标不冒充物理接触或泛化能力。

## 当前网络审计

2026-11-16 用户要求继续优化前先审计。对象为视频所用 `models/local_goal_cruise_candidate.pt`，不是默认 `navigation.pt`。本次只读代码及四个已看提速回合，并在保存的输入、前一神经状态和意图选择上重放 1,913 拍；指令最大差异为 0.00000212。另做局部目标通路的单拍干预和已有状态的训练净空重算，无新网络／身体训练、物理回合或控制代码改动。证据见 [current_network_audit_01.json](evidence/current_network_audit_01.json)。单拍干预只能说明当前通路作用，不能替代修改后的闭环结果。

| 现有提速回合 | 全部越过障碍 | 到达结果 | 最终真实目标误差 |
| --- | ---: | --- | ---: |
| 四障碍 +1 | 21.52 s | 65 s 超时 | 0.1385 m |
| 四障碍 −1 | 21.40 s | 29.12 s 观测确认，28.90 s 首次真实到达 | 0.0304 m |
| 五障碍 +1 | 26.74 s | 32.20 s 观测确认，31.66 s 首次真实到达 | 0.0436 m |
| 五障碍 −1 | 26.98 s | 65 s 超时 | 0.1347 m |

四例均无实体接触、越界或过度倾斜；实际碰撞体采样最小间距为 0.117–0.155 m。因此当前明确失败集中在绕后到达，不能再把包络余量警告等同碰撞，也不能由四个固定镜像回合推断泛化能力。

1. **局部目标的危险竞争没有考虑目标比边界更近。** `FlyLocalGoalNetwork.project_intent`（`fly_navigation.py:441`）在方向 logits 中使用目标单位方向、固定空间衰减和意图，目标距离只在方向选出后进入运动幅值。四障碍 +1 在观测目标距离 <0.3 m 的 398 拍中，局部方向相对同一观测下的原始目标方向平均偏 30.82°，最大 60.11°；最大偏转发生在 50.24 s，目标仅 0.1347 m，该拍目标加权危险项的 99.97% 来自地图边界。单拍仅移除局部目标分支的空间危险／意图作用、保留原避障和制动通路，近目标指令最大变化为 0.132 m/s、0.142 rad/s。说明该竞争仍实质影响终点动作；尚未证明移除该分支能闭环修好任务，不能据此删除正常边界感知。
2. **终点纠正落入身体的弱倒退区。** 五障碍 −1 曾进入 5 cm 范围，但其中最低真实速度仍为 0.04564 m/s，没有满足现有一次到达定义；随后在约 13 cm 处停滞。最后 10 s 平均倒退指令为 −0.09124 m/s，实际纵向平均速度约 0.000009 m/s；当前标定在该平均指令下预测的稳态纵向速度约 −0.0200 m/s。此预测是固定平均指令的模型结果，并非物理反事实。`GoalComparator.forward`（`fly_navigation.py:43`）及 `FlyLocalGoalNetwork.motor_command`（492 行）又共同以目标距离衰减前进、转向与运动探索；5 cm 处幅值仅 0.113，零误差／零速度时输出零指令，而已有身体实验的零指令漂移约 0.0365–0.0416 m/s。当前网络平衡点和身体静止平衡没有对齐，需联合辨识，不能只调时间常数。
3. **训练的硬终止定义尚未跟上净空纠正。** `NavigationProxy.step`（`spatial_training.py:96`）仍在保守 SAT 包络距 <0.05 m 时终止，并给 −8 惩罚。把已有五障碍 +1 的真实位姿代入这段几何，21.20 s 即触发该条件；最近已保存审计帧为 21.18 s，实际碰撞体间距 0.1553 m，整段无接触并最终到达。这个例子证明代理失败标签与最新物理口径不同，不代表任何包络余量都可忽略。下一步需分开标定实际碰撞／越界终止与保守余量代价。
4. **训练与物理到达观测不是同一个滤波过程。** `NavigationProxy.observation`（`spatial_training.py:73`）只对 10 Hz 带延迟位置差分做一次 0.12 s 速度滤波；物理端 `Localization.update`（`common/go2/localization.py:37`）按 25 Hz 包做差分滤波及位置外推，`PointArrival.update`（`common/go2/completion.py:29`）又做一次 0.12 s 速度滤波。对已有五障碍 −1 记录，仅以物理定位的第一层速度作判定，会在 32.82 s 宣告；该拍记录真实速度仍为 0.05553 m/s，真实距离 0.04083 m，实际第二层滤波速度为 0.05358 m/s，故没有宣告。这是同一记录的滤波对照，不是说训练代理必然在同一时刻结束；应统一观测语义并保留真实到达核对。
5. **当前提速参数尚未经过再学习，课程终点状态又偏窄。** 相对已训练权重，仅改了 `raw_advance`、`raw_turn`、`raw_turn_brake` 以及前进上限：正值前进增益 0.826→2.3，转向增益乘 2.2，转向制动除 2.2，上限 0.75→0.9 m/s。原身体标定主要拟合 −0.25～+0.30 m/s 直行；已有 0.9 m/s 指令的物理末段速度约 0.805 m/s，模型预测约 0.897 m/s，左右转向也有不同误差。`sample_world`（`bio_training.py:25`）的响应系数仅在 ±5% 内独立扰动，不能保证覆盖这些结构误差。`static_sequence_world`（`spatial_training.py:311`）的专门到达组固定从目标前方 0.55 m、零速度、同一朝向开始；四／五障碍几何也固定。下一轮应保留完整多障碍任务，同时补少量绕后带速度、侧向误差和越过目标后的纠正起点。

旧诊断中已处理的三件事仍成立：v5 部署和采样均保持／重选意图，运动噪声在目标幅值和神经制动之前，回报跨越 32 步反传窗口。本轮未发现它们回退。上次 40 次采样更新均执行 45 次优化，没有 KL 提前停止，最大 actor 梯度范数不超过 0.533；现有记录不支持把停滞笼统归结为训练崩溃或“只有 3.2 s 记忆”。这也不是对整个训练器的正确性证明。

上述是只读审计时的建议。用户随后将优先级改为多静态／动态混合场景的避障测试与针对训练，因此这些问题保留为已知限制，不再作为开展混合任务学习的前置条件。默认权重在审计时未替换。

## 同场景人工基线对比

最新视频按用户要求仅保留网络、APF 和在线 A*+DWA：[三方法对比，约 68 秒、1 倍速、1920×1080](results/comparison_videos_01/three_methods.mp4)。三列等宽，每列上方为全场视角、下方为跟随视角；沿用原始仿真记录、共同时间轴和结束标记。本次仅重新合成视频，没有新增训练、物理回合或修改结果。下述四方法实验保留为历史记录。

2026-11-16 用户要求选 2–3 个人工基线，最后产出同一 MuJoCo 场景的对比视频。本轮选择 [APF 人工势场](https://cs.stanford.edu/groups/manips/publications/pdfs/Khatib_1986_IJRR.pdf)、[DWA 动态窗口](https://publications.ri.cmu.edu/the-dynamic-window-approach-to-collision-avoidance)和 [MPPI 采样预测控制](https://arxiv.org/abs/1707.02342)。DWA／MPPI 最终使用仅基于已观测障碍的[在线 A*](https://ai.stanford.edu/~nilsson/OnlinePubs-Nils/PublishedPapers/astar.pdf)引导，标明为 **A*+DWA／A*+MPPI**。这些是本项目对方法族的透明适配，不是原作者软件或充分调优的成熟导航栈。

实现位于 `classical_navigation.py`：APF 使用目标吸引与矩形表面斥力生成速度／转向；DWA 在当前估计速度附近搜索 11×31 个速度组合，预测 2.4 s，并检查减速轨迹；MPPI 每次滚动预测 4 s，按指数成本权重更新控制序列，控制扰动每 0.4 s 一个结点，执行第一拍。两者复用已有低速身体响应模型，其较高速度和转向误差未重新标定。在线 A* 每 0.5 s 更新一次，网格 0.15 m，障碍来自当前最近八个跟踪对象，未知区域视为自由；路径使用包络外接圆加 0.04 m 余量，局部预测仍检查定向矩形。路线代价只存在于人工基线，网络运行时从不调用这些控制器。

共同条件：原五障碍正镜像布局、种子 92205、初始姿态和目标相同，冻结 Go2-W 身体策略与 0.8 摩擦，使用同一配置的定位／航向／障碍跟踪，10 Hz 仿真决策、前进／后退／转向上限 0.9／0.25 m/s／1.1 rad/s，截止 65 s。网络固定为 `models/local_goal_cruise_candidate.pt`，不新增学习。相同种子不是相同观测：路径分歧后，可见性相关抽样也会变化。控制器只接收估计状态、目标、边界和跟踪，不接收物理对象真值或运动日程。

先完成六个空场／单障碍接口开发回合：三种基线均完成空场；DWA／MPPI 越过单障碍，APF 停滞。初次五障碍比较中，单纯朝最终目标的 DWA／MPPI 在第二道障碍附近停滞，因此增加在线路径引导后重新运行二者，保留原结果。384 样本／两次迭代的 MPPI 以 29.46 s 完成，但本次 CPU 测量约 51.9% 更新超过 100 ms；再将样本数降至 192，其他参数保留，单独补跑并选入主视频。选择原因是计算预算，而非筛掉较强基线；384 样本版本的更快到达同样报告。

| 主视频方法 | 尾部越过 | 全部越过用时 | 观测确认到达 | 25 Hz 最小碰撞体间距 | 更新时管线 P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 本项目网络 | 5/5 | 26.74 s | 32.20 s | 0.117 m | 8.16 ms |
| APF | 2/5 | — | 65 s 超时 | 0.514 m | 0.275 ms |
| 在线 A*+DWA | 5/5 | 64.94 s | 65 s 超时 | 0.0450 m | 17.70 ms |
| 在线 A*+MPPI，192 样本 | 5/5 | 22.22 s | 33.46 s | 0.296 m | 61.05 ms |

四例均无实体接触、地图越界或过度倾斜。MPPI 192 样本版行进均速约 0.795 m/s，网络约 0.619 m/s；MPPI 更早通过障碍、之后用更长时间完成终点条件。其首次真实到达为 32.46 s，网络为 31.66 s；观察确认分别晚 1.00／0.54 s。主视频中的所有控制器在各自此次运行里均没有 >100 ms 的更新，MPPI 最大为 81.69 ms。计时包含更新拍的公共状态／跟踪与控制，批次并发数不同，仅是开发测量；仿真未把计算耗时注入为额外控制延迟，也未证明实机实时保证。

[原四方法对比视频，约 68 秒、1 倍速、1920×1080](results/comparison_videos_01/four_methods_final.mp4)使用统一仿真时钟，先结束的画面标明时间并保持；实际碰撞体距离和保守包络距离分列，保留所有停滞和超时。另保留[384 样本版本对比视频](results/comparison_videos_01/four_methods.mp4)及[全部轻量证据](evidence/comparison_01.json)。网络此次动作、位姿和记录关节状态与上轮提速回合逐值相同，因此复用其已生成视频与几何审计；APF 复用首次比较记录。两个人工预测基线则使用对应的新物理记录。

这是**一个已看、已用于网络开发且据此调整了基线实现的场景**，不能据此宣布总体优势。所有默认参数与改动、原本失败的纯局部版本、384 样本的更快结果均保留。成本为 13 个新物理回合、488.20 s 仿真／191.54 s 工作进程用时总和，无新增网络训练或身体拟合；4 项新基线检查及 6 项现有场景／评价检查通过。

```bash
python -m channel_competition.comparison_experiment --cases-file channel_competition/evidence/comparison_01_cases.json --parameters-file channel_competition/evidence/comparison_route_10hz_parameters.json --methods neural apf dwa mppi --deadline 65 --workers 4 --output channel_competition/results/new_comparison
python -m common.go2.clearance_audit channel_competition/results/new_comparison/mppi_local_goal_5_positive_s92205.npz --output channel_competition/results/new_comparison/mppi_clearance
python -m common.go2.simulation_video channel_competition/results/new_comparison/mppi_local_goal_5_positive_s92205.npz --clearance-audit channel_competition/results/new_comparison/mppi_clearance.npz --label "Online A-star + MPPI 192" --output channel_competition/results/new_comparison/mppi.mp4
python -m common.go2.comparison_video --manifest channel_competition/results/comparison_videos_01/manifest_three_methods.json --font C:/Windows/Fonts/msyh.ttc --output channel_competition/results/comparison_videos_01/three_methods.mp4
```

合成清单包含三或四项 `label/source/video/audit`：后三字段分别是原始 NPZ、单方法渲染 MP4、离线几何距离 NPZ。三方法采用三列、上下双视角，四方法沿用 2×2 布局；新执行后可按同样格式建立清单。最后一条命令复用本机已存在的三段记录，其他系统需显式提供中文字体。渲染依赖增加已验证的 Pillow。

## 净空复核与提速

2026-11-16 用户指出视频无可见安全违反，且当前速度过慢，要求在安全范围内至少约 0.6 m/s。复核确认：旧 `clearance` 是半长／半宽 0.47／0.32 m 的保守矩形到物体或边界的距离，低于 0.05 m 即被统称“安全违反”。矩形角包含身体未占据的空间，这个缓冲指标不是实际碰撞体距离。原四障碍 −1 与五障碍 +1 第一次标红时，实际碰撞体间距分别为 0.168／0.179 m；全回合采样最小距离分别为 0.0348／0.0672 m，原四个主任务均无实体接触。前者后续确有较小物理余量，不能因首次标红过早就忽略后续近障。

[clearance_audit.py:16](../common/go2/clearance_audit.py#L16) 从已保存的 25 Hz 关节状态恢复 MuJoCo，并对启用碰撞的机器人／障碍几何计算有符号三维距离，不重新执行控制。实际接触仍以 1 kHz 物理回调为准；25 Hz 距离最小值只是记录时刻的最小值。地图边界、矩形缓冲、倾斜和接触分开报告。`evaluation.py:7` 保留 `safe_completed`／`safety_violation` 的旧缓冲语义用于历史比较，同时新增 `clearance_margin_warning`、`footprint_boundary_violation`、`tilt_violation`、`collision_free_completed` 和 `physical_event_free_completed`；最后一项要求真实到达及观测确认，且无接触、越界或倾斜事件，不代表已保证某个碰撞体距离。旧结果 JSON 不重写，历史“安全通过”表应按当时的包络缓冲口径阅读。另修正 `DynamicCourse.clearance` 忽略障碍 yaw 的真实代码问题；本批障碍均为 yaw=0，因此不改变这批历史几何数值。

原速度上限已是 0.75 m/s，实际行进均速仅 0.261–0.267 m/s，主要是网络输出幅度与制动配合所致。新增两段冻结身体空场响应：0.6／0.75／0.9 m/s 指令的末段实际前进速度约 0.549／0.676／0.805 m/s；0.6 配 ±0.5 rad/s 和 0.75 配 0.8 rad/s 的转向段最大倾斜 0.0652 rad。0.9 指令归零后约 0.3 s 降至 0.1 m/s 以下、该段平移约 0.098 m；零指令仍有慢漂移。这是少量开发响应检查，没有新拟合；原低速代理在高速度和左右转向上的偏差仍在，不能直接用于宣称高速学习已校准。

保持局部目标、意图保持／重选、空间制动、身体策略和奖励不变，只做两档已有权重的神经运动增益试验。第一档正值前进增益 2.0、转向群体读出增益乘 2、转向制动增益除 2；第二档分别为 2.3、乘 2.2、除 2.2，两档前进解码上限均为 0.9 m/s。提高转向读出以配合前进，提高角度读出时同步调整转向制动的尺度；神经危险制动继续作用，未添加恒速覆盖或安全接管。原前进增益约 0.826。第一档四例均无接触通过，行进均速约 0.573–0.580 m/s；因尚低于所需巡航水平，执行第二档并保存为 [local_goal_cruise_candidate.pt](models/local_goal_cruise_candidate.pt)。这是继承权重后的参数调整，不是新的 PPO 训练或结构优势证据。

第二档结果如下。行进速度统计包含转弯，限于真实目标距离 >1 m 的时段；接近目标时允许减速。所有四例都越过全部障碍，无接触、无地图越界、无过度倾斜；最小地图包络余量 >0.52 m，最大倾斜 <0.079 rad。

| 已看任务 | 实际行进均速／中位数 | 全部越过用时，旧 → 新 | 25 Hz 最小碰撞体距离 | 到达确认 |
| --- | ---: | ---: | ---: | --- |
| 四障碍 +1 | 0.625／0.644 m/s | 49.72 → 21.52 s | 0.153 m | 未完成，65 s 时误差 0.138 m |
| 四障碍 −1 | 0.618／0.637 m/s | 50.14 → 21.40 s | 0.124 m | 29.12 s 确认，首次真实到达 28.90 s |
| 五障碍 +1 | 0.619／0.626 m/s | 61.52 → 26.74 s | 0.117 m | 32.20 s 确认，首次真实到达 31.66 s |
| 五障碍 −1 | 0.617／0.637 m/s | 61.50 → 26.98 s | 0.155 m | 未完成，65 s 时误差 0.135 m |

四例行进速度的 90% 分位为 0.681–0.692 m/s，峰值 0.721–0.748 m/s；未证明全场景最大安全速度。第二档旧包络规则仍会把五障碍 +1 的最小 0.0406 m 标记为缓冲不足，虽然该回合采样碰撞体间距始终至少约 0.117 m。这是需要分开指标的具体例子。两例到达未完成仍保留；不把通过所有障碍当成停止能力已经解决。

正常速度视频：[五障碍 +1](results/cruise_videos_02/five_positive.mp4)、[五障碍 −1](results/cruise_videos_02/five_negative.mp4)、[四障碍 +1](results/cruise_videos_02/four_positive.mp4)、[四障碍 −1](results/cruise_videos_02/four_negative.mp4)。均为 1 倍速完整关节回放，叠字同时显示实际速度、碰撞体距离与保守包络距离。完整数据摘要、两档参数及全部结果见 [cruise_clearance_01.json](evidence/cruise_clearance_01.json)。

```bash
python -m common.go2.response_probe --cruise-speed --calibration channel_competition/models/response_low_speed_candidate.json --output channel_competition/results/new_cruise_body
python -m channel_competition.bio_experiment --checkpoint channel_competition/models/local_goal_cruise_candidate.pt --cases-file channel_competition/evidence/local_goal_01_cases.json --limit 4 --workers 4 --deadline 65 --output channel_competition/results/new_cruise
python -m common.go2.clearance_audit channel_competition/results/new_cruise/bio_direct_local_goal_5_positive_s92205.npz --output channel_competition/results/new_cruise/five_positive_clearance
python -m common.go2.simulation_video channel_competition/results/new_cruise/bio_direct_local_goal_5_positive_s92205.npz --clearance-audit channel_competition/results/new_cruise/five_positive_clearance.npz --label "Neural cruise | 1x" --output channel_competition/results/new_cruise/five_positive.mp4
```

成本：2 个身体响应回合 47.00 s 仿真，8 个导航物理回合 437.04 s 仿真／141.51 s 工作进程用时总和；0 次新增优化、0 次身体拟合。另复用 4 个旧物理记录及 8 个新记录做离线几何审计，无新增物理回合。6 项针对性测试通过，其中 2 项新增测试分别检查障碍朝向和缓冲／接触区分；默认参考权重、默认标定和到达条件保留。两档试验使用原任务种子，路径改变仍会影响可见性相关感知采样，不能声称感知噪声逐值相同。

## 四五障碍局部目标学习

2026-11-16 用户将当天目标明确为至少四／五个静态障碍，并在只读定位后授权代码修复、一轮训练和视频。旧 v3 的已记录双障碍案例中，第一次安全违反之前，第二道障碍已在输入内：约 12 s 时目标投射左右差 +0.81、障碍 −0.76、意图 +0.14，仍输出约 +0.30 m/s，13.38 s 首次违反安全。它支持“目标过早回拉、持续转向偏置不足以表达局部绕行、速度未配合”的具体失败解释，不是所有任务的唯一归因。

`FlyLocalGoalNetwork` 在原方向空间编码上增加可学习目标群体：目标方向提供激励，带可学习宽度的圆周空间池化提供表面抑制，保持／重选的意图调制相对目标的侧向活动。群体向量产生局部目标方向，再进入原 PFL 比较与快／慢回路。前进对齐和转向比较使用同一局部方向，原目标距离仍控制任务幅度。没有人工路点、动作候选筛除、固定选侧、路线监督或终点接管。这一连接组织是机器人研究假设，不是已证实的生物连接或性能优势。

训练与部署都使用逐步 Bernoulli 保持／重选事件及重选时的高斯意图，危险可以经可学习连接改变更新概率；没有把概率用 0.5 阈值硬切换。v5 的 `deployment` 因而是有明确随机种子的意图策略，省略运动探索；旧架构的部署仍保留原条件均值语义。环境、意图、运动使用各自生成器。`intention_probe --sampling-modes conditional_mean intent_only joint` 可继续比较用户要求的三组；物理入口也支持 `--sampling-mode conditional_mean`，v5 的 `deployment` 与 `intent_only` 同义。一个 32 步接口探测已核对两者逐值一致、均值意图产生不同轨迹且三个环境扰动流一致，共 576 个代理转移、无优化器更新。

v5 的运动高斯在神经制动之前采样，随后经过目标幅度、速度反馈、前／后运动群体及转向相关抑制。零目标和零速度时，任何运动噪声均不能产生指令；单向制动不能凭空制造反向驱动。这是指令性质，不能消除冻结身体策略自身的零指令漂移。PPO 保存实际执行的 pre-tanh 运动值，重放时反解制动变换并计入 Jacobian，因此制动参数仍在正确的动作概率内；熵项明确正则化上游探索分布。采样前价值头及跨 32 步梯度窗口的整回合回报保留，旧轨迹未作为新 PPO 样本复用。

`static_sequence` 使用五个对象槽，固定间距 2.8 m；完整四／五障碍分别占批次 25%，基础近目标、单障碍、双障碍和序列中途自由起点各占 12.5%。完整序列的障碍半尺寸 (0.22, 1.45) m，中心 y 交替 ±1.35 m，边界 y=±2.8 m，需要多次换侧。单障碍为近对称小块，单列报告。中途起点不冒称完整通过；统计覆盖所有五个障碍，仅累计首次失败前的新通过。奖励、安全／到达标准和冻结身体策略不变，代理沿用上轮已有的可选低速标定，其弱倒退、历史和转向耦合误差仍未完全解决。

已完成一轮设置：从新结构初始化，种子 92101，40 次采样更新，每批 96 个世界、每回合 1,280 个 0.1 s 步长；不使用开口难度渐变，全部采用最终几何。固定末次权重，部署探测不用于挑选模型。物理任务保存在 [local_goal_01_cases.json](evidence/local_goal_01_cases.json)，主项为四／五障碍及其镜像，另外单列单障碍镜像、近目标和绕后接近。

实现入口：[局部目标、上游运动探索与动作密度](fly_navigation.py#L407)、[五障碍课程](spatial_training.py#L303)、[完整回合采样](spatial_training.py#L161)、[PPO 重放](spatial_training.py#L223)、[物理适配器](bio_navigation.py#L275)。[局部目标检查](../tests/test_local_goal_learning.py)与既有意图学习检查共 16 项通过；其中一个新统计测试首次遗漏了模拟器必须先观测再步进的调用顺序，修正测试后仅重跑该项。数值 Jacobian 对照、跨窗口重放、制动梯度和旧模型兼容均已检查。

```bash
python -m channel_competition.spatial_training --architecture fly_circuit_v5 --phase static_sequence --updates 40 --batch 96 --steps 1280 --seed 92101 --intent-exploration renewal --response-calibration channel_competition/models/response_low_speed_candidate.json --output channel_competition/results/local_goal_learning_01
python -m channel_competition.bio_experiment --checkpoint channel_competition/models/local_goal_candidate.pt --cases-file channel_competition/evidence/local_goal_01_cases.json --deadline 128 --workers 4 --output channel_competition/results/local_goal_physics_01
```

初始化物理检查使用与训练开始前逐值相同的权重，只运行四／五障碍正镜像各一例。四障碍在 53.26 s 前安全越过全部障碍，最低净空 0.0532 m，但 128 s 时仍距目标 0.498 m，未完成到达；五障碍在 24.64 s、第二次换侧时首次违反净空要求，只有第一道可记为安全通过。两例均无实体接触，均未安全完成；不得把五障碍违反之后的越过计入安全成绩。四障碍终点片段中网络已发出约 −0.06 m/s 倒退指令，身体仍缓慢前移，与已有弱倒退误差一致。[初始化四障碍完整录像](results/local_goal_videos_01/before_training_four.mp4)明确标为训练前记录。

训练后权重已保存为 [local_goal_candidate.pt](models/local_goal_candidate.pt)。末次部署代理探测中，四／五障碍各 32/32 安全越过全部障碍，但安全完成到达分别只有 16/32、22/32；整个 128 世界批次为 76/128 安全完成，5 例安全失败均来自单障碍，12 例观测宣告未获真实到达支持。初始代理探测仅 16 个世界，不能将两个批次的比例当作同条件配对提升。完整证据为 [local_goal_learning_01.json](evidence/local_goal_learning_01.json)。

训练后 MuJoCo 主任务如下。“安全通过”只计首次违反之前；最低净空阈值仍为 0.05 m，终点条件仍为误差 <0.05 m 且平移速度 <0.04 m/s，满足一次。

| 主任务 | 安全通过障碍 | 最低净空 | 最终目标误差 | 完整安全到达 |
| --- | ---: | ---: | ---: | --- |
| 四障碍，镜像 +1 | 4/4 | 0.0525 m | 0.0550 m | 否，观测提前宣告 |
| 四障碍，镜像 −1 | 1/4 | 0.0141 m | 0.6015 m | 否，24.46 s 首次违反 |
| 五障碍，镜像 +1 | 1/5 | 0.0117 m | 0.5074 m | 否，23.90 s 首次违反 |
| 五障碍，镜像 −1 | 5/5 | 0.0542 m | 0.1646 m | 否，终点未达到 |

全部 8 例物理结果为 **0/8 完整安全到达、0 次实体接触、4 例净空违反**。单障碍镜像均违反净空，其中一例随后真实到达但不计安全成功；近目标案例在真实误差 0.05027 m 时观测提前结束，仍判失败；自由绕后起点最终误差 0.294 m，也未完成。两例安全通过全部障碍的主任务，其最低净空仅比阈值多约 2.5 mm／4.2 mm，不能称为稳定能力。四障碍正镜像的终点误差相较初始化明显缩小，但初始化已能安全通过四障碍；本批不能证明绕行收益全部来自学习，也没有建立结构优势或泛化结论。

本轮完成了对应的代码链路修复、学习与视频交付，**尚未修好全部闭环问题**。剩余问题是第二次换侧的实际净空余量、训练代理到身体响应的差距，以及严格到达／观测提前宣告。当前证据不支持再把这些统一归结为意图取均值，也不足以认定单一身体误差是全部原因。后续应先沿已保留的首次违反前通路检查转向／前进配合，并把终点问题独立处理；不通过放宽安全或到达标准、增加人工动作接管来得到成功。

视频均重放真实记录的 MuJoCo 关节状态，未重跑或修改控制：[四画面对照，4 倍速](results/local_goal_videos_01/four_five_summary.mp4)。完整正常速度录像为[四障碍 +1](results/local_goal_videos_01/four_positive.mp4)、[四障碍 −1](results/local_goal_videos_01/four_negative.mp4)、[五障碍 +1](results/local_goal_videos_01/five_positive.mp4)、[五障碍 −1](results/local_goal_videos_01/five_negative.mp4)；失败镜像同样保留。另见[物理轨迹图](results/local_goal_videos_01/static_sequence_paths.png)和[训练采样曲线](results/local_goal_videos_01/learning_curve.png)。

成本：本轮训练 3,840 个世界起点（完整四／五障碍各 960 个）、4,915,200 个名义代理转移／2,896,280 个有效转移、1,800 次优化器更新，训练墙钟 2,347.38 s。另有 16 世界初始化探测、128 世界末次部署探测、一个 256 转移接口试跑和 576 转移采样核对；测试中的 4 次一次性内存优化不产生候选权重。物理训练前 2 例、训练后 8 例，合计 1,035.72 s 仿真／378.97 s 工作进程用时总和；未增加身体策略训练、响应拟合或实机回合。视频为 5 段完整回放（含训练前四障碍）与 1 段合成；默认导航权重和默认标定未替换。

## 学习诊断与固定单障碍课程

2026-11-16 按用户报告，将问题拆成部署能力、意图自身作用、运动残差作用和身体停止响应，先完成对照，再分别试验响应偏置修正、单项竞争关系修改和基础到达学习。**目前没有学成可靠的固定单障碍绕行；不能把失败只归结为条件均值，也不能宣称运动噪声普遍有害。** 完整记录见 [intent_learning_diagnosis_01.json](evidence/intent_learning_diagnosis_01.json)，本地[诊断图](results/intent_modes_01/diagnostic_summary.png)。

### 最新追加：三组执行与低速正反向标定

用户补齐三种执行定义后，`intention_probe --focused` 的默认组改为：条件均值部署 `deployment`、保持／重选且关闭最终运动残差 `intent_only`、保持／重选并保留残差 `joint`。需要复现此前四组时显式传入 `--sampling-modes deployment intent_only motor_only joint`。保持／重选仍按每步更新概率采样，未改成 0.5 阈值开关；本次没有改策略采样算法。

针对已观察到的弱倒退误差，补了三段冻结身体策略空场响应：正向指令曲线、反向指令曲线、未参与拟合的交替换向序列。每个指令保持 4 s。实测 −0.05 m/s 指令的末 2 s 前进速度约 +0.00013 m/s，−0.10 时约 −0.0198 m/s，正反向并不对称。

只重拟合原公式，无法充分表达该不对称。可选 [response_low_speed_candidate.json](../../../archives/go2w_gain24_2026-11-16/wheel_models/response_low_speed_candidate.json) 在原八项响应特征后增加 `tanh(command_forward/0.1)^2`，只重新拟合前进方程的五个系数，转向／横移方程保留偏置候选值；PPO 与可微预热共用同一特征实现。使用两段新曲线及五段已有直行记录，共 1,040 个 100 ms 样本。换向序列未参与两次最小二乘拟合，其前进速度递归预测 RMSE 为：偏置候选 **0.0192**、原公式重拟合 **0.0123**、新增对称平方项 **0.00804 m/s**。这里的平方项为偶函数，使正负指令不再必须围绕常数项严格反对称。

这仍是低速候选：−0.085 指令的实测速度约 −0.00837 m/s，新预测仍为 −0.0163；零指令响应也与先前运动有关，前进曲线归零后的实测约 0.0358，新模型约 0.0229 m/s。新数据只覆盖直行指令 −0.25～+0.30 m/s，没有验证转向耦合或更高前进速度，默认 `response.json` 未替换。见[响应图](results/intent_body_sweep_01/low_speed_response.png)与完整[追加证据](evidence/intent_learning_diagnosis_02.json)。

随后固定同一份 `fly_intent_02` v3 权重，在该候选代理上执行用户三组对照；世界、种子及 38.4 s 截止与此前一致。新旧代理及三组之间的环境随机扰动已逐值核对，仍不等于相同观测。

| 执行方式 | 空场远／近到达：安全完成 | 单障碍镜像：安全越过／完成 | 绕后自由起点：安全完成 |
| --- | ---: | ---: | ---: |
| 当前确定性条件均值 | 11/16 | 0/16 ／ 0/16 | 0/16 |
| 保持／重选，关闭运动残差 | 4/16 | 0/16 ／ 0/16 | 6/16 |
| 保持／重选，保留运动残差 | 8/16 | 0/16 ／ 0/16 | 3/16 |

单障碍三组均发生安全违反，不能认定已有有效左右绕行模式仅被均值破坏。残差在自由绕后起点与空场到达上的作用不同，不能据此全局关闭。下一项算法工作优先检查首次违反前意图如何形成足够侧向净空，并区分目标过早拉回、偏转不足和速度／转向空间；到达与身体模型缺口单列。此次没有追加网络训练、导航物理回合或网络结构修改。

随后按用户请求渲染了已有同一单障碍正偏移案例的 MuJoCo 关节记录：[三组同步对比，前 12 秒](results/intent_videos_01/three_modes_comparison.mp4)，完整回放为[条件均值](results/intent_videos_01/deployment.mp4)、[仅随机意图](results/intent_videos_01/intent_only.mp4)、[意图加运动残差](results/intent_videos_01/joint.mp4)。上方为全景，下方为跟随视角；标记首次安全违反和实体接触。这些是此前相同 v3 权重的物理失败记录，低速代理标定未改变其物理执行。本次新增三个完整回放和一个合成视频，零新仿真回合或训练；来源与渲染成本见 [intent_video_01.json](evidence/intent_video_01.json)。

必要校验仅两项：原八特征标定的 16 步、48 世界历史轨迹中，指令、位姿和环境扰动逐值不变；新九特征在 200 个实测状态上的 NumPy／PyTorch 响应一致，前进指令梯度有限且为正。第二项临时检查脚本首次混用了双／单精度，修正脚本后只补该项，没有重跑物理或历史轨迹。该算法阶段新增成本为 3 个身体响应回合、86.5 s 仿真／9.52 s 墙钟；三组代理 55,296 个转移／14.47 s，另有 768 个兼容性校验转移。没有新增 PPO 更新、身体策略训练或实机；随后的视频渲染另计于上段。

```bash
python -m common.go2.response_probe --speed-sweep --output channel_competition/results/new_speed_sweep --calibration channel_competition/models/response_stop_candidate.json
python -m common.go2.response_probe --output channel_competition/results/new_speed_sweep --calibration channel_competition/models/response_stop_candidate.json --fit-speed channel_competition/results/new_low_speed_fit.json --fit-sources channel_competition/results/intent_body_low_speed_01/reverse_small.npz channel_competition/results/intent_body_low_speed_01/reverse_larger.npz channel_competition/results/intent_body_low_speed_01/forward_small.npz channel_competition/results/intent_body_response_01/zero.npz channel_competition/results/intent_body_response_01/forward_stop.npz
python -m channel_competition.intention_probe --focused --checkpoint channel_competition/results/fly_intent_02/controller.pt --output channel_competition/results/new_three_mode_probe --response-calibration channel_competition/models/response_low_speed_candidate.json --seed 90501 --repeats 8 --steps 384
```

拟合命令展示本地开发记录的复用；这些旧 NPZ 不随仓库分发。干净仓库可直接加载已保存的候选标定，或重新采集曲线并省略 `--fit-sources` 得到另一份拟合，不能称为复现同一系数。以下保留追加前的四组诊断和训练历史。

### 随机数与首次安全违反前的证据

`collect` 为环境、意图和运动残差使用独立 `torch.Generator`；世界生成／批次顺序仍有独立根流。四种诊断分别为 `deployment`（两者条件均值）、`intent_only`、`motor_only`、`joint`。代理保存并逐值核对环境标准随机扰动，模式间及两种身体标定、两种回路间均一致；**相同随机扰动不等于相同观测**，轨迹、可见性和状态本身仍会改变。MuJoCo 的意图／运动生成器也与全部传感器分开，但物理检测中的可见性会影响随机数消耗，不能仅凭相同种子宣称物理感知扰动逐值相同。

代理固定六类开发几何，每类 8 次扰动重复：目标 x=4.8 m 的空场远起点、距目标 0.55 m 的近起点、中心 (2.4, ±0.04) m／半尺寸 (0.22, 0.45) m 的单障碍镜像，以及起点 (3.2, ±0.85, 0) 的绕后接近镜像。后两类是自由起点到达检查，不计为完整绕行。代理截止 38.4 s，身体系数在各模式间固定；物理镜像各一例、截止 40 s。这些均为已查看开发条件。

| 当前 v3 执行方式 | 原代理：安全越过／完成单障碍 | 仅修正身体偏置后：安全越过／完成 | MuJoCo：安全完成 |
| --- | ---: | ---: | ---: |
| 条件均值部署 | 0/16 ／ 0/16 | 0/16 ／ 0/16 | 0/2 |
| 仅意图采样 | 1/16 ／ 1/16 | 0/16 ／ 0/16 | 0/2 |
| 仅运动残差 | 0/16 ／ 0/16 | 0/16 ／ 0/16 | 0/2 |
| 意图加运动残差 | 2/16 ／ 2/16 | 0/16 ／ 0/16 | 0/2 |

八个单障碍物理回合均有接触。原代理中的少量成功没有在本轮物理条件下复现，且对身体偏置敏感；因此暂不把这些成功轨迹用于辅助学习。四种模式的 NPZ 已保存意图、更新事件、观测、选择前神经状态和动作；没有将旧轨迹回填 PPO，也没有平均左右绕行标签。

日志现在分开保留目标投射、障碍投射、意图投射、身体反馈、快输入／慢输入、快／适应／持续状态、前后危险、最终运动抑制与指令。代理汇总严格排除首次违反步及其后数据；物理证据按首次净空 <0.05 m、倾斜 >0.35 rad 或接触截断，并保留真实到达与观测报告的区别。单障碍首次安全违反大约出现在 4.9–5.6 s，不能用碰撞后的最终到达解释绕障能力。

另在原代理上做三个独立继承权重诊断，每次只改一处：目标转向驱动乘 0.25、意图投射乘 2、行进目标驱动乘 0.5。相同扰动下安全越过分别为 3/16、0/16、0/16，安全完成均为零；未改的仅意图参照是 1/16 完成。减弱目标有局部作用，但不能据此认定目标拉回是唯一原因，尤其这些结果依赖旧代理。物理通路记录同样显示目标、障碍和意图共同竞争，并非每次失败都是目标驱动压过意图。

### 身体响应：偏置修正仍不够

先执行三例冻结身体策略的空场响应：持续零指令、0.3 m/s 前进后归零、0.3 m/s 加 0.5 rad/s 转向后归零。零指令末 2 s 的实际平均平移速度分别约 0.0193、0.0296、0.0274 m/s；它们低于现行 0.04 m/s 阈值，但不能称为绝对静止。原代理的零指令平衡为前进 0.0365 m/s、转向 −0.0767 rad/s、横移 −0.00952 m/s；实际归零后的转向接近零。

[response_stop_candidate.json](../../../archives/go2w_gain24_2026-11-16/wheel_models/response_stop_candidate.json) 只用这三段末 2 s、共 60 个 100 ms 响应样本重新拟合常数项，其余系数不变。它保留实际缓慢前移，得到约 0.0254 m/s 的零指令平衡，没有强制零指令等于零运动；默认 `response.json` 未覆盖。零指令偏转误差显著减小，但转向段前进／横移误差仍在，不能把这份候选称为完整重标定。仅这一代理修改，就使固定空场确定性安全完成从 0/16 变成 10/16，进一步说明此前的到达诊断受到代理影响。

随后四个空场导航回合暴露了弱倒退问题：网络接近后越过目标，末段持续请求约 −0.075 m/s，却几乎不能倒退。因而补了三例有针对性的低速响应，各为 4 s 恒指令加 4 s 零指令。下表取恒指令末 2 s 平均前进速度，不能当作完整稳态曲线：

| 前进指令 m/s | MuJoCo 实测 m/s | 偏置修正代理预测 m/s |
| ---: | ---: | ---: |
| −0.075 | −0.00209 | −0.0310 |
| −0.15 | −0.0628 | −0.0923 |
| +0.075 | +0.0724 | +0.0819 |

**当前代理仍明显高估弱倒退，不能继续只调神经时间常数来补偿这一学习依据。** 上述仿真真值只用于离线评价／标定，没有进入导航输入或生成倒车规则。

### 一项竞争修改与基础课程短训

新增可选 `FlyIntentCompetitionNetwork`（`fly_circuit_v4`），仅比 v3 多一个可学习标量，初始正强度为 8。持续意图 z 和已有前后危险 h 共同调节目标投射：`retention = 1 / (1 + softplus(k) * tanh(z)^2 * mean(h))`。快、慢目标投射乘该保留量；障碍投射、运动群体、原意图投射及完整动作权限保留。没有局部路线、预设绕行侧、动作否决或终点接管。这是最小的机器人竞争假设，并非已证实的生物连接。

v4 的特征在 v3 的 `4*n+8` 字段后追加两组 n 维目标投射，供 PPO 按相同意图重放；价值头仍只读取选择前的原始因果特征与状态。新增日志 `intent_goal_retention` 和 `effective_goal_projection` 区分调节前后的目标作用。动态状态仍为 193 个标量。继承 v3 权重、仅加入此参数后的四种模式在修正代理上仍各为 0/16 安全绕行，不将这一实现列为性能改进。

课程接口收窄为 `arrival_fixed` 和 `single_fixed`：前者只有固定远／近基础到达；后者加入单障碍镜像及绕后自由起点。CLI 和 `train()` 默认先进入 `arrival_fixed`，不自动扩展几何；原 `fly` 八类混合需显式选择。

从上述 v4 继承检查点进行 12 次基础到达采样更新，批量 64、384 步、种子 90701、零预热、使用偏置候选。奖励、PPO 联合采样概率、身体策略和到达标准均不变。相同 128 个代理条件与扰动下，训练前／后确定性安全完成为 **85/128 → 67/128**：远起点 52/64 → 33/64，近起点 33/64 → 34/64；其余均发生观测报告但没有真实到达，不能将 128 次报告当作成功。对应的两例空场 MuJoCo 为 **0/2 → 0/2**，均无安全违反，但最近真实目标距离仍约 0.085–0.097 m，末段退回失败。训练权重保留于 `results/intent_arrival_learning_01/controller.pt`，未采用为默认。

已经停止增加训练、单障碍课程和几何变化。下一步先辨识可用的低速正反向响应，再检查采样训练为何改善不了确定性接近／停止；基础到达稳定后才进入固定障碍及镜像。没有本轮的结构优势、泛化或实机结论。

本轮 7 项不同的针对性测试通过，共执行 9 次方法检查，覆盖随机数隔离、固定镜像、通路重构、原／新回路联合概率重放及竞争梯度。测试中 4 次不保存的 PPO 更新另列。实际训练 108 次优化器更新、294,912 个代理转移，约 115.9 s；另有 374,784 个无更新代理转移、14 个导航物理回合和 6 个身体响应回合。导航物理回合含首批误选的两个双障碍回合，均如实保留，随后只补遗漏镜像；没有重复首例。无新身体策略训练、实机动作或视频渲染，货币费用未知。

```bash
python -m channel_competition.intention_probe --focused --checkpoint channel_competition/results/fly_intent_02/controller.pt --output channel_competition/results/new_mode_probe --seed 90501 --repeats 8 --steps 384
python -m common.go2.response_probe --output channel_competition/results/new_body_probe
python -m common.go2.response_probe --output channel_competition/results/new_body_probe --fit-offset channel_competition/results/new_response_candidate.json
python -m common.go2.response_probe --low-speed --output channel_competition/results/new_low_speed_probe --calibration channel_competition/models/response_stop_candidate.json
python -m channel_competition.bio_experiment --checkpoint channel_competition/results/fly_intent_02/controller.pt --cases-file channel_competition/evidence/intent_modes_single_cases.json --sampling-mode intent_only --output channel_competition/results/new_physical_probe --deadline 40 --workers 2
```

`--pathway-study` 在相同固定代理任务上执行三个单项驱动诊断；`--response-calibration` 可分别传给聚焦探测和训练器。`--sampling-mode` 的物理诊断只支持 fly v3／v4，默认始终是确定性部署。以上命令是已知开发流程，输出目录须不存在。不要在现有低速模型缺口尚未修正时直接追加训练；需要从干净仓库初始化试验时，训练器支持显式 `--architecture fly_circuit_v4 --phase arrival_fixed`，无需依赖本地历史权重。

## 持续意图与学习通路探索

以下为上一轮结果；当前随机数隔离、课程默认值及新增竞争候选以上节为准。

2026-11-16 用户明确把关注点放到学习过程：10 Hz 独立动作噪声可能打断绕行，应该学习能够持续、又能被新危险更新的动作意图。本轮实现 `FlyIntentNetwork`，并完成两段小规模学习与物理探测。**意图续持和对应的学习概率已经实现；安全导航尚未学成，默认权重未替换。** 全部任务属于可修改的开发条件。

新增状态是一个有符号意图 `z`，与原来的快活动、适应迹、持续活动一起保存。当前感觉驱动差、上一持续状态差、两侧绝对危险及前后危险共同决定可学习目标 `m` 和时间尺度 `tau`。`tau` 范围为 0.15–2 s，更新量 `alpha=1-exp(-dt/tau)`；这是机器人学习假设，不是生物拟合值。意图经有界投射进入快／持续群体，原感觉驱动继续直接影响这些群体。前进、后退、暂停与转向均由回路读出，意图不是外部路线或动作接管器。

当前训练默认使用 **续持／重选**：采样更新事件 `b ~ Bernoulli(alpha)`；`b=0` 时完整保留上一意图，`b=1` 时从 `Normal(m, sigma_z)` 采样新意图。之后围绕网络运动读出采样较小的运动残差。PPO 使用 `log p(b) + b*log p(z_new) + log p(motor | z)`，重放保存的事件和意图；续持时没有新意图的概率项。32 步反传窗口保留意图状态，后续回报仍跨窗口。价值头读取本步选择前的因果状态并停止演员梯度，避免把新采样意图泄漏给价值基线。连续高斯意图仍可通过 `--intent-exploration gaussian` 使用，其条件方差和概率也被重放。

确定性执行使用条件均值更新 `z=(1-alpha)*z_previous+alpha*m`，没有探索采样；意图状态仍参与实际动作。新建模型的初始时间尺度为 1.8 s，初始意图标准差为 `exp(-0.4)`，运动残差标准差为 `exp([-1.8,-2.3])`；这些是本轮试验选择，不能当成最优设置。总参数 **23,213**，部署动作链 **8,169**，动态标量 **193**。前三组状态初值仍为 0.5，第四组形状 `B×1`、初值零；`features` 宽度保持 `4*n+8`。检查点按架构加载，v2 不会被隐式迁移成 v3。

```mermaid
flowchart LR
    X[因果观测与上一神经状态] --> I[意图目标与更新概率]
    Z[上一持续意图] --> U[续持或重选]
    I --> U
    U --> N[双侧快与持续群体]
    X --> N
    N --> A[前后速度与转向]
    X -.采样前且停止梯度.-> V[价值基线]
    R[后续成功与失败回报] -.联合概率学习.-> I
    R -.联合概率学习.-> N
```

相关噪声用于 PPO 探索有已有研究动机，见 [Colored Noise in PPO](https://arxiv.org/abs/2312.11091)；本轮的内部意图、续持事件及联合概率是项目设计，不能把该论文当作本项目有效性的证明。策略更新沿用 [PPO](https://arxiv.org/abs/1707.06347) 的裁剪目标。没有改变奖励、折扣 0.999、λ=1、安全失败终止或到达标准，也没有无障碍运动预热。

`--phase fly` 均分八类任务：无障碍近目标、近目标后有障碍、普通短程、近对称单障碍、单道贴边障碍、完整交替双障碍、第二次遭遇的自由起点、动态横穿。任务标签和未来运动只用于环境及记录。中途起点已经越过的障碍另记，`newly_passed_barriers_mean` 只计新越过量；不能把中途起点当作完整连续绕障。

### 本轮观察与负结果

最初固定 64 个开发世界，连续高斯意图使单障碍／完整交替任务的转向同号时段从约 **0.20 s** 增至 **0.63／0.65 s**，仍没有安全到达。这里按有效时间除以相邻符号反转次数加回合数计算，没有转向死区；世界种子一致，但不同采样器会消耗不同随机数，不是相同观测快照干预。初始化时意图目标和状态为零，两种回路的确定性轨迹逐值相同。

随后固定另 32 个近对称单障碍世界，分别改变初始时间尺度或意图投射增益，均不更新权重：

| 探索方式 | 时间尺度／增益 | 安全越过障碍 | 安全到达 |
| --- | --- | ---: | ---: |
| 连续高斯 | 1 s／1 | 1/32 | 0/32 |
| 连续高斯 | 1.8 s／1 | 2/32 | 0/32 |
| 连续高斯 | 1 s／2 | 1/32 | 0/32 |
| 续持／重选 | 1 s／1 | 1/32 | 0/32 |
| 续持／重选 | 1.8 s／1 | 3/32 | 1/32 |
| 续持／重选 | 1 s／2 | 5/32 | 0/32 |

“安全越过”表示首次安全失败前机器人足迹完全越过障碍，之后仍可能失败。续持意图的同号时段达到约 **1.9–3.3 s**，实际转向同号时段仍只有约 **0.47–0.66 s**。意图保持不等于动作保持，更不等于完整导航。这些是未训练网络的采样经验，不能报告为学到的能力。

两段训练均从新初始化开始，种子 89101、批量 64、384 步／回合、完整几何、零运动预热。第一段使用 1 s 连续高斯意图，共 24 次采样更新；第二段根据上述开发观察选择 1.8 s 续持／重选，共 16 次。两者改变了采样方式、初始时间尺度和更新量，不能比较为公平样本效率实验。

| MuJoCo 固定六例 | 真实到达 | 安全完成 | 有接触 | 有安全违反 |
| --- | ---: | ---: | ---: | ---: |
| 初始化 | 1/6 | 0/6 | 4/6 | 5/6 |
| 连续高斯意图训练后 | 0/6 | 0/6 | 4/6 | 5/6 |
| 续持／重选训练后 | 2/6 | 0/6 | 4/6 | 6/6 |

六例包含单障碍镜像、双障碍镜像、横穿和近目标有障碍，截止 40 s。续持版本有 3 次观测完成报告，其中仅 2 次存在真实到达；不能把第三次报告算作成功。三批均核对神经指令原值进入身体执行，规划器调用为零。两段预训练前检查点只差意图门的初始偏置，意图目标与初态均为零，因此共用一次确定性初始化物理参照。固定 64 任务的训练后代理中，单障碍、完整交替、横穿三类也均没有安全到达；训练器另保存的 128 任务探测使用不同世界，不能混为同一批。

续持版本在这六个物理任务前 10 s 内的意图更新概率仍约 **0.053–0.055**，尚未显示显著的危险相关更新。轨迹出现绕行，但仍有足迹净空违反、接触和终点收敛失败。下一轮优先检查：成功的随机意图怎样成为确定性策略；坚持／重选事件的长期信用能否被价值基线区分；意图如何与提前减速和足够转向协同。条件均值可能平均掉左右两种有效选择，是待检验假设，不是已经证明的失败原因。暂不继续增加同类训练次数。

证据与逐例记录见 [fly_intent_01.json](evidence/fly_intent_01.json)，场景见 [fly_intent_01_cases.json](evidence/fly_intent_01_cases.json)，本地三组[物理轨迹图](results/fly_intent_02/physical_comparison.png)。最后两份候选分别保存于 `results/fly_intent_01/controller.pt` 和 `results/fly_intent_02/controller.pt`，均未替换默认 H/P 参考。

15 项不同的针对性检查通过，因新增续持采样及修改初始时间尺度共执行 18 次测试；包括联合密度、跨窗口重放、采样前价值基线、梯度隔离、续持／危险更新接口和旧架构兼容。测试中的 6 次内存 PPO 更新不计作训练成果。正式小试验合计 **40 次采样更新、360 次优化器更新、983,040 个代理转移**，其中 489,213 个有效；训练墙钟约 **6.01 min**。另有 368,640 个无参数更新的代理探测转移、18 个物理回合（含初始化共 694.22 s，工作进程墙钟合计 178.01 s）。没有新增身体策略训练、实机动作或视频渲染，货币费用未知。初始探测曾因恒零意图的相关系数未定义而中断 JSON 写入；已修复为 `null` 并从已保存数组恢复，没有重跑该批。

```bash
python -m channel_competition.spatial_training --architecture fly_circuit_v3 --intent-exploration renewal --output channel_competition/results/intent_candidate --warmup 0 --updates 16 --batch 64 --steps 384 --phase fly --device cuda --seed 89101
python -m channel_competition.intention_probe --checkpoint channel_competition/results/intent_candidate/controller.pt --intent-exploration renewal --output channel_competition/results/intent_probe --batch 64 --steps 384
python -m channel_competition.bio_experiment --checkpoint channel_competition/results/intent_candidate/controller.pt --cases-file channel_competition/evidence/fly_intent_01_cases.json --output channel_competition/results/intent_physics --workers 2 --deadline 40
```

以上输出目录须尚不存在。新建训练默认 v3、续持／重选、1.8 s 初始时间尺度、`fly` 任务混合及零预热；恢复检查点保留其架构和参数。原 1 s 高斯初始化探测由 `intention_probe` 显式保持，未随训练默认值改变。

## 新组合网络：结构先行

2026-11-16 按用户纠正，将顺序改为**核心结构实现 → 少量功能／闭环探索 → 必要的学习通路调整**。此前 `spatial_turn_v1` 仍主要是通用卷积、快慢递归和共同运动头：障碍缺乏专门的速度抑制通路，快状态没有瞬态适应，目标比较也没有实现 PFL 移相与非线性汇合。上一轮实际重放发现“转向受障碍影响、前进几乎不变”，支持优先补齐速度与转向的结构组织；它不能证明仅改结构就能解决失败。

以下记录本轮学习之前的 [fly_navigation.py](fly_navigation.py) 核心审计，架构字段 `fly_circuit_v2`；当前 v3 复用其通路。初版 `fly_circuit_v1` 没有策略训练产物，审计后因状态语义与参数形状改变而升级版本，不自动将初版检查点当作新版加载。功能组合如下：

| 部分 | 具体计算与作用 | 证据和设计边界 |
| --- | --- | --- |
| 目标比较 | 目标方向柱与 ±67.5°／180° 移相朝向相加，经非线性、群体求和形成双侧目标驱动和增益；航向不确定度调节方向证据 | 借鉴 [PFL2／PFL3 论文模型与实验](https://www.nature.com/articles/s41586-024-07039-2)；目标幅度、不确定度调制与机器人读出参数由本项目设计 |
| 运动减速证据 | 小物体角宽调谐、前外侧方位调谐、后向前运动选择性，汇入神经速度抑制 | 借鉴 [LPLC1 的运动选择性减速](https://pmc.ncbi.nlm.nih.gov/articles/PMC9177691/)；跟踪几何运动代理替代实际视网膜输入，不是视觉模型移植 |
| 静态／接近支路 | 表面距离、径向接近／远离、观测年龄和不确定度产生另一组方向证据 | 机器人补充设计，处理静态墙与零运动情况；不把径向接近计算冒称完整 LPLC2 |
| 瞬态与持续转向 | 快活动减适应迹形成瞬态输出；另一路递归状态保持转向，相反证据经可学习门加快旧状态更新 | 借鉴 [DNa02／DNa01 的不同转向动力学](https://cdn.elifesciences.org/articles/102230/elife-102230-v1.pdf)；适应方程、竞争和更新门是机器人假设 |
| 汇合与动作 | 目标、左右绝对障碍证据和实际／上一转向输入汇入双侧群体；可学习行进意图产生前／后运动群体，各自接受方向危险抑制 | 汇合位置、连接符号、目标分流抑制和速度协调可学习；不是已经证实的 LPLC1→PFL／DN 解剖通路 |

LPLC1 原研究主要支持减速，不能据此宣称它负责左右绕行。DNa01／DNa02 原研究中转向滤波器的双相／单相性质，也不等于本代码的适应状态已经在果蝇中被直接验证。当前没有重建完整 VNC，实际身体控制仍由冻结 Go2-W 策略承担。上述三个文献机制与新增机器人连接假设必须分别表述。

```mermaid
flowchart LR
    G[目标与自身朝向] --> P[PFL 启发的移相群体比较]
    S[因果表面与运动观测] --> E[方向运动证据与表面证据]
    P --> D[双侧感觉与目标汇合]
    E --> D
    E --> V[前后运动群体与方向抑制]
    P --> V
    B[实际与上一运动] --> D
    D --> F[快活动减适应迹]
    D --> H[持续状态与更新门]
    F --> Y[双侧差读出转向]
    H --> Y
    Y --> V
    V --> M[冻结 Go2-W 身体策略]
    Y --> M
```

输入仍是 64 个方向柱，原六个字段不变，另增几何视网膜角速度（rad/s）与物体投影角宽（rad）；神经证据计算用估计角速度补偿自身旋转。当前近似忽略自身横移及物体旋转，完整矩形尺寸仍来自模拟检测，不能视作真实视觉或 MID360 接口。新增量没有使用未来轨迹、真值碰撞标签、路线或动作建议。

每侧有 32 个快活动、32 个适应迹和 32 个持续状态，共 **192 个动态标量**。群体率为 `0.5 + 0.5*tanh(input)`，三组状态中性初值均为 0.5；瞬态仍为快活动减适应迹，递归围绕中性率计算。空间投影仅存储有效半场，连接强度、增益、门控和时间尺度可训练。新增 `decision_bias` 为零初始化的可学习双侧偏置；零偏置时保留镜像关系，训练出偏置后要同时反射该内部偏置才有相同的镜像关系，不能继续声称任意已训练策略严格左右等变。

快 0.08–0.20 s／适应 0.25–0.65 s／持续 0.45–1.50 s 的时间常数范围是机器人设计值，没有拟合生物数据。网络共 **22,884 个训练参数，动作链使用 7,905 个参数**；价值头和探索方差只用于训练。价值头分别读取每侧状态与因果特征，经过共享非线性后再汇合，避免先对互补群体取均值丢掉转向信息；其输入仍停止梯度。共享 `BioParameters` 中的 `activation`／`hidden` 是历史字段，不控制这份新回路的群体率或价值头宽度。

行进意图由目标前后分量和可学习状态读出组成，距离驱动幅度连续趋近零；前后群体分别受障碍证据抑制。抑制本身不能制造相反方向的意图。转向也随连续任务驱动幅度调整，因此零位置误差、零实际平移速度是运动指令的零点，包括有障碍或残留记忆的情况；没有终点范围判定、动作覆盖或新到达条件。输出范围和执行周期不变。

该次审计后的学习器保存三组状态，按架构加载检查点，源码快照包含新模块。当时只修改价值头因果输入的保留方式，尚未改变奖励、长期回报、PPO 更新方法和训练分布；当时新建训练默认 v2，现已由本页上方的 v3 学习入口替代。复现旧候选须显式指定架构和任务阶段，`--resume` 以检查点内架构为准。不能使用旧空间候选权重作为新版继续训练；默认 `models/navigation.pt` 未替换。

### 结构审计与修复

本轮受控审计发现并修正以下问题。证据见 [fly_circuit_audit_01.json](evidence/fly_circuit_audit_01.json)，所有数值属于未训练网络的合成输入检查。

| 已复现的问题 | 修正 | 验证结果 |
| --- | --- | --- |
| 在目标、实际零速度且侧前方有障碍时，仍输出 −0.0528 m/s、−0.1665 rad/s | 分开运动意图与抑制，两种运动指令受连续任务驱动调节 | 相同目标条件输出为零，加入残留状态也成立 |
| 单一危险量直接相减，增加后方墙反而加大倒退 | 前后运动群体分别接受方向危险抑制 | 固定倒退意图下，后方抑制使速度潜变量由 −0.8 收缩至 −0.0398 |
| 静态跟踪从新鲜变为 1 s 旧、位置标准差从 0.03 升至 0.4 m 后，前进由 0.344 升到 0.383 m/s | 运动证据可随置信度减弱，已跟踪表面证据单独保留，并接受不确定度输入 | 同一组新旧观测，新版前进由 0.402 降至 0.397 m/s；两版之间的速度绝对值不是性能比较 |
| 平衡转向输入在硬整流零点没有梯度，严格左右共享也不能学出偏侧选择 | 平滑中性率与零初始化可学习决策偏置 | 对平衡输入的转向梯度从零恢复；偏置可产生选择，但尚未学习实际绕行策略 |
| 左右危险先相减，门控丢掉同时拥挤的绝对量；空间权重有一半永久被屏蔽 | 独立兴奋／抑制投影，绝对证据进入门控，只存有效半场参数 | 1,024 个空间权重在探测中均有梯度；门控可以响应相等的两侧危险 |
| 航向标准差被编码但未用于新核；中性互补状态先取均值会丢掉价值信息 | 航向置信度进入目标比较与前后投影；价值头在两侧非线性之后汇合 | 目标驱动对航向不确定度有响应，价值损失仍不改变策略编码与递归 |

**审计没有解决任务学习。** 正对称墙体的这组未训练探测仍输出约 0.275 m/s 前进、零转向；零初始化偏置仍无预选绕行侧。当前只恢复了表达和学习选择的能力，未证明停障、连续绕障、动态恢复或物理稳定性。

38 项不同的针对性检查通过，其中新回路 12 项。第一批执行 37 项，随后补航向输入并只复查新回路 12 项。两次新回路接口检查共执行 2 次不保存参数的内存 PPO 更新、256 个采样代理转移和 256 个可微代理转移；没有策略训练产物、MuJoCo 回合或实机动作。

### 初版组合网络的历史检查

以下结果对应审计前 `fly_circuit_v1`，保留用于追溯，不能作为当前版本的响应数值。固定位置、速度、目标与上一指令，只改变合成障碍刺激；数字均为神经指令或状态，不是机器人实测轨迹：

| 受控条件 | 实测结果 | 能支持的结论 |
| --- | --- | --- |
| 正前方目标、无障碍；加入左／右侧前方障碍后各更新 20 步 | 前进指令由 0.458 变为 0.308 m/s，左右条件转向分别约 −0.394／+0.394 rad/s | 障碍同时进入速度和转向读出，镜像映射成立 |
| 障碍右→左→右，每段固定 1.5 s | 两次切换后均在 2 个神经更新内得到反向且幅度 >0.1 rad/s 的指令 | 这组刺激下旧转向可被重写；不是连续绕障成功率 |
| 同侧恒定驱动 4.5 s 后撤去 | 持续输入末尾瞬态约 0.000045、持续状态约 0.863；撤去后瞬态转负，持续状态逐步衰减 | 已实现适应与持续分工，区别于两个普通低通状态 |
| 同角宽、同径向速度，角运动方向相反 | 后向前的运动证据约 0.294，反方向为 0 | 实现了所声明的方向选择性，未验证真实视觉泛化 |

初版证据与输入记录见 [fly_circuit_01.json](evidence/fly_circuit_01.json)；本地历史图见 [初版受控通路响应](results/fly_circuit_structure_01/circuit_probes.png)。初版当时通过 33 项检查，包含两次不保存参数的新回路接口更新；与本轮审计成本分开记录。

```bash
python -m unittest tests.test_fly_navigation tests.test_spatial_navigation tests.test_bio_navigation tests.test_point_arrival -v
```

该次审计提出的持续探索与任务覆盖工作已经在本页上方开展；最新学习结果和未解决问题以“持续意图与学习通路探索”为准。

## 候选 A：空间编码与长期回报

`SpatialTurnNetwork` 用 64 个机器人坐标方向柱保存当前跟踪矩形表面和已知地图边界，字段包括距离、径向相对速度、年龄、不确定度、有效返回及来源。它只重编码已有因果观测，不求路线、碰撞时间或动作可行性。默认最多接收 8 个跟踪对象；当前训练分布最多 4 个。模拟检测仍提供完整矩形尺寸和身份，不能称为真实 MID360／视觉接口，也不能称为 LPLC 碰撞检测。

目标方向与方向柱共同进入共享卷积编码，保留 8 个空间分区后进入双侧群体。每侧有 32 个快状态和 32 个持续状态；可学习时间尺度、对侧递归和更新门共同影响动作。左右通路共享参数，镜像观测对应相反转向和相同前后速度。速度由双侧读出均值产生，转向由双侧读出差产生，均由训练决定；没有选路规则或额外输出平滑器。该功能组织借鉴 PFL 的方向比较和下行通路的时间尺度差异，连接、镜像约束、门控及训练目标是机器人设计假设，不是实测果蝇连接组。

候选含 28,119 个可训练参数；实际动作链使用 23,892 个参数和 128 个动态状态，剩余为价值头及训练探索方差。部署不执行价值头。动作范围仍为前进 0.75 m/s、后退 0.25 m/s、转向 ±1.1 rad/s。

生物依据分别见 [PFL 方向比较与转向读出](https://www.nature.com/articles/s41586-024-07039-2) 和 [DNa01／DNa02 的持续／瞬态转向差异](https://elifesciences.org/articles/102230)。本候选只采用功能抽象，没有复制原论文的全部连接、PFL2 增益通路或 DN/VNC 运动回路，不能称为这些回路的完整移植。

```mermaid
flowchart LR
    S[因果跟踪与已知边界] --> R[64 方向表面编码]
    G[目标方向与自身运动] --> E[共享空间编码]
    R --> E
    E --> F[双侧快状态]
    E --> P[双侧持续状态与更新门]
    F <--> P
    F --> M[双侧神经读出]
    P --> M
    M --> B[冻结 Go2-W 身体策略]
    F -.停止梯度.-> V[仅训练使用的价值头]
    P -.停止梯度.-> V
```

`spatial_training` 先在无障碍任务中用原可微代理学习基本运动，再用 recurrent PPO 学习避障。反传窗口仍为 32 步，前向状态继续保留；折扣为 0.999、λ=1 的回报包含整个采样回合的后续成功／失败，因此不会在第 32 步切断早期动作的回报优势。价值头仅用于训练，输入与策略相同，不读真实位姿、未来运动或路线。当前回合在真实中心进入终点标记或代理几何穿透／越界时结束，5 cm 余量只作软风险与预警；截止时间按有限任务终点处理。保留近目标、普通与交替开口子任务分别报告，不能用总体均值掩盖后续换向失败。

价值头读取停止梯度的群体活动，其损失不能绕过策略损失改动感觉编码和递归状态。PPO 每次小批次更新前检查近似 KL，超过 0.03 即停止该批后续更新；这不是动作限制，也不保证单步更新绝不超过阈值。可选 `--opening-curriculum` 只改变训练障碍半高，始终保持外端贴住地图边界，最后 20 次更新使用完整几何；不向策略提供开口中心、通过顺序或路线标签。原难度确定性代理探测和 MuJoCo 复测另列。

```bash
python -m channel_competition.spatial_training --architecture spatial_turn_v1 --phase turning --output channel_competition/results/spatial_candidate --warmup 60 --updates 80 --batch 128 --steps 384 --device cuda --seed 89101 --opening-curriculum
python -m channel_competition.bio_experiment --checkpoint channel_competition/results/spatial_candidate/controller.pt --cases-file channel_competition/evidence/spatial_turn_01_cases.json --output channel_competition/results/spatial_candidate_check --workers 4
```

候选在单独结果目录保存权重，不覆盖 `models/navigation.pt`。同一个 `BioNavigator` 按检查点架构字段加载，仍以 10 Hz 神经更新、50 Hz 身体执行运行；到达阈值、接触／净空评价和全部动作权限不变。首轮是方法探索，结构、输入容量和学习方式均有变化，不能作为结构归因或公平优势证据。

## 候选 A 首轮实现与探索结果

2026-11-16 已完成本轮实现、三段训练探索和两批共 16 个 MuJoCo 回合。任务为此前相同的八例小障碍、交替开口、六道障碍和实体侧墙镜像场景；全部属于开发条件。任务清单见 [spatial_turn_01_cases.json](evidence/spatial_turn_01_cases.json)，完整设置、分任务结果、负结果及成本见 [spatial_turn_01.json](evidence/spatial_turn_01.json)。

| 阶段 | 训练与处理 | MuJoCo 真实到达 | 安全到达 | 有接触回合 |
| --- | --- | ---: | ---: | ---: |
| `spatial_turn_01` | 60 次无障碍运动预训练 + 60 次直接困难任务 PPO | 0/8 | 0/8 | 8/8 |
| `spatial_turn_02` | 从同一运动权重开始开口课程，保存到第 50 次更新后中止 | 未运行 | 未运行 | 未运行 |
| `spatial_turn_03` | 修正训练更新后，从同一运动权重完成 80 次课程 PPO | 2/8 | 0/8 | 8/8 |

第二段日志出现近似 KL 最大 0.555，近目标控制也退化。代码检查确认价值损失可通过共享群体活动改动策略，而且旧 KL 检查在一整轮小批次更新后才进行；现已停止价值梯度进入策略，并在每次小批次变更前检查 KL、分别裁剪两组梯度。新版本的七项专用测试包含这一梯度隔离及跨 32 步窗口的后续回报测试；加上现有神经／到达和探索评价，共 30 项针对性测试通过。训练稳定性的修正不能当作神经结构优势。

最终固定原难度、确定性代理探测为：近目标 **31/32** 安全到达，普通任务 **7/32**，完整交替开口 **0/32**，中途起步 **3/32**。完整交替开口连第一道障碍都没有安全越过。早期较宽开口的成功不代表原任务成功；中途起步可能已经位于某道障碍之后，其通过计数也不能当作从起点完成连续绕障。

对最终八条物理记录，在首次安全违反前固定自身观测进行神经重放，原指令逐值一致。删除对象输入后，每例平均前进指令变化仅 **0.0026–0.0044 m/s**，转向变化为 **0.030–0.201 rad/s**；原策略此时仍前进约 **0.55–0.57 m/s**。记录中这一阶段的前进指令没有超过 0.7 m/s，不支持把失败归结为输出上限饱和。由此可见对象信息确实影响了转向，但当前学习没有形成足够的减速与绕行协同。这是固定自身观测、保留原上一指令的输入依赖诊断，既不是闭环移除实验，也不证明该结构无法学会避障。

当时提出优先研究速度／转向联合学习与持续探索。用户随后纠正为先修改核心结构，当前执行顺序以上面的“新组合网络：结构先行”为准。现有 10 Hz 独立输出噪声仍未证明能提供足够有效的绕行经验；它是后续学习研究问题，不再代替本轮神经通路实现。

本轮已记录训练至少 10,076,160 个代理转移，其中 2,833,004 个为未终止样本的有效转移；中止段还存在未保存尾段，不能报成精确总数。共用运动预训练只计一次，三段训练墙钟约 24.0 min。新增物理仿真含初始化共 351.32 s，工作进程墙钟合计 109.88 s；没有新增身体策略训练、实机或视频渲染，货币费用未知。原默认权重同八例的 2/8 安全结果来自此前记录，本轮未重复运行。原始权重与源码快照在各 `results` 目录；最新入口重跑使用修正后的训练器，不会重现已中止的旧梯度耦合实现。

本地结果：[最终权重](results/spatial_turn_03/controller.pt)、[物理轨迹图](results/spatial_turn_03_check/trajectories.png)、[训练曲线](results/spatial_turn_03/learning_curves.png)。未替换打包的默认 H/P 权重。

## H/P 参考网络原理与权限

设计参考 [Lanz 等的 hΔK/PFG 分裂吸引子研究](https://www.nature.com/articles/s41586-026-11144-9)。这里采用双群体递归、不同突触时间尺度、共享抑制及可训练抑制门的计算结构。32 列感觉编码、运动读出、机器人训练目标和参数范围是工程扩展，不是 MaleCNS 实测权重或已证实的果蝇动态避障回路。

P 接收当前感觉驱动，P→H 慢递归与 H→P 快反馈共同维持／更新状态。新版释放门同时抑制 H、减弱旧 H→P 反馈，并缩短 P→H 痕迹的衰减时间，让新证据可以更快改写旧动作。H 使用平滑有界率，P 使用软整流后的有理饱和率，避免旧硬截断使大部分感觉梯度消失。共享抑制参与竞争；运动读出仍只读取 H/P 活动。

对象编码从直接求和改为两个可学习注意力头，查询依赖当前自身观测及 H/P 状态，包含一个空对象 token。对象顺序不影响结果，填充槽不参与竞争；注意力不计算人工碰撞评分，也不屏蔽动作。v3 增加检测矩形的半尺寸和相对方向，让网络具有区分薄墙与厚障碍的信息；代理损失也使用矩形。实际策略尚未可靠利用终点薄墙几何，不能把接口修复称为该任务已解决。目标和对象位置／速度改用机器人坐标；边界保留世界轴距离。

输入为当前估计位姿、测得速度、目标、地图边界、障碍跟踪状态及其年龄／不确定度、上一条神经指令。适配器仅得到目标和边界，不得到仿真对象、障碍未来日程、场景编号或真值。对象排序和缩放只是感觉编码，不产生路线、碰撞评分或动作屏蔽。

v3 网络含 **19,424 个可训练参数、197 个动态标量、1,024 个固定环形核标量**；v2 为 19,296 个参数，原参考网络为 14,016 个。旧神经权重通过版本字段读取，仅用于研究对照。神经更新周期 0.1 s，身体执行周期 0.02 s；两次更新之间原值保持神经输出。运动细胞范围为前进 0.75 m/s、后退 0.25 m/s、转向 ±1.1 rad/s。

新增 v5 感觉通路候选含 **19,882 个可训练参数**，动态标量与固定环核不变。对象查询先除以 `sqrt(1 + mean(q²))`，再由每头可学习的 0.5–2.0 增益调节，限制查询尺度但保留 H/P 对注意力方向的影响。检测矩形的四角转换到机器人坐标，经共享网络编码、平均汇聚后作为对象特征残差；残差末层从零初始化，角点顺序不影响结果。角点只表达检测几何，不计算通路、风险或动作。此候选尚不能等同于默认 v3 权重，是否采用以物理复测为准。

```mermaid
flowchart LR
    S[因果感觉与目标] --> E[可训练编码]
    E --> P[P 群体]
    E --> G[抑制门]
    P -->|慢递归| H[H 群体]
    H -->|快反馈| P
    H --> G
    P --> G
    G --> H
    G -->|调节反馈与痕迹衰减| P
    H --> I[共享抑制]
    P --> I
    I --> H
    I --> P
    H --> M[神经运动细胞]
    P --> M
    M --> B[冻结身体策略与电机执行]
```

## 实现索引

| 文件 | 入口与职责 |
| --- | --- |
| [bio_navigation.py](bio_navigation.py) | `BioParameters`：19 行；`checkpoint_parameters`：33 行；`encode_observation`：49 行；`SplitNavigationNetwork`：106 行／`step`：152 行／`budget`：236 行；`model_from_checkpoint`：249 行；`neural_motor_command`：275 行；`BioNavigator`：280 行／构造：284 行／`observation`：302 行／`command`：321 行／`budget`：350 行。检查点工厂含 GRU，v5–v9 保持／重选部署及显式采样诊断 |
| [gru_navigation.py](gru_navigation.py) | `DirectionalGRUNetwork`：12 行／构造：15 行／`initial`：34 行／`features`：37 行／`dynamics`：45 行／`policy`：51 行／`decode`：57 行／`step`：60 行／`budget`：66 行。共享方向与运动编码、普通 GRU 状态和直接动作读出 |
| [gru_comparison.py](gru_comparison.py) | `cases`：22 行；`prepare`：54 行；`train_pair_member`：76 行；`physical_job`：131 行；`evaluate`：164 行；`report`：199 行；`learning_figure`：257 行；`trajectory_figure`：279 行；CLI：315 行。三种子配对训练、相遇时刻探测、物理分项结果与学习／轨迹图；可按已完成的方法及种子分批评价 |
| [fly_navigation.py](fly_navigation.py) | `positive_parameter`：1`?7 ?行；`GoalComparator`：2`?2 ?行／`confidence`：3`?9 ?行／`forward`：4`?3 ?行；`MotionEvidence`：6`?2 ?行／`forward`：8`?4 ?行；`FlyNavigationNetwork`：10`?7 ?行；`initial`：16`?0 ?行；`features`：16`?5 ?行；`dynamics`：20`?2 ?行；`decode`：25`?1 ?行；`policy`：25`?7 ?行；`step`：26`?3 ?行；`budget`：26`?9 ?行。目标／障碍／反馈投射、快慢状态、前后运动群体与读出 |
| [fly_navigation.py](fly_navigation.py) 持续意图与竞争 | `FlyIntentNetwork`：280 行／构造：28`?9 ?行／`initial`：30`?9 ?行／`intention_distribution`：31`?2 ?行／`project_intent`：32`?5 ?行／`dynamics`：33`?3 ?行／`policy`：36`?3 ?行／`budget`：36`?9 ?行；`FlyIntentCompetitionNetwork`：377 行／构造：38`?5 ?行／`features`：38`?9 ?行／`project_intent`：395 行。v3 联合采样与选择前价值头；v`?4 ?目标投射竞争 |
| [fly_navigation.py](fly_navigation.py) 持续局部目标 | `FlyLocalGoalNetwork`：407 行／构造：41`?9 ?行／`features`：43`?5 ?行／`project_intent`：44`?1 ?行／`local_surface`：48`?4 ?行／`motion_goal_logits`：48`?7 ?行／`dynamics`：49`?0 ?行／`policy`：49`?5 ?行／`motor_command`：50`?1 ?行／`motor_log_prob`：51`?1 ?行／`step`：52`?7 ?行／`budget`：53`?3 ?行。学习局部方向、统一速度／转向目标、制动前探索及动作变换密度 |
| [fly_navigation.py](fly_navigation.py) 动态响应试验 | `MotionAnticipation`：54`?0 ?行；`FlyPredictiveNavigationNetwork`：60`?1 ?行／`features`：60`?9 ?行；`FlyForecastNavigationNetwork`：63`?3 ?行；`FlyIntendedMotionNetwork`：69`?1 ?行／`expected_speed`：70`?0 ?行；`FlyMotionDirectionNetwork`：70`?9 ?行／`features`：72`?4 ?行／`motion_goal_logits`：73`?3 ?行。因果运动预估、噪声选择、有符号速度到局部目标的竞争；紧凑混合任务仍失败 |
| [spatial_navigation.py](spatial_navigation.py) | `directional_field`：1`?5 ?行；`SpatialTurnNetwork`：7`?7 ?行；`initial`：10`?1 ?行；`features`：10`?4 ?行；`dynamics`：12`?2 ?行；`decode`：14`?2 ?行；`policy`：14`?8 ?行；`step`：15`?4 ?行；`budget`：16`?0 ?行。共用方向编码及可选几何运动字段；保留旧空间候选 |
| [spatial_training.py](spatial_training.py) | `random_streams`：33 行；`NavigationProxy`：39 行；`barriers_passed`：69 行；`observation`：77 行；`step`：100 行；`metrics`：137 行；`advantages`：165 行；`collect`：182 行；`ppo_update`：245 行；`training_world`：307 行；`static_sequence_world`：325 行；`single_obstacle_world`：366 行；`intention_world`：392 行；`train`：446 行；`main`：542 行。共享循环 PPO，支持 GRU 架构及相同运动编码学习率 |
| [mixed_training.py](mixed_training.py) | `MixedSequenceWorlds`：16 行／构造：17 行；`sample`：66 行；`description`：98 行。显式混合场景、完整回合及可选安全会遇起点；无历史记录时采样完整任务，环境运动相位不进入神经输入，全部 PPO 动作重新采样 |
| [intention_probe.py](intention_probe.py) | `behavior`：2`?0 ?行；`probe`：5`?0 ?行；`exploration_study`：9`?6 ?行；`focused_metrics`：12`?8 ?行；`focused_probe`：167 行；CLI：22`?7 ?行。部署语义按检查点区分，显式 `conditional_mean`／`motor_only`；固定任务与驱动对照、首次失败前汇总和环境扰动核对，不更新参数 |
| [bio_training.py](bio_training.py) | `sample_world`：28 行；`body_response_features`：151 行；`moving_objects`：159 行；`clearance`：182 行；`proxy_failure`：211 行；`surface_visibility`：221 行；`safety_risk`：259 行；`rollout`：265 行；`fit_response`：409 行；`train`：450 行；`main`：529 行 |
| [bio_simulation.py](bio_simulation.py) | `protocol`：22 行；`navigate`：32 行 |
| [classical_navigation.py](classical_navigation.py) | `BaselineParameters`：2`?7 ?行；`tracked_boxes`：5`?4 ?行；`rectangle_gaps`：6`?1 ?行；`observed_route`：8`?3 ?行；`ClassicalNavigator`：12`?7 ?行／`route_distance`：14`?3 ?行／`rollout`：16`?8 ?行／`apf`：18`?5 ?行／`dwa`：21`?3 ?行／`trajectory_cost`：24`?9 ?行／`mppi`：26`?7 ?行／`command`：28`?9 ?行／`budget`：31`?0 ?行。独立人工基线与可选观测 A*，从不接管网络回合 |
| [comparison_experiment.py](comparison_experiment.py) | `execute`：17 行；`main`：62 行 |
| [bio_experiment.py](bio_experiment.py) | `cases`：18 行；`snapshot`：34 行；`execute`：44 行；`main`：99 行 |
| [response_probe.py](../common/go2/response_probe.py) | `response_features`：1`?1 ?行；`probe`：1`?7 ?行；`fit_offset`：9`?6 ?行；`fit_speed_response`：126 行；CLI：17`?6 ?行。冻结身体空场归零、正反向及巡航／转向响应，离线偏置／低速候选，不更新策略 |
| [exploration.py](exploration.py) | `exploration_cases`：`?5 ?行；`mixed_sequence_cases`：11`?6 ?行；`separated_motion_cases`：15`?9 ?行；`progressive_motion_cases`：18`?5 ?行；`turning_cases`：22`?7 ?行；`exploration_summary`：260 行。原有 72 个三类任务、14 个交替开口任务、2`?4 ?个混合任务及四例动静分离诊断；新增八例单项加难与镜像，最多三动态加五静态 |
| [evaluation.py](evaluation.py) | `episode_metrics`：7 行；`motion_metrics`：42 行 |

`BioNavigator` 没有旧规划器兼容壳、人工终点状态、候选动作集合或 PI 积分。动作标签仅供日志使用，不反馈到神经状态。每个回合按所选网络保存 H/P 或方向柱、快／持续群体与门控，同时保存原始读出及实际指令，核对送入底层的指令与网络输出逐值相同。`safe_prefix_object_passages` 要求越过物体平面前没有接触、地图越界或过度倾斜，包络预警不否决通过；它不替代终点到达率。

## 权重与训练

[models/navigation.pt](models/navigation.pt) 现在是本轮选出的 v3 权重，来自 `adaptive_navigation_04`，沿继承链累计 800 次梯度更新、7,878,400 个代理转移，全部属于本轮新训练。训练链为首次训练的第 420 次更新 → 含侧向响应的 120 次继续训练 → 形状／因果观测下的 260 次继续训练。[metadata.json](models/metadata.json) 保存继承链、选择依据和成本。原参考权重保留在既有结果副本及 Git 历史中；默认运行只加载这一份新模型。

选择使用了开发任务结果。后续 v4 表面距离特征和继续训练没有改善整体结果，未替换默认 v3；读取该版本的分支只服务试验重放。当前模型已经按位置和 XY 平移速度训练，不再沿用原模型的终点朝向目标。

普通训练覆盖 0–4 个对象、任意行进方向、不同布局和运动轴，包含空场、近目标起步及目标后薄墙。新增 `--phase turning` 将半批次改为静态交替开口，含两障碍加两面侧墙及障碍间的随机自由起点，余下保留近目标和普通任务。损失包含位置、XY 平移制动、碰撞／边界、峰值风险、动作变化和小权重的全程运动输出代价；无终点朝向、角速度或持续停稳判定。未来障碍状态只用于环境和损失，不能成为网络输入。该训练代码的修正不表示打包的历史 v3 权重已经按新规则训练。

训练代理按 0.1 s 演化；响应拟合包含前进、转向和侧向平移。位置采用 40 ms 延迟近似，速度由位置差分经 120 ms 滤波得到。代理首次观测到达或足迹净空低于 0.05 m 后终止样本；失败样本保留失败时目标距离及剩余时域的距离代价，不能穿过障碍继续获得进展。真实到达、误报和安全失败单列。矩形分离轴净空在代理中保守近似矩形间距离，物理评价继续使用实际多边形和接触，物理回合结束条件不变。默认每 32 个神经步截断反传链，前向神经／身体状态跨窗口保留；梯度异常在优化器更新前报错。代理通过率不能当作 MuJoCo 成功率。

当前默认读取足式 [response.json](models/response.json)，来源与误差见顶部迁移记录，运行不读取其历史数据目录。此前 21,756 样本的轮足响应以及低速候选已移入归档；不能再作为当前默认身体模型：

```bash
python -m channel_competition.bio_training --output channel_competition/results/train_01 --epochs 480 --batch 64
python -m channel_competition.bio_experiment --output channel_competition/results/evaluate_01 --checkpoint channel_competition/results/train_01/controller.pt
```

`--resume` 可继续训练；`--learning-rate` 控制学习率。默认课程进入最长时域时降至原学习率的 0.2 倍；明确指定 `--phase` 时保持给定值。`--upgrade-shapes` 将 v2 的输入扩展为 v3，新增形状权重从零开始，其余权重原样继承。`--response-calibration` 指定响应 JSON，或用 `--calibration-development` 给出一个或多个完整开发目录重新拟合，二者互斥；禁止使用独立验证数据。以上变化都不增加在线人工控制。

`--upgrade-attention` 将 v3 继续训练为 v5 感觉通路，保留原有权重并初始化角点编码及注意力增益；已有 v5 checkpoint 直接 `--resume` 即可。`--phase turning_pair` 使用四分之三镜像双障碍任务、四分之一近目标任务，双障碍又区分从起点出发与在两障碍之间以随机朝向起步，并同时覆盖有／无侧墙。`learning.json` 的 `subtasks` 单列样本数、完成、失败、终点距离及完全越过第一／第二道障碍的比例；中途起步的第一道障碍可能已经在身后，不能把该指标当作新绕行。分类和通过计数只参与记录，不进入神经输入或训练动作。`active_proxy_transitions` 记录真实活跃代理步，原 `proxy_transitions` 保留为名义批次×时域计算量。

## 实验与评价

默认 `--case-set reviewed` 只运行用户查看的两例；另有 `development` 和 `prior-validation`。所有内置条件都已经查看，均标记为复现，不能重复称为新独立验证。`--intervention no_gate` 或 `no_recurrence` 是继承权重的因果干预，不等同于重新训练的替代结构比较。

当前到达条件统一为真实中心进入半径 0.08 m 的终点标记，不要求平移速度或观测确认。0.12 s 速度滤波只保留诊断用途，没有朝向、角速度、置信度、导航阶段或持续停稳门槛。环境依据真实到达结束回合，不接管运动或人为归零。真实首次到达、观测声明和安全完成分开报告；安全完成要求真实到达且全程无实体接触、地图越界或倾斜 >0.35 rad 的事件，5 cm 包络预警不否决成功。失败／不安全回合的安全完成耗时记缺失，不混入快速成功。下列旧实验数值保留当时阈值。

**此前旧权重的目录清理回归：8 项测试通过，2 个物理回合均安全完成。** 这些结果来自当时尚未统一静态检测的感知接口。reviewed_case 在 15.68 s 首次真实到达，16.00 s 观测结束；independent 对应 15.72 s、16.04 s。12 类记录，包括真实／观测位姿、神经指令、障碍状态、速度、到达事件、完整关节状态，与清理前最大差异全部为 0。证据见 [mainline_regression.json](evidence/mainline_regression.json)。

到达是一次事件，不保证后续每一帧都留在目标圆内：reviewed_case 最后一帧真实误差为 5.035 cm，真实速度 0.0289 m/s；其真实到达发生在此前，观测确认有 0.32 s 延迟。该末帧原值保留，没有扩大位置阈值或隐去观测误差。

该次目录整理没有新增梯度更新；两个回合含初始化共 39.04 s 仿真，物理工作进程墙钟合计 8.04 s，货币费用未知。原导航训练三次累计 1,080 次更新，身体策略为外部预训练。历史成本与后续算法训练分开记录；两例回归不证明结构独有优势或广泛安全性。

完整回合、源码快照和录像生成在本地被忽略的 `results/neural_main_cleanup_01`；GitHub 保留可复现代码、模型和轻量回归记录。旧人工控制器源码、测试和说明已删除，历史实验数据留在本地结果目录。

## 第一轮能力探索：已完成

2026-11-15 使用原打包权重完成 **72 个三类场景回合与 10 个补充诊断回合**，均为完整 Go2-W 物理仿真。两个批次的权重副本与打包文件逐字节相同，未新增训练或改动神经动力学。接口变化包括静态对象检测、1.2 s 失联过期、任意对象名称记录和显式起终点；结果描述当前权重在这些新条件下的能力，不归因于双群体结构优劣。

每类 24 个开发任务，包含 3–4 个对象、横向起终点偏移和小范围初始朝向变化。四种布局／运动各六个变体，均可查看和调整。当前场景允许外侧绕行，不把完成“窄通道”命名场景等同于确实穿过窄门。

| 任务族 | 安全完成 | 曾真实点到达 | 实体碰撞 | 60 s 超时 |
| --- | ---: | ---: | ---: | ---: |
| 静态 | 3/24 | 10/24 | 11/24 | 11/24 |
| 动态 | 2/24 | 10/24 | 8/24 | 3/24 |
| 混合 | 5/24 | 11/24 | 9/24 | 6/24 |

主批次共 10/72 安全完成、28 次碰撞、46 次安全违反、6 次跌倒；这些失败项可重叠。任务内相对较好的条件为静态链加迎面运动 4/6、窄门布局 3/6；代表轨迹采用上侧大弧绕行，目前没有证明策略能灵活选择通路或具有相对其他网络的优势。

**已观察到的关键现象：**

- 20 次超时中，18 次曾进入距目标 0.35 m 的邻域；终点附近的平移／转向行为仍是主要问题，没有恢复停稳时长要求。
- 28 次碰撞中，被碰对象在接触前 0.5 s 均持续存在于跟踪缓存。该时段的对象位置估计误差中位数约 0.160 m，不能简单归为漏检，也不能仅凭存在跟踪就认定感知足够准确。后续应联合检查估计偏差与神经反应。
- 一个偏移目标案例持续绕圈，累计转角约 55.5 rad 后仍未到达；H/P 活动随绕圈周期变化，而转向输出长时间接近 1.1 rad/s 上限。这提示检查运动读出饱和与训练分布，尚不能解释为 H 状态一直未释放。当前“1 s 低位移旋转”指标不能完整描述这种边走边绕圈，轨迹及神经日志保留原样。
- 观测宣布完成 46 次，其中 15 次此前未曾满足真实点到达条件；这些回合没有计为安全成功。15 次的末帧中有 10 次位置未达阈值、7 次速度未达阈值，二者可重叠。观测速度滤波、时延与真实瞬时运动仍需分析，不用增加停稳时长或放宽阈值掩盖。
- 发现运动诊断仍默认目标 Y=0，已改为读取场景目标 XY；主批次从保存记录重新计算了运动指标。真实到达、安全判定和物理轨迹没有因此改变，也未重复执行物理回合。

**补充 10 个快速诊断：** 同一环境种子下，5 个无障碍目标偏移、2 个无障碍初始朝向变化及 2／3／4 个静态障碍的数量对照。7 个无障碍任务前 2 s 的平均转向指令均为正；正前方无障碍目标也出现 60 s 超时，最近距离约 6.42 cm。两个静态障碍在 16.42 s 安全完成，添加第三个后在约 11.09 s 接触第三个对象；四对象条件同样接触该对象。它们是发现问题的单种子对照，尚未证明具体门控或耦合机制的因果作用。

上述现象触发了下节的算法修改与重新训练。旧参考权重本身没有被继续修改，其结果仍是这一轮的比较起点。

已执行入口（再次运行请使用新输出目录）：

```bash
python -m channel_competition.bio_experiment --case-set exploration --output channel_competition/results/capability_exploration_01 --workers 4
python -m channel_competition.bio_experiment --cases-file channel_competition/evidence/capability_diagnostics_01_cases.json --output channel_competition/results/capability_diagnostics_01 --workers 4
```

自定义任务文件是 `{seed, spec}` 对象的 JSON 列表，优先于 `--case-set`；`spec` 可含 `start`、`goal`、`limits`、`objects` 及每个运动对象的插值日程。这些字段只进入场景与感知，网络仍只获得原有因果输入。`--limit` 可用于少量探索任务。

轻量记录：[主批次证据](evidence/capability_exploration_01.json)、[诊断证据](evidence/capability_diagnostics_01.json)、[诊断任务](evidence/capability_diagnostics_01_cases.json)。完整记录在被忽略的 `results/capability_exploration_01` 和 `results/capability_diagnostics_01`；包含 CSV、[结果图](results/capability_exploration_01/capability_summary.png)、[代表轨迹](results/capability_exploration_01/representative_paths.png)、自然任务 H/P 活动图，以及[两对象录像](results/capability_diagnostics_01/videos/two_objects.mp4)和[三对象录像](results/capability_diagnostics_01/videos/three_objects.mp4)。这些本地文件不随仓库发布。离线分析脚本保存在主批次输出目录。

本轮相关测试共 13 项通过；82 个物理回合均保持网络指令原值转交、公共规划器调用为零。含初始化合计 2,743.56 s 仿真，物理工作进程墙钟累计约 738.57 s；录像另行离线渲染并记录耗时，不重跑物理。导航梯度更新为零，身体策略复用外部预训练，货币费用未知。

## 多障碍算法修复与新主线权重

2026-11-15 针对两／三障碍路线接近、第三障碍被撞的问题，修改了神经编码、群体响应与释放、训练分布、身体代理和观测时序。原三障碍案例中，第三对象从 3.44 s 已进入网络，11.088 s 发生接触；删除该对象的单步同状态重放会改变动作，说明并非完全忽略输入。该阶段约 86%–92% 的 P 单元处于旧硬截断区，训练又只激活前两个固定比例位置的对象，二者共同构成修改依据，不能据此认定某一个门控参数是唯一原因。

| 相同种子的数量诊断 | 原权重 | 新主线首次真实到达 | 新主线观测结束 | 新主线最小净空 |
| --- | --- | ---: | ---: | ---: |
| 两障碍 | 安全完成，16.42 s 结束 | 13.54 s | 14.50 s | 0.452 m |
| 三障碍 | 接触第三对象 | 14.62 s | 15.18 s | 0.410 m |
| 四障碍 | 接触第三对象 | 14.52 s | 15.66 s | 0.403 m |

新增第三对象后，新路线扩大并延后回到目标方向，三个数量条件均无接触和安全违反。7 个空场方向／目标诊断也全部安全完成。一次真实到达与观测结束仍分开计时，末帧不必再次满足真实速度阈值；没有新增停稳或朝向要求。

**24 个配对开发任务：原模型安全完成 6/24，新模型 19/24；实体碰撞从 4 次降到 2 次。** 该集合包含 10 个空场／数量诊断、每个场景族四种模式各取第一个变体的 12 个任务，以及两个旧 reviewed 任务。在其中 12 个三类代表任务上，安全完成由 2/12 提高到 9/12，新模型没有实体接触。它们是开发侧比较，不能外推为完整 72 任务成绩，也不是独立验证或相同参数／训练预算的结构优势证据。

**保留的失败：** 窄通道、偏移目标、相向横穿三个代表任务有足迹净空／边界违反，相向横穿还出现观测误报。带终点薄墙的两个旧动态任务均失败并有实体接触；这两例没有从 24 个任务中删除。另加的单薄墙目标诊断也失败。外接圆原来确实遮蔽了形状信息，但补充尺寸、修正代理几何或试验表面距离输入都没有完整解决这类任务，仍需研究目标附近的状态更新和几何利用。

本轮实际执行六段训练，合计 **1,620 次新梯度更新、18,240,000 个代理转移、3,347.14 s 训练墙钟**；包含未采用的分支，不能全算作最终模型的继承训练。候选检查及参考复现共 149 个物理回合、4,537.30 s 仿真、1,411.41 s 物理工作进程墙钟；这些墙钟可重叠，不是用户等待时长。身体策略未重训，渲染只重放记录，货币费用未知。

17 项测试通过，覆盖注意力可训练性、对象排列／填充不变性、新对象改变动作、H/P 因果依赖、XY 速度和薄墙几何。人工刺激的长期保持／释放测试针对 v1 参考回路；它不证明新版软率动力学具有同样的持久吸引子，也不证明训练后策略已按预想分工使用 H/P。新版在真实任务中的保持时长与释放作用仍需针对性证据。

完整设置、所有候选结果和失败见 [算法改进记录](evidence/adaptive_navigation_01.json)，复现任务见 [24 个开发任务](evidence/adaptive_navigation_01_cases.json)：

```bash
python -m channel_competition.bio_experiment --cases-file channel_competition/evidence/adaptive_navigation_01_cases.json --output channel_competition/results/adaptive_reproduce --workers 4
```

本地成果：[两／三障碍路线对照](results/adaptive_diagnostics_04_final/paired_routes.png)、[两障碍视频](results/adaptive_diagnostics_04_final/videos/two_objects.mp4)、[三障碍视频](results/adaptive_diagnostics_04_final/videos/three_objects.mp4)。录像来自最终选中模型的实际完整关节记录。当前首要后续问题是带目标附近几何的连续决策与越界，之后再以统一训练接入 GRU／MLP；不以强行证明某个既定机制为前提。

## 连续换向场景加难

2026-11-15 按用户要求，保持当前 v3 权重不变，先把静态布局改成更能暴露连续决策问题的难度阶梯。前三障碍系列固定 X 间距 2.5 m、目标 X=10 m；Y 全长从 0.56 m 增至 1.70、2.60、3.10 m，配套调整横向位置。后两档障碍交替接到场地上／下边界，安全路线必须交替通过；另加四／六障碍序列和实体侧墙诊断。每种布局各做上下镜像，共 14 回合。

四／六障碍的路程同时增至 12.5／17.5 m，因此它们是能力探索，不是仅改变数量的严格消融。十个交替开口／侧墙任务均有几何可行路线：用包围机器人足迹的圆检查一条折线路径，最小净空约 0.431 m，路径仅用于离线可行性检查，未送入网络。任务边界通常只有评价作用；`walled_3` 额外加入两面可碰撞实体侧墙。

| 条件 | 回合 | 安全完成 | 观察到的行为 |
| --- | ---: | ---: | --- |
| 原尺寸三障碍参照 | 2 | 2 | 镜像后仍从正 Y 一侧绕行 |
| Y 全长 1.70 m，三障碍 | 2 | 1 | 绕行弧线进一步扩大，一例足迹越界 |
| 交替开口，三／四／六障碍 | 8 | 0 | 全部越界，所有障碍 X 截面的首次通过位置仍在正 Y 一侧 |
| 三障碍加两面实体侧墙 | 2 | 0 | 约 4.49／4.71 s 首次接触上侧墙，随后跌倒；尚未通过第一道障碍 |

**新场景揭示的是同侧绕行策略的局限，而不是已经完成连续换向后只有少量抖动。** 三障碍下侧起始案例中，第二道障碍从 0.74 s 已进入网络，4.92 s 发生边界净空违反。所有 14 回合最多同时选入 3 个对象，因此本批失败不能解释为四个输入槽被占满。强制换向任务的障碍尺寸、布局及部分路程超出当前常规小障碍训练分布，这也是后续训练必须处理的条件。

侧墙案例进一步区分了两类问题：下侧起始案例在 1.84 s 已输入上侧墙，注意力峰值超过 0.99，但接触前仍持续大幅前进；镜像案例的上侧墙始终未进入输入。当前检测按中心距离及中心射线判断可见性，对长墙会漏掉中心被遮挡、近处表面仍可见的情况。两者不能混写成单纯感知失败，也没有足够证据把神经失败锁定为 H/P 释放过慢。

下一轮优先让训练分布包含必须交替通过的几何条件，研究形状、边界与神经动作读出的结合，同时修复长对象表面可见性。保持网络完整动作权限，不加入人工路线、动作屏蔽或外部接管。先用这些开发任务观察修改是否改变路线选择，再决定需要哪些机制分析。

```bash
python -m channel_competition.bio_experiment --case-set turning --output channel_competition/results/turning_reproduce --workers 4
```

固定设置见 [14 个任务](evidence/continuous_turning_01_cases.json)，完整描述见 [结果与输入时序](evidence/continuous_turning_01.json)。本地成果：[14 条路线](results/continuous_turning_01/routes.png)、[加长三障碍视频](results/continuous_turning_01/videos/elongated_three.mp4)、[交替三障碍视频](results/continuous_turning_01/videos/alternating_three.mp4)、[交替六障碍视频](results/continuous_turning_01/videos/alternating_six.mp4)、[实体侧墙失败视频](results/continuous_turning_01/videos/walled_three.mp4)。录像蓝框表示任务范围，画面仅重放已记录状态。

本轮导航梯度更新为零，14 个物理回合含初始化共 436.14 s 仿真、94.28 s 工作进程墙钟。3 项相关场景测试通过；全部回合神经指令原值传递，公共规划器调用为零。到达与安全标准未改，失败完整保留，录像渲染成本另计。本节为开发发现，不是独立论文验证。

## 长墙与连续换向问题定位

2026-11-16 按“先定位，再修改”的要求，分别复现了输入错误、训练代理漏洞和数值故障，没有先修改 H/P 门控公式。

| 已复现问题 | 具体证据 | 代码修正 |
| --- | --- | --- |
| 只按中心判断检测范围／遮挡 | 长墙中心超出 5 m 或中心射线被第一道障碍遮挡时，近处可见墙面也不产生检测 | 在矩形四角和各面的最近投影点检查距离与遮挡；代理训练同步采用表面采样 |
| 全特征截断损坏长墙形状 | 侧墙实际半长 6 m、外接半径约 6.002 m，输入均被压成 4 | 米制半尺寸和几何范围不再套用通用截断；v3 参数量及权重形状不变 |
| 训练代理允许安全失败后的目标收益 | 固定前进探针穿过 X=1.2 m 的墙后，到 X=3 m 目标约 1 mm；修复后在墙前失败，剩余目标距离 2.475 m | 首次安全失败终止代理样本，保留失败距离及剩余距离代价；不改变在线动作或物理评价 |
| 长时域反传梯度失稳 | 保存的有限权重上，同一数据的 320 步反传出现非有限梯度；此前范数约为 10²⁶–10³¹ | 默认 32 步截断反传，保留前向状态；同一数据、相同前向损失下，梯度范数约 58.51，且更新前检查非有限梯度 |

形状截断只影响超过阈值的长对象，例如实体侧墙；原交替横杆的半尺寸没有超过 4，不能用它解释全部失败。表面采样仍是解析检测近似：只要任一采样点可见，就交付带噪声中心与精确尺寸，不等于真实相机能恢复部分遮挡物体的完整形状。

另外修正了两个训练设计问题。原目标中，同为 0.3 m 的侵入量，障碍损失约 30.29、单侧边界损失约 1.33，尚未计入只作用于障碍的峰值项；现在两类净空使用同一 0.25 m 软裕量、最坏方向归约及相同权重，峰值项覆盖二者。新增布局让障碍交替接至上／下边界，并包含自由中途起点，帮助学习后续遭遇；没有提供人工路线或动作标签。默认反传窗口为 3.2 s 的训练信用分配范围，不是神经记忆保持时长。

**仅修复输入、保持权重不变的八例复现仍为 2/8 安全。** 两例小障碍继续完成，交替开口仍越界，实体侧墙仍碰撞。侧墙均从 0.14 s 进入输入，首次接触由约 4.49／4.71 s 推迟至 13.40／13.32 s，但都未通过第一道障碍。因此输入错误已修复不等于导航策略已修复，剩余行为需要依据修正后的训练和物理结果判断。

训练过程中保留两次未采用的尝试：第一段在保存 130 次更新后因发现穿墙收益而中止；第二段在第 60 次更新记录到非有限值，最后有限 checkpoint 为第 50 次更新。两者没有替换默认模型，成本与失败均单列记录。后续候选从原默认权重重新开始，避免继承这些失败尝试。

```bash
python -m channel_competition.bio_training --output channel_competition/results/turning_train_reproduce --resume channel_competition/models/navigation.pt --phase turning --epochs 120 --batch 32 --steps 320 --learning-rate 0.0006 --gradient-window 32 --seed 71621
```

**修复后完成的 120 次更新候选未被采用。** 在同一批八例物理任务中，安全完成仍为 2/8，发生实体碰撞的回合从 2 例增加到 6 例；默认 `models/navigation.pt` 继续使用此前的 adaptive_navigation_04 权重。带侧墙、首个开口在上侧的案例能在边界内通过第一道障碍，但约 8.27 s 接触第二道障碍后跌倒；其镜像仍在第一道障碍失败。六障碍对应案例也在第二道障碍碰撞。这说明行为发生变化，但没有形成可靠的连续换向，不能把有限梯度或代理通过率当作导航改善。

| 相同八例开发任务 | 安全完成 | 实体碰撞回合 | 安全违反回合 |
| --- | ---: | ---: | ---: |
| 修复前输入、原默认权重 | 2/8 | 2/8 | 6/8 |
| 修复后输入、原默认权重 | 2/8 | 2/8 | 6/8 |
| 修复后输入、120 次更新候选 | 2/8 | 6/8 | 6/8 |

本轮神经／训练与感知相关的 **19 项测试通过**，包含可见墙面、形状尺度、安全失败后的进展收益、边界损失一致性、训练／物理可见性和反传窗口不改变前向状态。完成的候选训练耗时 506.10 s，名义代理计算量为 1,228,800 个步槽；该计数包含终止后冻结状态的计算，不是实际有效交互数，后者未记录。两个物理复现批次分别含初始化共 293.94／131.20 s 仿真，工作进程墙钟合计 69.51／37.93 s；两段新录像渲染另计约 14.07 s。被中止／失败的训练不合并为成功候选的成本，货币费用未知。

证据与逐例结果见 [turning_bugfix_01.json](evidence/turning_bugfix_01.json)，固定任务见 [turning_bugfix_01_cases.json](evidence/turning_bugfix_01_cases.json)。本地可查看 [输入错误示意](results/turning_bugfix_01/input_defects.png)、[修复前后路线对比](results/turning_bugfix_01/comparison.png)、[侧墙候选失败录像](results/turning_bugfix_01/videos/walled_three_candidate.mp4)及[六障碍候选失败录像](results/turning_bugfix_01/videos/six_obstacles_candidate.mp4)。这些均为已查看的开发诊断，原始输出不打包。

下一步沿实际失败时段检查“几何输入 → 对象注意力／感觉驱动 → H/P 状态 → 运动读出”：第二道障碍进入输入后，是新证据没有进入群体、旧状态未被改写，还是群体已改变但读出仍保持原转向。先用现有日志缩小范围，再选择编码、耦合／门控或读出中的具体修改；当前证据不足以认定 H/P 释放是唯一原因，不因一次训练可以稳定运行就继续扩大训练规模。

## 连续换向决策链诊断

2026-11-16 继续定位，保持运行代码与两套权重不变。重放候选的侧墙两种镜像、六障碍下侧起始案例，以及默认权重的侧墙下侧起始案例；四条记录的神经指令均逐值重现，最大差异为 0。以下干预使用记录中的输入，包括原来的上一动作特征，不随反事实输出更新身体或观测，因此只解释网络响应，不是新的导航成功结果。

**第二道障碍被看到且影响动作，当前困难在学出的感觉—动作映射。** 候选侧墙案例在 2.04 s 时，第二道障碍获得第二个注意力头约 94% 的权重；6.04 s 仍约 73%。6.04–7.94 s，侧墙和六障碍案例的平均前进指令分别为 0.746／0.704 m/s，平均转向仅 −0.083／−0.008 rad/s，转向标准差为 0.344／0.513 rad/s。两者在需要向下一个下侧开口转向时持续前进并左右摆动。

| 相同记录输入下的离线干预，6.04–7.94 s | 侧墙案例平均转向 rad/s | 六障碍案例平均转向 rad/s |
| --- | ---: | ---: |
| 原候选 | −0.083 | −0.008 |
| 移除第二道障碍输入 | −1.075 | −1.084 |
| 仅清空 H 的活动及突触状态一次 | +0.073 | +0.042 |
| 持续强制打开释放门 | +0.980 | +0.717 |

正值为左转。移除第二道障碍改变了指令，说明它没有被网络完全忽略；这不表示删除感知能够安全导航。清空 H 或打开释放门没有产生持续右转，不能将当前失败解释成单一的 H 记忆不肯释放。默认权重的同类侧墙片段另有输出饱和：6.04 s 转向 logit 约 5.80，指令约 +1.10 rad/s；清空 H 对这段饱和输出也几乎无影响。

**已定位的高敏感位置是对象注意力汇聚。** 在候选侧墙的 6.04 s 状态，仅将第二道障碍的机器人坐标横向观测减／加 5 cm，转向从 −0.497 变为 +0.330 rad/s。保持该状态的注意力权重不变、仍允许对象特征变化，输出改为 −0.228／−0.014 rad/s，不再翻向。局部导数总计约 9.224 rad/s/m，其中注意力重分配贡献 7.064、对象特征变化贡献 2.159；约 77% 是该状态的局部敏感度分解，不能解释成 77% 的导航失败归因。代码入口为 [bio_navigation.py](bio_navigation.py) 的对象编码 119 行、查询 163 行、汇聚 170 行及读出 220 行。

这不是尺寸完全没进入网络：同一状态下改变矩形半宽及相应半径，会明显改变注意力和转向，但增加长度没有产生正确的下侧通路选择。6–8 s 的读出探针中，固定 H 活动、保留记录的 P 活动，原始转向请求平均变化仅 0.026／0.072 rad/s；固定 P 后则变化 0.443／1.027 rad/s。两例短时转向波动主要由 P 的变化传到读出。这个读出替换保留了原轨迹中 H 对 P 的作用，不证明 H 无用，也不等于重训后的单群体比较。

**困难子任务在训练代理中也没有学会。** 用新开发种子 71691 抽取同一批 128 个 `turning` 世界，冻结默认权重与 120 次更新候选，各运行 320 步代理；没有梯度更新：

| 代理子任务 | 默认权重完成 | 120 次更新候选完成 |
| --- | ---: | ---: |
| 近目标起步 | 30/32 | 27/32 |
| 交替开口，含中途起点／侧墙 | 4/64 | 1/64 |
| 普通布局 | 21/32 | 18/32 |

这是一个开发批次，不是物理成功率估计。总体代理通过率会混入容易任务，不能代表连续绕障已经学会。另一个局部损失探针表明：在候选侧墙的 6.06 s 物理位姿，第二道障碍足迹净空约 1.289 m，最坏对象风险仍由第一道障碍决定；第二道矩形正面的局部净空对 Y 的导数为 0，单步加权物体／边界风险仅约 0.000106。这个局部信号没有明确提示提前转向下侧开口，但整段轨迹仍可能有其他有效梯度，不能从单点断言目标函数完全不可学习。对应入口为 [bio_training.py](bio_training.py) 的 `sample_world`：25 行、`clearance`：156 行、`safety_risk`：224 行及 `rollout`：230 行。

下一轮算法修改优先顺序：先把交替通过的训练完成和失败按子任务单列，单独观察镜像双障碍的学习；再测试注意力查询尺度／温度约束，降低小观测变化在感觉通路中的放大，并用可学习的矩形表面或端点表示检查通路选择。保持 H/P 的可学习更新权限，不把诊断中的固定注意力直接变成永久规则。降低摆动和选对通路必须分别检查；本轮没有证据支持优先进一步加大释放门，也没有证明只调注意力温度就能解决物理导航。

完整数值见 [turning_decision_diagnosis_01.json](evidence/turning_decision_diagnosis_01.json)，本地查看[诊断图](results/turning_decision_diagnosis_01/diagnosis.png)。本轮新增训练与物理回合均为零，代理诊断为 256 个样本、81,920 个名义计算步槽，代理运行墙钟约 8.41 s；离线网络探针总耗时及货币费用未计量。运行代码未改变，因此不重复整套回归；验证依据是记录重放一致性和针对性的输入／状态干预。

## 感觉通路修改与专项训练

2026-11-16 按“推进下一步修改”实现 v5 候选，**本轮代码修改已完成，但连续换向未修复，候选没有替换默认权重。** 改动集中于神经感觉通路：H/P 相关查询的平滑尺度约束、每头可学习增益和矩形四角共享编码。H/P、释放门、运动细胞继续拥有完整动作权限；没有新增人工路线、输出滤波或终点接管。新增的 `turning_pair` 和子任务指标用于观察网络是否真正学会第二次通过，损失仍沿用上一轮。

初始化继承上一轮 `turning_training_03` 的 v3 候选（累计 920 次更新），用于衔接已定位的失败状态；它不是默认的 800 次更新权重。角点残差末层从零开始，因此零更新阶段的行为变化来自查询尺度调整。旧侧墙失败状态的单步探针中，同样 −5／0／+5 cm 横向扰动，旧输出为 −0.497／−0.123／+0.330 rad/s，新输出为 −0.694／−0.653／−0.583 rad/s；中心局部导数从 9.224 降至 1.055 rad/s/m。这是固定旧状态的局部检查，**不是整段轨迹更平滑的证据**。

随后训练 120 次，种子 71631、批次 32、320 步时域、学习率 0.0006、反传窗口 32 步，使用最后一次更新权重。窗口 32／64 的准备探针前向损失相同，梯度范数分别约 9.15／3068.07，因此保留 32 步；实际训练的裁剪前范数范围约 1.22–1580.67，均有限并按范数 5 裁剪，不能描述为全程小梯度。

相同八个开发任务的物理结果如下；两组 v5 是本轮新增，v3 复用上一轮记录：

| 权重 | 安全到达 | 实体碰撞 | 净空／边界等安全违反 | 跌倒 |
| --- | ---: | ---: | ---: | ---: |
| 继承的 v3 候选 | 2/8 | 6/8 | 6/8 | 6/8 |
| v5，零新增更新 | 0/8 | 6/8 | 6/8 | 6/8 |
| v5，新增 120 次更新 | 0/8 | 1/8 | 5/8 | 0/8 |

训练后的八例全部运行到 60 s 超时。侧墙下侧起始案例在 39.24 s 才完全越过第一道障碍，未过第二道；镜像未过第一道。两例低位移转向分别持续 26.56／25.06 s，20–60 s 的转向指令标准差仍为 0.337／0.271 rad/s，不能把接触减少写成平稳通过。小障碍两例仍可经过全部障碍，但最终位置误差约 0.18／0.19 m，未满足原有点到达条件。观察到的是停滞、摆动及目标接近能力退化。

冻结三组权重，用同一批 128 个 `turning_pair` 世界（世界种子 71641、感知噪声种子 71642）检查学习情况；没有新增梯度：

| 代理子任务 | 继承 v3 | 零更新 v5 | 训练后 v5 |
| --- | ---: | ---: | ---: |
| 近目标安全完成 | 29/32 | 29/32 | 21/32 |
| 从起点连续通过并完成 | 0/48 | 0/48 | 0/48 |
| 从两障碍之间起步并完成 | 2/48 | 0/48 | 0/48 |
| 起点任务完全过第一道，仅作过程指标 | 22/48 | 24/48 | 11/48 |
| 起点任务完全过第二道，仅作过程指标 | 0/48 | 0/48 | 0/48 |

另一个相同 `turning` 世界批次中，普通任务安全完成从继承权重的 18/32 降为零更新的 9/32、训练后的 8/32。该批次复用世界种子 71691，但噪声种子改为 71642；与上一节旧诊断数字不应直接混为同一次试验。训练末 20 批的整段双障碍完成率仍为 0，第二道通过率也为 0；容易任务的成功再次说明总体指标会掩盖困难任务。

本轮新增 120 次梯度更新、1,228,800 个名义代理步槽，真实活跃步 756,712，训练墙钟 624.03 s。准备梯度探针共 64 个代理样本、20,480 步槽；冻结评估共 768 个代理样本、245,760 步槽、111,979 活跃步，墙钟 14.02 s。新增 16 个物理回合共 740.78 s 仿真时间，工作进程墙钟合计 169.87 s；复用的旧八例不计入新物理成本。渲染一条已记录轨迹耗时 22.91 s，不重跑物理；货币费用未知。17 项神经测试通过，其中新增 3 项覆盖角点几何／排列、有界查询及其梯度、配对布局和完整训练梯度路径。默认模型、身体策略及到达判定未改变。

**下一步转向学习机制。** 现有几何输入和局部敏感度修正没有教会正确通路；专项训练主要减缓前进、降低接触，仍落入停滞与反复转向。优先用单障碍到双障碍的可调难度和自由起点，研究让短期绕远动作从后续通过获得学习信号的训练探索／回报设计，同时保留普通导航与近目标训练以检查退化。先在代理里看到真实的连续通过，再进行同批物理复测；这个方向是待验证的修改假设，不继续凭经验增大 H 释放或扩大相同失败训练。

完整记录见 [attention_revision_01.json](evidence/attention_revision_01.json)。本地可查看[三组轨迹](results/attention_revision_01/physical_paths.png)、[分任务学习曲线](results/attention_revision_01/learning.png)及[训练后侧墙失败录像](results/attention_revision_trained_check/videos/walled_lower.mp4)。候选权重和原始记录留在忽略的结果目录，不成为默认运行依赖。下面可从仓库自带的 v3 权重启动同一结构／任务配置；其初始权重不同于本次诊断候选，因此不宣称逐值复现上述结果：

```bash
python -m channel_competition.bio_training --output channel_competition/results/sensory_trial_01 --resume channel_competition/models/navigation.pt --upgrade-attention --phase turning_pair --epochs 120 --batch 32 --steps 320 --learning-rate 0.0006 --gradient-window 32 --seed 71631
python -m channel_competition.bio_experiment --output channel_competition/results/sensory_trial_01_check --checkpoint channel_competition/results/sensory_trial_01/controller.pt --cases-file channel_competition/evidence/turning_bugfix_01_cases.json --workers 2
```

## 连续换向的学习与动力学机制

2026-11-16 按“继续探索机制原因”完成针对性离线诊断。对象为最新 v5 两个侧墙失败回合、上一轮 v3 候选与默认 v3 的对应失败记录；四条神经重放的最大指令差均为 0。**本轮没有修改运行算法或权重，没有新增训练和物理回合。** 下面把已直接测到的机制与后续修改假设分开。

**现有目标有障碍前的局部停滞解。** 将机器人朝向固定为 0，只检查当前训练损失在静止状态下的位置／安全项：距离项系数合计 2.35，保留精度项、物体／边界风险和峰值风险，速度及动作变化项为零。在实际侧墙任务的两道障碍之间，从 `(3.5, 0.8)` 出发，得到局部低点约 `(3.970, 0)`；该点距目标 6.030 m、最小足迹净空 0.340 m，位置梯度接近零，二维 Hessian 特征值约 0.390 和 36.681，均为正。向下侧开口偏离 0.3 m 时，限制后的代价由 15.297 升到 15.315。

这说明当前距离与安全代价可以让“停在障碍前”成为局部最优，绕到开口需要先接受局部代价上升。此探针优化的只是两个诊断坐标，不训练网络、不生成控制路线。它是固定朝向／静止子空间中的证据，不等于证明整个轨迹目标或全部网络参数空间只有这一类解。相关实现：`bio_training.py` 的损失权重在 22 行，`safety_risk` 在 224 行，`rollout` 在 230 行。

**终点项的长期学习信号被截断。** 从已用开发世界种子 71641 中取四个完整起点双障碍样本，以相同权重和无噪声运行 320 步，仅为求导诊断打开已有的终点距离损失项。窗口 32 时，终点距离对第 1–288 步动作的梯度全部为零，只对第 289–320 步非零；关闭截断后，前 288 步重新得到非零梯度。两次前向终点距离均为 5.992899 m，安全失败比例均为 1/4，改变的是导数链，轨迹没有改变。

前向 H/P 状态仍持续，早期动作也仍有局部距离和安全项的梯度，共享参数会在各步得到更新。因此这不是“网络只能记住 3.2 秒”或“早期动作完全无法学习”。具体问题是，早期转向的代价容易在当前窗口出现，后续通过带来的终点收益却无法沿该轨迹传回。此处测的是动作梯度，不能据此宣称 320 步参数梯度已经稳定或直接恢复全时域训练。截断入口在 `bio_training.py:250`，逐步距离项在 314 行，终点项在 342 行。

**最新候选的持续摆动主要由变化的感觉输入激发，经 P 传到动作读出。** 在 6.04／30.04 s 的两组 v5 状态固定输入后，神经状态和动作收敛；保留上一指令、拟合速度反馈，以及固定 XY 后的朝向反馈，仍然收敛，最后 100 步的转向标准差约为数值误差量级。它不支持这些状态下存在持续自发的 H/P 振荡，但不代表实际移动闭环在所有状态都稳定。

固定世界几何和 XY、保留代理朝向反馈，在 30.04 s 的两个状态加入当前训练已使用的噪声，得到：

| 合成探针条件 | 下侧起始片段转向标准差 | 上侧起始片段转向标准差 |
| --- | ---: | ---: |
| 无新增噪声 | < 0.000001 rad/s | < 0.000001 rad/s |
| 对象位置噪声，标准差 0.025 m | 0.166 rad/s | 0.136 rad/s |
| 航向噪声，标准差 0.012 rad | 0.164 rad/s | 0.062 rad/s |
| 两者同时加入 | 0.233 rad/s | 0.155 rad/s |

这些噪声幅度来自现有训练代码，不是对录像传感误差的新拟合。该实验说明小幅感觉变化足以激发明显转向波动，不能把实际回合的所有摆动都归因于传感噪声。固定实际记录中的障碍几何，也会明显减小部分片段的波动，但常把输出固定成错误的左转；降低波动和选对通路仍是两个问题。

对实际 30–34 s 记录仅替换读出层的群体输入，分别把 H 或 P 固定为该段均值：

| 原始转向请求标准差 | 下侧起始 | 上侧起始 |
| --- | ---: | ---: |
| 原始 H/P 活动 | 0.488 | 0.404 |
| 固定 H，保留原 P | 0.457 | 0.387 |
| 固定 P，保留原 H | 0.061 | 0.048 |

单位为 rad/s，表中是运动细胞滤波前的请求。P 的短时变化在这两段读出中占主要作用；所用 P 仍包含原回路中 H 的影响，不能推断 H 无用或单群体重训会等效。单次清空 H 没有消除摆动；在记录输入上切断递归后，两例输出反而接近持续 +1 rad/s 左转。当前数据不支持将失败简单解释为 H 一直保存了错误方向。相关入口为 `bio_navigation.py` 的释放门 183 行、P 驱动 192 行及群体读出 220 行。

**另有训练与物理输入不一致，但目前不是主要归因。** 代理的航向不确定度固定为 0.03；物理失败回合中，航向修正没有被接受，不确定度可升至约 1.205。把记录输入的该项恢复为 0.03 后，30–34 s 的实际指令转向标准差仅由 0.350／0.325 变为 0.332／0.313，摆动仍在。静态物体速度估计置零也没有一致消除摆动。这些是离线输入干预，不将真值或未来信息接入在线控制。

目前更有依据的机制链是：**局部距离／风险目标与受限的长期学习信号，容易学出障碍前的停滞；变化的几何观测经当前 P→运动读出的高敏感通路，持续扰动动作；H/P 尚未表现出可靠的连续通路选择。** 最后一项是任务层面的判断，尚不能宣布哪一种新结构必然解决问题。

下一轮优先检验两项算法改动：训练侧加入面向后续通过收益的价值学习和有时间连续性的神经探索，保留有限反传窗口，可从单次绕行逐步扩展到双障碍，同时保留普通导航和近目标任务；网络侧再检验 P→H／运动读出的可学习证据积累或更新门，使小幅波动与持续新证据得到不同处理。训练用价值头不提供在线人工动作，所有导航动作仍由双群体网络产生。航向不确定度分布也应覆盖物理范围。上述均为下一步待实现／待检验方案，本轮没有新增价值头、强化学习训练或门控结构。

完整数值见 [turning_mechanism_02.json](evidence/turning_mechanism_02.json)，本地查看[机制诊断图](results/turning_mechanism_02/mechanisms.png)。图中的深灰为实体障碍，浅灰为固定朝向下净空不足 0.05 m 的机器人中心位置。导数探针共八个代理样本、2,560 个名义步槽；各诊断脚本实测运行墙钟合计 55.57 s，不含编写及制图，费用未知。没有运行代码变化，因此不重复整套回归；验证依据为精确神经重放、观测重构误差至多约 0.00000024，以及有明确边界的输入、状态、读出和导数干预。

## 论文研究计划

2026-11-15 按用户对上一版过度保守策略的评价修订。研究遵循：**先发现优势，再解释优势，允许方法继续演化，明确方向后才开展论文级验证。** 第一轮能力探索与后续算法／训练试验已执行，结果见上节；统一 GRU／MLP 比较和阶段三正式验证尚未执行，以下为持续使用的分阶段安排。

### 开放的研究方向

总体方向是研究 hΔK/PFG 启发的可学习双群体网络如何支持连续避障与部分观测导航。现在不冻结主要论文主张，也不将现有结构视为最终方法。以下现象均值得探索，不预先划分主次：

| 可能的优势 | 初期关注的现象 |
| --- | --- |
| 混合障碍下更可靠 | 静态约束与动态运动并存时的安全成功率和失败类型 |
| 更高样本效率 | 较少训练样本能否学会连续绕障，学习曲线如何变化 |
| 短暂失联后的行为延续 | 遮挡或检测中断后能否继续有效动作并完成任务 |
| 未见运动方式泛化 | 对新运动模式、相遇时机和布局的表现 |
| 决策连续性与适时更新 | 反复换向、等待、保持旧选择和恢复推进的实际行为 |

“安全率相近时减少无效反转且更新及时”保留为候选假设，不是进入下一步的门槛。若样本效率、特定动态环境成功率或泛化更突出，可以据此重写贡献并安排验证。不要求每项指标都第一。

### 阶段一：能力探索，首轮已完成

保持现有参考权重不变，只修复开展实验必需的感知和场景接口。先利用当前 4 槽输入测试 3–4 个对象，不把这一容量当作以后设计的上限。直接开展静态、动态、混合三类场景，每类先约 20–30 个开发任务；可随发现改变布局、运动、数量、遮挡和相遇时机，无需先冻结整套场景。

- 静态：交错障碍、连续不同方向绕行、窄通路与多个可选通路。
- 动态：横穿、迎面、交叉运动、暂停后再次启动。
- 混合：静态通道内横穿、遮挡后出现、通路临时封闭后重开。

接口工作优先解决静态障碍进入可感知输入、固定对象名称阻碍新增场景、失联缓存占用槽位等实际问题。按当前任务需要修改，能够开展的任务先运行，不等待通用场景平台或全部分析工具完成。接口变化及其对输入的影响如实记录。

这一阶段重点交付“能力与失败分布”：哪些环境表现突出，哪些条件反复失败，以及失败更可能来自感知、训练分布、神经决策还是身体执行。原因尚未分清时保留待查判断，用少量针对性试验区分，不急着给机制定论。

已有指标、轨迹、录像和 H/P／门控日志足以启动观察。先看安全完成、耗时／路长、停滞、反复换向、遮挡前后和连续障碍之间的动作。开发案例可以反复查看和调整；当前权重的探索不等待新损失、GRU／MLP 完整训练、等效界限或精细干预工具。第一轮交付可包含下一轮最值得做的两三个试验建议，不要求同时完成基线表和因果机制图。

### 阶段二：优势发现与网络改进

根据第一阶段结果建立统一训练设置，比较当前双群体结构、GRU 和 MLP，优先做 3 个训练种子；同时观察安全率、完成效率、学习曲线和决策连续性。比较时共享因果观测、任务、身体执行、动作范围和评价口径，并采用可比模型／训练预算及合理调参机会。

保留用现有模型、继续训练或小规模原型快速探路的权利，不必等三种方法全部训练完成才分析现象。探索性比较说明权重和训练差异；支持正式结构优劣的比较再统一训练，不能混写。若 GRU 明显更好，优先定位感知、训练难度、状态利用和结构限制，而非立即追加大规模基准测试。

先观察自然任务中是否存在稳定的行为和内部状态差异；一旦发现有价值的现象，及时设计针对性机制实验。依据现象只选最有区分度的两三个试验，不预排全套重训消融。例如，若观察到 H 状态持续而旧动作无法更新，可先分别改变抑制门或耦合动态，看是否改善该现象；这只是发现后的可选路径，并非预设故障结论。

允许继续改进抑制门、递归耦合、多时间尺度，以及与实际失败有关的编码、训练目标和分布。每次改进记录针对的现象、变化及结果，保留可比较的参考版本。**首轮保留权重用于看清当前能力，不意味着冻结网络结构；研究目的包含发现更好的网络设计。** 所有版本继续由神经网络直接决定导航动作。

跟踪记忆、上一动作、运动细胞时间常数和动作变化损失都是解释候选。初期记录并注意这些因素即可；只有相关结果提示混杂时，才追加对应的跟踪或平滑对照。相同物理快照、神经状态干预和匹配干预幅度也按具体疑问使用，不是自然任务观察的前置条件。

### 阶段三：论文级验证

当优势及改进方向较明确后，再确定论文主张、最终方法、主要指标和正式协议，并用未参与开发的任务验证。正式验证需要的严格程度由主张决定，不把全部统计与消融方法作为必做清单。

- 选择能解释实际优势的关键重训消融，例如固定门、相同时间尺度或单群体；普通双时间尺度、有限历史、跟踪记忆和输出平滑对照按剩余疑问扩展。
- 补充一个调好的 MPC／MPPI、未见布局和运动模式、多训练种子结果及与核心现象对应的实机实验。预测控制器在独立比较回合运行，不接管神经网络；实机执行仍需明确授权。
- 若结论涉及相近安全率、更新延迟或计算优势，再补相应等效判断、失败／删失处理、计时与配对分析。样本规模依据开发侧波动和研究问题确定；不以每类 100 个任务或 5 个种子作为探索启动门槛。
- 正式结果区分成功率与条件效率，按任务和训练种子报告不确定性，不把同回合控制步当独立样本。正式测试后若继续改方法或主张，回到开发阶段并为下一次正式验证保留新条件。

探索中根据结果改变主张是允许的研究过程；论文应交代发现与验证的边界。当前内置任务和已看录像属于复现／开发，不因重新命名而变为独立验证。

### 已知限制按需要处理

| 已知情况 | 何时处理 |
| --- | --- |
| 训练已扩展为 0–4 对象和多方向，但目标附近薄墙仍失败 | 依据具体失败调整几何利用、训练分布或神经更新，不用人工终点接管补偿 |
| `rollout` 已采用表面采样与矩形遮挡，但仍是简化检测／跟踪近似 | 根据具体失联／再出现失败检查代理与物理输入差异，不冒称真实相机感知 |
| 新权重按点到达训练，但身体侧向响应、传感延迟仍为近似 | 继续区分观测误报、身体误差与神经策略；不更改评价阈值掩盖问题 |
| 跟踪、上一动作、运动输出层本身含历史信息 | 初期共用接口并如实描述；有相关现象时再做针对性归因对照 |
| 路径效率不是标准 SPL，当前延迟不是单次神经前向耗时 | 初期保持指标命名准确；要主张路径或计算优势时补所需测量 |

当前 `SplitNavigationNetwork.step` 采用固定环核、共享的可学习递归增益、可学习释放门及部分时间常数，这些不是最终结构限制。新版门值增大同时增强 H 抑制、减弱旧 H→P 反馈和加快 P→H 痕迹衰减；`no_gate` 将这些门控效应置零，不等同于固定门重训。当前 197 个动态标量、跟踪历史及输出时间常数如实计入，不由命名假定 H/P 已形成特定功能或持久吸引子。

### 全程保留的基本记录

沿用一次点到达：位置误差 < 0.05 m 且 XY 平移速度 < 0.04 m/s；无持续停稳要求。真实到达、观测声明、安全完成及碰撞／净空／超时等分别记录；探索中允许改任务，不隐去失败或把未测结论写成事实。转向正负号变化和等待只是行为描述，要结合绕行路径、动态障碍和可行通过时机解释。

文献作为设计参考，按当前问题取用：[hΔK/PFG 原研究](https://www.nature.com/articles/s41586-026-11144-9)、[环吸引子导航研究](https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2023.1211570/full)、[GRU](https://aclanthology.org/D14-1179/)、[iPlanner](https://arxiv.org/html/2302.11434v3)、[ViPlanner](https://arxiv.org/html/2310.00982v2)、[NavRL](https://arxiv.org/html/2409.15634v2)、[NavOL](https://arxiv.org/html/2605.11762v1)。它们不构成探索前必须完成的实验清单。

后续依据本轮现象推进共同训练设置、基础目标跟踪与连续多障碍响应改进，保留继续调整开发任务的空间。工程修改只服务当前实验和方法改进，不先建设通用平台，不以工具完整性代替研究进展。
