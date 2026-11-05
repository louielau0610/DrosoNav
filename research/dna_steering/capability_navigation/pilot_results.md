# 已执行预实验：冻结控制器的运动响应

2026-11-05。结论：当前接口可减速和转向，但零速度目标未建立可靠停车；没有验证 H1 的安全动作差异、H2 的最后安全时刻或 H3 的导航收益。依照运行前停止边界，本轮没有继续障碍比较。

## 真实命令与来源

仓库根目录执行；Python 为 `.venv-go2/Scripts/python.exe`。协议见 [运行前登记](pilot_protocol.md)。

```powershell
.\.venv-go2\Scripts\python.exe -m research.dna_steering.go2.capability_probe --out research/dna_steering/capability_navigation/results/response_20261105_01 --workers 4
.\.venv-go2\Scripts\python.exe -m research.dna_steering.go2.capability_analysis --input research/dna_steering/capability_navigation/results/response_20261105_01
```

新目录 `results/response_20261105_01/`；三个冻结执行方法，两个模型/干线来源3601、3602，映射E5 3501、3502和干线3301、3302。两速度目标0.14/0.20 m/s、两初相0/0.5是确定性网格；没有随机生成世界或使用旧确认场景。24源状态，每状态20配对分支。所有源状态仅在相同方法内部精确配对；不同控制器的源状态会不同，不能把跨控制器表解释为严格同状态的优劣检验。

实际完成 24 源、480 分支、2016.00 模拟秒（含24秒站立、72秒健康起步），物理批次墙钟 55.216 秒，4 CPU worker，无训练、无GPU。0 条分支跌倒。分析时间未单独计时。

## 完整数据与计量

[全部480行测量](results/response_20261105_01/measurements.csv)、[逐来源/速度/条件](results/response_20261105_01/by_seed_speed_condition.csv)、[相对同源健康分支变化](results/response_20261105_01/paired_changes.csv)、[全部未达近静止条件的分支](results/response_20261105_01/stop_not_reached.csv)、[实际预算](results/response_20261105_01/complete.json)。原始轨迹在 `raw/<method>_<seed>_v<speed>_p<phase>/`：source.npz、initial.npz 和20个 condition_command.npz，全部保存；故障腿0/2分别为FL/FR。

每条轨迹 time 为执行后终点，before/observation/raw/target对应 time−0.02；after/filtered 对应该终点。body顺序 xyz、roll/pitch/yaw、机体系vx/vy/vz、机体系角速度。源与分支保留全部样本，无下采样。初始qpos/qvel逐支相等检查通过；复制沿用既有完整MuJoCo data及actor记忆接口。故障日程仅在环境生效。

“近静止”按机体系xy速度范数≤0.03 m/s连续10个20ms采样周期判定；不是碰撞安全阈值，也不是已验证的不变停车状态。机体系xy范数在机身倾斜时不严格等于世界水平速度，后续安全计量应同时使用世界轨迹占据。共120个零速度分支，达标 9，未达标 111；E6为0/40、E5为6/40、heuristic为3/40。短暂达标集中在推进损伤期；解除后仍有运动，不能解读为可靠停车。表中的4秒最大前向侵入距离不是制动距离。

时间指标回溯记录连续达标窗口的首样本：response_onset需再等4个采样间隔（0.08秒）才能确认，near_rest_time需再等9个间隔（0.18秒）；不能当成实时算法在窗口起点已经知道达标。near_rest_distance只计到该窗口起点，不含确认期和之后的漂移。响应起始使用同能力继续分支作离线反事实参照，该参照不提供给部署策略。

## 零速度命令：全部方法和条件

speed_1p6_2 / speed_3p6_4 是故障末/解除末0.4秒平均平面速度（m/s）；max_forward_4s 是相对命令时刻的最大前向投影（m）；response_onset 是相对同能力继续直行分支可检测响应起始（秒）。每行8状态，n不是独立随机试验数。

| method | condition | n | near_rest | speed_1p6_2 | speed_3p6_4 | max_forward_4s | response_onset |
|---|---|---|---|---|---|---|---|
| closed_action | brake_loss_0 | 8 | 0 | 0.08015 | 0.03332 | 0.26784 | 0.03500 |
| closed_action | brake_loss_2 | 8 | 0 | 0.08039 | 0.03286 | 0.26771 | 0.03750 |
| closed_action | healthy | 8 | 0 | 0.03120 | 0.03054 | 0.15878 | 0.03000 |
| closed_action | prop_loss_0 | 8 | 0 | 0.02647 | 0.03057 | 0.14911 | 0.03500 |
| closed_action | prop_loss_2 | 8 | 0 | 0.02602 | 0.03127 | 0.14923 | 0.03750 |
| e5_current | brake_loss_0 | 8 | 0 | 0.07915 | 0.03138 | 0.26525 | 0.03250 |
| e5_current | brake_loss_2 | 8 | 0 | 0.07812 | 0.03123 | 0.26319 | 0.03750 |
| e5_current | healthy | 8 | 0 | 0.02910 | 0.02915 | 0.15484 | 0.03000 |
| e5_current | prop_loss_0 | 8 | 3 | 0.02509 | 0.02917 | 0.14530 | 0.03250 |
| e5_current | prop_loss_2 | 8 | 3 | 0.02470 | 0.02921 | 0.14475 | 0.03750 |
| heuristic | brake_loss_0 | 8 | 0 | 0.08528 | 0.03111 | 0.27264 | 0.03250 |
| heuristic | brake_loss_2 | 8 | 0 | 0.08525 | 0.03106 | 0.27238 | 0.03500 |
| heuristic | healthy | 8 | 0 | 0.02993 | 0.02999 | 0.15861 | 0.03000 |
| heuristic | prop_loss_0 | 8 | 1 | 0.02548 | 0.03002 | 0.14836 | 0.03250 |
| heuristic | prop_loss_2 | 8 | 2 | 0.02545 | 0.03004 | 0.14824 | 0.03500 |

E6健康零速分支4秒最大前向位移均值约0.159 m，前腿S通道损伤约0.268 m；这说明相同零速目标的实际侵入范围改变，尚不能说明障碍场景中最优动作改变。功能名brake_loss只表示S活动乘以剩余功能比例；它也改变步幅/推进，不能解释成真实制动器损坏。

## 转向：全部方法和条件

固定目标航向变化±0.50 rad，非角速度命令。yaw_2s 为2秒yaw变化（rad）；arc_radius_1_2 为1至2秒轨迹长度除以航向变化绝对值（m），不是最小转弯半径，目标接近时yaw率自然降低。response_onset以相对继续分支yaw率差超过0.05 rad/s持续0.10秒定义。

| method | condition | command | n | yaw_2s | arc_radius_1_2 | response_onset |
|---|---|---|---|---|---|---|
| closed_action | brake_loss_0 | left | 8 | 0.47306 | 1.09102 | 0.09250 |
| closed_action | brake_loss_0 | right | 8 | -0.51123 | 1.10319 | 0.09500 |
| closed_action | brake_loss_2 | left | 8 | 0.51761 | 1.07381 | 0.10000 |
| closed_action | brake_loss_2 | right | 8 | -0.46371 | 1.11367 | 0.09750 |
| closed_action | healthy | left | 8 | 0.50200 | 1.09074 | 0.07000 |
| closed_action | healthy | right | 8 | -0.49808 | 1.11331 | 0.08750 |
| closed_action | prop_loss_0 | left | 8 | 0.51501 | 0.93206 | 0.09250 |
| closed_action | prop_loss_0 | right | 8 | -0.48537 | 0.88436 | 0.11000 |
| closed_action | prop_loss_2 | left | 8 | 0.49057 | 0.88173 | 0.11000 |
| closed_action | prop_loss_2 | right | 8 | -0.51064 | 0.94746 | 0.08750 |
| e5_current | brake_loss_0 | left | 8 | 0.43705 | 1.16756 | 0.09000 |
| e5_current | brake_loss_0 | right | 8 | -0.50323 | 0.97661 | 0.07750 |
| e5_current | brake_loss_2 | left | 8 | 0.50532 | 0.96491 | 0.08750 |
| e5_current | brake_loss_2 | right | 8 | -0.43621 | 1.15722 | 0.11000 |
| e5_current | healthy | left | 8 | 0.49375 | 0.96287 | 0.08000 |
| e5_current | healthy | right | 8 | -0.49272 | 0.97936 | 0.11000 |
| e5_current | prop_loss_0 | left | 8 | 0.50522 | 0.86614 | 0.09000 |
| e5_current | prop_loss_0 | right | 8 | -0.48978 | 0.83066 | 0.11000 |
| e5_current | prop_loss_2 | left | 8 | 0.46099 | 0.80800 | 0.11000 |
| e5_current | prop_loss_2 | right | 8 | -0.50478 | 0.87457 | 0.11000 |
| heuristic | brake_loss_0 | left | 8 | 0.47244 | 1.15246 | 0.08000 |
| heuristic | brake_loss_0 | right | 8 | -0.50098 | 0.92813 | 0.09250 |
| heuristic | brake_loss_2 | left | 8 | 0.50326 | 0.93263 | 0.10000 |
| heuristic | brake_loss_2 | right | 8 | -0.47080 | 1.14941 | 0.07750 |
| heuristic | healthy | left | 8 | 0.49225 | 0.93160 | 0.07000 |
| heuristic | healthy | right | 8 | -0.48993 | 0.92662 | 0.06750 |
| heuristic | prop_loss_0 | left | 8 | 0.50345 | 0.84337 | 0.07000 |
| heuristic | prop_loss_0 | right | 8 | -0.48159 | 0.88428 | 0.11000 |
| heuristic | prop_loss_2 | left | 8 | 0.48340 | 0.88552 | 0.11000 |
| heuristic | prop_loss_2 | right | 8 | -0.50105 | 0.84041 | 0.06750 |

![所有方法均值及观测范围](results/response_20261105_01/responses.png)

浅色带是8个确定性源状态的范围，不是置信区间。原始响应有步态振荡；末帧低于阈值与连续近静止不等价。图中右列只画预先固定的左转，右转全部数值和原始轨迹仍保存，没有按效果选择样例。

## 失败、限制和停止决定

零跌倒只支持本批短时姿态稳定。停止条件未满足是本批主要失败，不能用成功子集的0.56/0.58秒均值遮盖。source阶段没有障碍；没有碰撞率、到达率、不可恢复碰撞状态、预测器精度或规划器排名。

两来源、两速度和两初相不代表全部步态/故障，未测后腿、多腿、极限转向、持续yaw-rate、真实传感时延；零速超出原常速训练范围。两秒损伤后解除限制了持续故障停车推断。阈值响应时间混合身体惯性、控制反馈和滤波，不是硬件传输时延。没有对480分支或时间步做独立样本统计，也没有形成确认性区间。

已停止依赖停车保证的避障验证。下一轮先在冻结执行层上界定可靠的低速/保持占据范围，或验证一个明确的高层停步接口；若需要改控制层，应作为单独工程任务而非重启E7优化。随后才用新几何场景检查安全可行集合及动作代价差异。
