# 能力与导航探索：实现索引

2026-11-05。当前只实现冻结控制器的响应测量和描述分析，尚无新导航/视觉策略。[研究入口](../../research/dna_steering/capability_navigation/README.md)、[原理](capability_navigation_principles.md)、[实际报告](../../research/dna_steering/capability_navigation/pilot_results.md)。

## 源码和函数

以下路径均相对仓库根；行号为当前定义起点。

| 文件与行号 | 职责 |
|---|---|
| research/dna_steering/go2/capability_probe.py:13 body | 复用state_record读取12维身体状态 |
| research/dna_steering/go2/capability_probe.py:17 first_run | 连续阈值窗口的首样本索引；离线回溯时间，非实时确认时刻 |
| research/dna_steering/go2/capability_probe.py:23 sample | 记录执行前状态与观测、调用冻结actor、沿原advance推进20ms、记录执行后状态；源起步采用原0.8秒ramp |
| research/dna_steering/go2/capability_probe.py:39 arrays | 将逐拍记录转为一致的numpy数组 |
| research/dna_steering/go2/capability_probe.py:43 worker | 一个方法/来源/速度/相位的源运行，完整状态复制，20个能力×命令分支，保存全部轨迹和描述指标 |
| research/dna_steering/go2/capability_probe.py:124 main | CLI解析、拒绝已有输出目录、创建24源任务、4进程批次、写协议/480行测量/完成预算 |
| research/dna_steering/go2/capability_analysis.py:12 table | 将实际聚合数据渲染为Markdown表格 |
| research/dna_steering/go2/capability_analysis.py:18 main | 只读本批原始结果，写停止/转向/配对/失败表、图及pilot_results.md，不运行物理或拟合 |

入口：[capability_probe.py](../../research/dna_steering/go2/capability_probe.py)、[capability_analysis.py](../../research/dna_steering/go2/capability_analysis.py)。研究协议与报告是手写/生成混合交付；pilot_results.md的主要正文由分析脚本生成，应同步改其模板。该分析器面向本次固定设计，不是任意实验目录的通用汇总器。

## 依赖与数据流

复用e6_control.actor_for，来源目录为research/dna_steering/results/go2_e6_frozen_study_20261104_01。3601/3602分别映射E5 3501/3502、干线3301/3302。closed_action、e5_current、heuristic不训练、不修改权重。

复用e4_world.TransientFaultPlant、settle、advance、capture、restore、state_record。捕获在内存中保存完整MuJoCo data和控制器/滤波状态；新plant恢复后检查qpos/qvel与源完全相等。故障只由环境注入，控制策略看不到标签或安排。

任务：每方法×2来源×2速度×2初相，先1秒站立再3秒健康直行。每源4命令×5能力条件，分支4秒，损伤前2秒生效后2秒解除。480分支；无障碍。详见[运行前协议](../../research/dna_steering/capability_navigation/pilot_protocol.md)。

## 输出契约

只在research/dna_steering/capability_navigation/results/response_20261105_01写本批数据。重新运行测量必须另用全新目录；当前批次已经完成，不需要重复。

| 文件 | 内容 |
|---|---|
| protocol.json | 固定任务网格、频率、强度及预算 |
| complete.json | 实际源数、分支数、跌倒数、模拟秒与墙钟 |
| raw/方法_来源_v速度_p初相/source.npz | 150拍健康源轨迹 |
| 同目录initial.npz | 源身体、qpos、qvel、活动滤波、扭矩快照；不是可独立恢复所有actor记忆的完整序列化存档 |
| 同目录能力_命令.npz | 200拍分支；若跌倒则保存截至跌倒的轨迹。实际全部完整 |
| measurements.csv | 每分支一行，含全部描述指标，共480行 |
| stop_summary.csv、turn_summary.csv | 15行零速、30行左右转向条件汇总 |
| by_seed_speed_condition.csv | 来源、速度、能力、命令层的汇总 |
| paired_changes.csv | 同源同命令相对健康分支的变化，仅离线分析 |
| stop_not_reached.csv | 全部111个未达近静止条件分支，不能解释成碰撞 |
| responses.png | 均值与观测极值范围，阴影不是置信区间 |

轨迹字段：time为执行后终点；before、observation、raw、target对应time−0.02；after和filtered为终点记录。body顺序为xyz、roll/pitch/yaw、机体系vx/vy/vz、机体系角速度。原始命令不同于实际身体能力；filtered也不是物理速度。原始源和所有分支均保留，不按结果挑选样本。

完整分叉状态通过既有capture/restore在运行中复制；如果重新生成，应从冻结模型、相位、源命令和协议运行，而不能仅用initial.npz假装恢复全部内部状态。没有声称该文件包含完整actor对象。

## 命令与验证

实际执行命令记录在[pilot_results.md](../../research/dna_steering/capability_navigation/pilot_results.md)。测量入口为python -m research.dna_steering.go2.capability_probe --out 新目录 --workers 4；分析入口为python -m research.dna_steering.go2.capability_analysis --input 本批目录。推荐使用仓库.venv-go2解释器。

验证来自实际480分支运行、分叉状态检查、数据总数/时序与报告一致性检查，以及响应图目视检查。没有另建与实现镜像的单元测试或重复物理批次。下一阶段新增障碍时，必须单独验证碰撞/局部观测的一致性；本轮无障碍，当前代码不能提供碰撞安全结论。
