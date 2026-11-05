# S/P神经运动原语：三维Go2研究

**能力与避障探索首轮完成（2026-11-05）**：[研究交付入口](research/dna_steering/capability_navigation/README.md)。结论B：有条件继续；广义思想已有先例，本轮480响应分支尚未验证导航决策收益，且零速目标未建立可靠停车。下一步先测执行可行性与及时辨识窗口，不重启E7或大规模训练。

唯一基线是DNa02/DNg13功能分工启发的S/P原语，运行于自由基座、12关节与接触动力学的MuJoCo Go2仿真。

**E7有限收尾已完成（2026-11-05）**：12672研究分支、384完整开发回合、6拟合头，研究零跌倒。恢复尾段监督及一次在策略修订仍有航向、速度、恢复取舍，未进入五种子独立确认；暂用冻结E6 closed_action，保留E5 current速度参照。见[中文报告](research/dna_steering/e7_results.md)、[最终交接与视觉决策接口](research/dna_steering/e7_handoff.md)。后续研究问题是相同视觉下当前转向/制动能力何时改变避障决策、即时反馈何时需要碰撞前预测；本轮未运行视觉系统。

E1完成同域偏航可达与教师/目标修复；E2在特定严重单腿故障下观察到显式效能估计与跨腿招募收益。E3完成恢复修复、25个有限适配模型及独立确认集`1043301`的4608回合评价：恢复分数和实际运动均可通过修复/适配改善，但校准TER未稳定优于等预算原表示TER、功能池化或前馈。E3阶段保留适配功能前馈/池化，E5–E7进一步在冻结干线上研究简单候选决策，当前执行选择见上文E7交接；TER保留机制支线。确认集均已打开冻结，后续不用来选参。全部结论限于当前三维MuJoCo仿真。独立解码支线`side_branch_yaw`仍未合入主线。

按需阅读：

- [E7有限收尾报告](research/dna_steering/e7_results.md)、[交接](research/dna_steering/e7_handoff.md)、[协议与成功命令](research/dna_steering/e7_protocol.md)：已完成阴性收尾；两来源开发仍只有不同取舍，未打开1443301、未启动eta。原[执行任务书](research/dna_steering/e7_closeout_handoff.md)保留作为范围依据。
- [E6正式研究报告](research/dna_steering/e6_results.md)：52800分支、48拟合头、3296连续回合；时域对齐改善航向但存在速度代价，效能有局部故障期信号而恢复无优势。
- [E6最终交接](research/dna_steering/e6_handoff.md)：五种子独立确认1343301已打开冻结；主线收敛功能原语与简单闭环，暂停轻量TER升级。

- [E5持续跨腿控制正式结果](research/dna_steering/e5_results.md)：14784分支、45个决策模型、3776连续回合；决策/协调空间有进展，历史及功能路由未建立整体优势。
- [E5最终交接](research/dna_steering/e5_handoff.md)：1243301独立确认已打开冻结；下一步重点为闭环决策目标与恢复退出。
- [E4首轮结果](research/dna_steering/e4_results.md)：5440个物理短分支、20个有限动作预测模型；局部信息价值存在，历史未建立稳定动作选择收益，不进入完整TER适配。
- [E4交接与数据入口](research/dna_steering/e4_handoff.md)：A/B阶段结题，正式确认未打开。
- [E3结果审计与E4推进裁定](research/dna_steering/e3_audit_for_e4.md)：已复核主要统计；下一研究优先级为历史信息价值验证，前馈/池化保留强基线。
- [E4推进方案与执行记录](research/dna_steering/e4_protocol.md)：原分阶段方案保留，实际结果以首轮报告为准。
- [E3恢复与控制适配：正式结果](research/dna_steering/e3_control_results.md)
- [E3最终交接与模型入口](research/dna_steering/e3_control_handoff.md)
- [E3恢复与适配执行协议](research/dna_steering/e3_control_protocol.md)
- [E3相位残差校准与最新开发结果](research/dna_steering/e3_phase_results.md)：64回合健康校准、960回合开发比较；预测误差与误报警下降，冻结TER航向控制未改善，恢复门控存在有效更新次数不足。
- [E3推进裁定与算法协议](research/dna_steering/e3_protocol.md)：转向中途失效、恢复与补偿退出；运行框架和72回合开发先导已完成，首个恢复门控候选未通过，尚未正式训练/确认。
- [E3先导结果与交接](research/dna_steering/e3_handoff.md)
- [项目概览](docs/project_overview.md)
- [E2结论与交接：单腿效能辨识与跨腿招募支线](research/dna_steering/e2_handoff.md)
- [E2正式结果与因果消融](research/dna_steering/e2_results.md)
- [E1结论与交接：冻结主线基线](research/dna_steering/e1_handoff.md)
- [E1正式结果与统计区间](research/dna_steering/e1_results.md)
- [独立支线解码研究（未合入主线）](research/dna_steering/side_branch_yaw/REPORT.md)
- [E0历史交接](research/dna_steering/e0_handoff.md)
- [Go2运行与复现](research/dna_steering/go2/README.md)
- [S/P动力学报告](research/dna_steering/results/go2_sp_identification_20261103_01/report_zh.md)
- [新架构研究与数学规格](research/dna_steering/temporal_recruitment_research_20261103.md)
- [一手文献](research/dna_steering/temporal_recruitment_sources_20261103.md)

Python3.12；MuJoCo物理使用CPU，Torch训练可用CUDA。克隆需要Git LFS获取模型与轨迹：

```powershell
git lfs install
git clone https://github.com/louielau0610/malecns-fusion-nav.git
cd malecns-fusion-nav
git lfs pull
py -3.12 -m venv .venv-go2
.\.venv-go2\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-go2\Scripts\python.exe -m research.dna_steering.go2.run ik
```

旧方向仅有一份[冻结摘要](docs/frozen_directions.md)，默认无需阅读；当前工作树不包含旧项目执行代码或完整旧报告。
