# 当前S/P基线：三维Go2结果

> 历史归档：本文保留本阶段的结果、协议与当时计划；当前任务以[当前主线](../../../current_mainline.md)为准。模型、原始数据与命令工作目录保持原位。

2026-11-03。仅保留当前Go2；旧平面结论并入[冻结摘要](../../frozen_directions.md)，无需复审旧平台。

## 工程与训练

MuJoCo3.17与Menagerie Go2，自由基座、12关节、实际接触及扭矩响应。S/P经80ms滤波、足轨迹、IK/PD进入身体。公共姿态/高度低层不读目标速度/航向，无外部支撑。独立policy.py保持9模型权重键与行为。

三方法各三种子801–803，1200次公共示范拟合+16轮等预算真实闭环搜索。8任务×4条件，最终288神经回合、累计720回合，另32参考回合。最高目标.30m/s，非高速或实机。教师含S/P分解偏好，未证明充分训练收敛。

## 结果

| 条件 | 功能递归方向MAE rad | 普通递归 | C/A | 联合通过 功能/普通/C/A |
|---|---|---|---|---|
| 名义 | .11580 | .16469 | .12470 | 79.2/62.5/79.2% |
| 电机tau=.020 | .09610 | .13331 | .10635 | 100/75/83.3% |
| 摩擦.4 | .11199 | .16175 | .12167 | 83.3/62.5/79.2% |
| 单足低摩擦后末段 | .12009 | .17259 | .13025 | 83.3/54.2/79.2% |

名义速度MAE .01742/.01932/.01787m/s，速度增量区间跨零。方向改善.04890rad，探索性95%区间[.02220,.07802]，仅3种子/8任务。最终神经回合无跌倒，显式参考32/32通过。

3.1–5秒转向/扰动窗口方向MAE .33053/.39936/.35820rad，联合通过均0；末段恢复不等于故障期可靠。慢电机本批反而降低方向误差，不能据此宣称攻克困难场景。

[完整统计](../../../../research/dna_steering/results/go2_comparison_20261103_01/confirmation/interpretation.md)、[逐条件指标](../../../../research/dna_steering/results/go2_comparison_20261103_01/confirmation/result.md)、[神经视频](../../../../research/dna_steering/results/go2_comparison_20261103_01/fixed_replay/motion.mp4)、[实际接触力](../../../../research/dna_steering/results/go2_comparison_20261103_01/confirmation/fixed_case_contact_forces.png)。

## 当前意义

有有限预算的功能坐标方向学习增量，尚无普遍控制优势。[作用辨识](../../../../research/dna_steering/results/go2_sp_identification_20261103_01/report_zh.md)解释相位/时间效应，[研究设计](../../temporal_recruitment/temporal_recruitment_research_20261103.md)给出下一机制与实验。

当前权重、轨迹和失败保留；重复源码与旧平台已删除。执行使用[规范源码](../../../../research/dna_steering/go2/README.md)，不在本批确认集继续选参。
