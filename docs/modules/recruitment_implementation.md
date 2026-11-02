# v2.2 神经运动原语实现索引

2026-11-01。独立六足平面接触模块替代PID残差研究架构。实际模型/曲线/确认/诊断在research/dna_steering/results/primitive_v22_20261101_01，历史代码和v2.1保留。[设计](../../research/dna_steering/recruitment_design.md)与[交接](../../research/dna_steering/recruitment_handoff.md)给出数学、命令和边界。

2026-11-02新增独立协调第一阶段模块，见[实现](coordination_implementation.md)与[原理](coordination_principles.md)。coordination模块统一B、生成交叉任务、选择归一化目标并实现同域C/A/标称接触分配。旧primitive代码与结果保留，不与新批次混报。

所有下列代码位于research/dna_steering；行号对应当前工作源码，冻结副本可能不同。

| 模块/定义 | 实际职责 |
|---|---|
| primitive_core.py:20 Config、:30 make_worlds、:71 select_worlds | 时步/动作域、四类合成任务/动力学、配对训练子批 |
| primitive_core.py:84 Plant、:95 geometry、:103 observe | 身体6状态/六腿q与滑动、节律/接触、7全局＋每腿5局部观测 |
| primitive_core.py:115 step、:145 detach | 伺服、耗散摩擦、平面刚体及截断梯度 |
| primitive_core.py:150 decode | S缩回前端、P扩展前后端点，生成六腿目标 |
| primitive_core.py:161 NeuralPolicy、:179 reset、:182 detach、:185 forward | roles_only/generic_roles常量B与共享递归170参数；历史方法/直接干预 |
| primitive_core.py:233 ClassicalPolicy、:245 reset、:248 detach、:251 forward | 独立速度PI/方向PD幅度参考，不与神经输出相加 |
| primitive_core.py:262 build、:267 rollout | 方法初始化、闭环训练/统一损失/轨迹 |
| primitive_run.py save/metrics/develop/confirm/report/main | 保存、指标、训练/开发择模/冻结、独立确认、描述统计与CLI |
| primitive_compose.py compose | 合并开发拟合、冻结源码；兼容v2.1消融改名 |
| primitive_probe.py probe | 匹配状态需求查询/新世界成对闭环，无参数优化 |
| primitive_attribution.py attribute | 动作差的B/活动对称分解，不重训 |
| primitive_analysis.py table/analyze/update | 读取保存数据生成表图和首世界GIF |
| test_primitives.py PrimitiveTests | 六项针对性数值/接口检查，已分别通过 |

观测(N,7)/(N,6,5)→目标(N,6)，单位见设计。无旧5维偏航/实机适配器。身体运动由足端接触产生，不直接施加神经偏航力矩。训练穿过真值可微动力学，但策略观测没有质量/摩擦真值及未来目标；不是无模型RL。

当前默认训练方法roles_only、generic_roles、no_filter；历史冻结副本保留当时默认，复现用显式方法。v2.2冻结后仅修改当前默认列表和compose任意种子数均值，未改变模型forward。当前区间仍条件于两拟合种子；未来5种子研究需按新实验设计升级统计。

最新6模型360更新/64世界768确认回合，另8世界96需求诊断回合。控制职责已验证，速度需求的有效重分配未成立。QP/MPC、同域C/A策略和三维迁移仅有设计。旧v1说明保存在_v1文件。
