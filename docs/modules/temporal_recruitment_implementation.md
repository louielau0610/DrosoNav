# 时序效能招募：实现索引

研究入口：[完整设计与结果解释](../archive/temporal_recruitment/temporal_recruitment_research_20261103.md)、[一手文献](../archive/temporal_recruitment/temporal_recruitment_sources_20261103.md)。这是独立实验模块，现有控制、训练、辨识代码未改。

路径前缀 `research/dna_steering/go2/`：

| 定义与起始行 | 责任 |
|---|---|
| temporal_recruitment.py:15 EffectPredictor，:17 __init__，:24 forward | 共享腿MLP，12维全局/每腿18维局部及均值汇总；返回[B,4时间窗,4结果,8通道]的归一化预测 |
| temporal_recruitment.py:33 RecruitmentCell，:40 __init__，:47 forward | K耦合的有界群体迭代；学习修正初始为0；任意通道数，返回活动及相对锚点增量 |
| temporal_recruitment.py:71 MatureEffectMemory，:78 __init__，:83 update | 单锚点逐时间窗RLS；禁止结果提前更新，更新使用实际活动差与相应结果差 |
| temporal_pilot.py:21 features | 从已有156通道Observer记录构造状态；无摩擦/tau输入，法向力/COM/扭矩仍为理想仿真观测 |
| temporal_pilot.py:34 outcomes，:42 extract | COM平移、尺度化偏航角速度/转角；按实际正负宽度提取脉冲矩阵 |
| temporal_pilot.py:50 development_fit | 历史801/802共96锚点，固定400步；803共48锚点开发留出；不按开发分数选择 |
| temporal_pilot.py:85 mechanism_checks | 未来信息、未激励方向/时间窗、有界QP代数等价与梯度的有限合成检查 |
| temporal_pilot.py:118 physical_probe | 两新源轨迹、六起点条件、126短分支；校准与混合验证分开，保留全部结果 |
| temporal_pilot.py:203 main | 创建新目录、保存运行前协议/源码、训练效能头并运行有限物理试验 |
| temporal_summary.py:13 summarize | 仅读取已有结果，求无正则局部线性最优残差并生成PNG；不运行物理/训练 |

数据在 `research/dna_steering/results/go2_temporal_mechanism_20261103_01/`：`protocol.json`为运行前设计，`effect_predictor.pt`为效能权重与单位尺度，`source_*.npz`为源轨迹/快照，`probe_*.npz`为所有实际分支/预测，`result.json`为训练/检查/物理结果，`model_lower_bounds.json`为后续只读线性诊断，`mechanism_pilot.png`为图。重复源码副本在整理时删除；运行使用当前规范源码，移机依赖由项目requirements声明。

命令在工程根运行：

```powershell
.\.venv-go2\Scripts\python.exe -m research.dna_steering.go2.temporal_pilot research/dna_steering/results/go2_temporal_mechanism_new
.\.venv-go2\Scripts\python.exe -m research.dna_steering.go2.temporal_summary research/dna_steering/results/go2_temporal_mechanism_new
```

完整TER所需的基线预测、未来动作序列滚动、跨状态快参数与真正闭环训练尚未实现，规格在研究报告第5–6节。这里的RecruitmentCell只执行局部box约束，没有完整计划速率约束、稳定约束或已训练神经修正，不能直接称为完整控制策略。
