# 结构归约与生理数据初步验证

用户 2026-10-31 授权推进下一步。版本 `dna-steering-structure-physiology-v1`；本轮输出 `results/structure_physiology_20261031_01/`。本阶段不修改 Phase 3 模型、选择规则或已打开的独立测试，不增加一轮控制器寻优。

`reduction/result.md` 给出精确离散归约、静态竞争增益界限及旧开发场景的实际逐值比较：48个旧开发世界×4种结构=192组成对比较，两实现共384次闭环，不是192个独立世界。`reduction/reduction.png` 的输入明确为工程探针。竞争置零后，完整模型是有正负读出权重的双低通，去慢的直流反馈为零，交换成为正权重双低通。该结论不把含竞争的闭环轨迹直接当成线性等价。

`physiology/protocol.json` 在动物预测前准备。固定原图清单的20只动物、每份开头至多120s，前20s只作输入/行为基线校准。外层整只动物留出，内层在其余动物留一选择参数；不拆相邻时间片制造独立样本。每个动态模型有相同的50组时间/延迟网格及3种正则化，共150候选。形状约束使用 DNa01 低通、DNa02 双低通差；通用模型保留相同双极点、允许每类型的两个滤波基函数独立读出。两者都可合并成一个快状态和一个慢状态的输入输出实现，展开缓存不代表生理细胞数。它们分别有2/4个读出增益，未声称参数数量相同。另保留静态模型。

主分数是每只动物的预测MSE除以前20s校准均值预测器的MSE；低于1表示优于该基线。报告常规R²、相关和实际单位RMSE；统计按动物配对。生理核输入为放电、输出为行为，与旧误差→动作控制器不是同一识别问题。固定阈值没有人工脉冲真值、对称平滑并非实时估计、只有3只动物同时记录两种类型；本批仅为观察性初步验证。

原作者谱滤波函数也实际执行，使用其前20%无刺激拼接样本、4s窗口、12.5Hz截止和7.5Hz DPSS平滑。已用已知正/负/零延迟的合成检查确定原代码偶数长度翻转产生一采样间隔偏移；图中物理延迟为原返回lag加.01s。该坐标修正发生在动物预测前，旧准备协议及源码保存在 `protocol_before_lag_calibration.json`、`source_before_lag_calibration/`。不把局部流程称作完整论文复现。

从工程根目录执行：

```powershell
py -3.12 -m unittest research.dna_steering.test_reduction research.dna_steering.test_physiology -v
py -3.12 -m research.dna_steering.reduction --frozen research/dna_steering/results/phase03_20261031_01/frozen.json --out research/dna_steering/results/new_structure/reduction
py -3.12 -m research.dna_steering.fetch_ephys --data research/dna_steering/biology/elife_102230
py -3.12 -m research.dna_steering.ephys_prefix --data research/dna_steering/biology/elife_102230 --out research/dna_steering/biology/elife_102230/prefix_120s
py -3.12 -m research.dna_steering.physiology_pilot --prefix research/dna_steering/biology/elife_102230/prefix_120s --author research/dna_steering/biology/elife_102230/author_reference --out research/dna_steering/results/new_structure/physiology --prepare
py -3.12 -m research.dna_steering.physiology_pilot --prefix research/dna_steering/biology/elife_102230/prefix_120s --author research/dna_steering/biology/elife_102230/author_reference --out research/dna_steering/results/new_structure/physiology
py -3.12 -m research.dna_steering.structure_summary --out research/dna_steering/results/new_structure
```

使用新结果目录复现，保留历史输出。提取可复用缓存及成功前缀，错误逐记录保存；生理分析输出拒绝重复开启。数据来源和上游 MIT 声明见 `biology/elife_102230/README.md`。

`structure_summary` 只读已存预测和指标，不调用拟合。轨迹样本在预测前指定为 `a2_s_03`、`a1_s_02`、`a1_a2_d_01`，没有挑选表现最好的动物；输出 `prediction_examples.png`。汇总保留所有未超过校准均值基线的动物及通道检测标记。

实际20动物均取得120s前缀，有效评价时间合计1362.5s。约束减通用模型NMSE +.055972，动物配对描述性95%区间 [.014141,.103112]；约束减静态 -.008567，区间 [-.040344,.024461]。本批没有支持该形状先验的额外价值。通用平均R²也仅.0168，绝对预测能力弱。不能将此解释为否定真实生理功能。

原谱核有2/23条失败：`a2_s_04`、`a2_s_06` 的规定估计片段放电率标准差为零。其他21条仅有限值，不代表可靠识别；本批未成功完成原论文生理结果的复现。原始NaN、原图、全部20动物预测及5/29通道低检出率标记均保留，没有换片段或重新优化。`structure_summary.kernel_availability` 是预测结束后的只读失败标记，`reporting_initial/` 保存初次报告与来源；数值模型和规则未改。
