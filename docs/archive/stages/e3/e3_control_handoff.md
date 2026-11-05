# E3恢复与控制适配：最终交接

> 历史归档：本文保留本阶段的结果、协议与当时计划；当前任务以[当前主线](../../../current_mainline.md)为准。模型、原始数据与命令工作目录保持原位。

2026-11-04。[正式报告](e3_control_results.md) | [冻结前协议](e3_control_protocol.md) | [实现索引](../../../modules/e3_implementation.md)

## 阶段状态与研究决策

本轮完成代码补充、有限适配控制组、1024回合开发、4608回合独立确认和统计/机制分析；确认全部零跌倒。已打开确认集1043301冻结，不能用于后续选参。

接续20个已完成模型，补充原估计器TER五模型，合计25个适配模型。恢复组合消除了本轮阈值未恢复，适配改善实际运动；但校准TER未建立相对原表示适配TER、适配池化、适配前馈的稳定优势。保留功能前馈/池化为当前动态任务核心基线，TER保留支线，暂不扩大架构。

校准TER的故障/恢复航向IAE为0.490599/0.249386；原表示适配TER为0.490328/0.247901；适配池化为0.485689/0.250063；适配前馈为0.485188/0.245628。主要比较不是等价性检验；不能因区间跨零就称完全相同。

效能特征消融有小幅、可重复的自身收益。扣除名义误差的事后分析也显示相对前馈的小幅抗扰收益；这些结果未转化为绝对控制优势，不应删除，也不应放大为TER必要性。

## 重要结果位置

所有路径相对 `research/dna_steering/results/`：

| 目录 | 内容 |
|---|---|
| go2_e3_adapted_models_20261104_01 | 接手前已完成的20个适配模型与训练汇总，保持原样 |
| go2_e3_original_adaptation_20261104_01 | 新增原表示TER的5种子等预算适配；共同/DAgger语料、中间权重、最终权重 |
| go2_e3_recovery_adaptation_dev_20261104_01 | 新开发1042202，1024回合，恢复规则与路由诊断 |
| go2_e3_recovery_adaptation_study_20261104_01 | 打开确认前固定的协议、25模型副本、来源清单、源码快照 |
| go2_e3_recovery_adaptation_confirmation_20261104_01 | 独立1043301，全部4608回合、16种控制/干预设置、完整轨迹与研究统计 |

确认目录的关键文件：

- `summary_faults.csv`、`summary_nominal.csv`：总体物理表现。
- `study_paired_intervals.csv`：预定6个主要99.1667%区间及次级95%区间。
- `study_by_seed.csv`、`study_by_role.csv`、`study_by_severity.csv`：种子、运动角色和严重度。
- `representation_interaction.csv`：两组权重×两种估计器交叉替换。
- `estimator_diagnostics.csv`、`estimator_diagnostic_summary.csv`：分数定位、激励期间清除、观测恢复/先验回归。
- `common_stream_score_shift.csv`：相同观测/动作流上的估计器变化。
- `fault_excess.csv`、`fault_excess_intervals_posthoc.csv`：事后同名义轨迹配对诊断，不替代主要分析。
- `control_comparison.png`：四个实际控制指标与5种子散点。
- `complete.json`、`study_analysis_complete.json`：运行/分析完成状态。

## 算法实现要点

`e3_identifier.ExcitationMatchedCalibratedTracker`是既有组合修复，含方向相关残差、激励加权恢复和低置信先验回归。新增 `allow_prior_relaxation=False`只用于消融，默认行为保持原样。

`e3_adaptation.make_actor`现在支持：原/新表示适配、交叉替换估计器、关闭eta、需求路由去跨腿特征、仅速率修复和关闭先验回归。所有部署只读标准观测与自身命令。真故障腿只用于离线评价；不进入演员。

`e3_adaptation.adapt_e3_models`补足原估计器训练，并保存新增组语料。原表示组在共同轨迹上重放原tracker，DAgger自身也使用原tracker，避免控制组暗中仍读新eta。

`e3_run.analyze`只对固定速率旧门控/速率修复计算最低更新次数。不能把这一公式套用到组合修复的变速率与先验回归。

`e3_study`为最终配对统计、估计器诊断、交互、事后故障增量和图表入口。统计不训练、不选择模型。

## 只读复核命令

项目根执行；下列命令只重建派生统计，会更新本确认目录的分析CSV/图表，不运行物理：

```powershell
.\.venv-go2\Scripts\python.exe -m research.dna_steering.go2.e3_study --out research/dna_steering/results/go2_e3_recovery_adaptation_confirmation_20261104_01
```

不要在现有目录再次启动adapt/confirm。若后续确需新训练或确认，建立新目录和新数据划分。已有E0/E1/E2/E3结果与失败全部保留。

模型读取使用 `make_actor`，冻结源模型根为 `results/go2_e2_adaptation_20261104_01/formal/models`，适配根为 `results/go2_e3_recovery_adaptation_study_20261104_01`，校准文件可用确认目录中已保存的 `calibration.json`。例如方法 `functional_ff_adapted`、种子3301。该方法的eta仅作旁路日志，控制本身不依赖它。

## 下一阶段边界

不再把当前动态故障任务视为必须升级TER的证据。若研究重点是机器人控制效果，优先延续已适配功能前馈/池化，并保留转向与速度取舍。

若研究重点确实是历史效能辨识，应先证明新情景存在瞬时观测歧义、动作历史提供额外预测信息，以及这些信息改变最优可行动作。不要只增加故障强度。任何新机制还需面对原表示适配控制、简单控制器和同域人工方法。

当前仍未完成完整多时间窗TER、物理效能不确定性学习、显式置信度控制、实机或多腿故障。当前eta是启发式分数，不把健康残差RMSE改善称为真实执行效能已准确标定。
