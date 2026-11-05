# E4实现索引

[研究协议](../../research/dna_steering/e4_protocol.md) | [原理](e4_principles.md)

当前已完成物理动作分支、自然历史采样及20个有限动作预测模型；[首轮报告](../../research/dna_steering/e4_results.md)判定不进入完整TER控制适配。未打开正式确认。

| 路径:起始行（相对项目根） | 责任 |
|---|---|
| research/dna_steering/go2/e4_world.py:8 | e4_worlds：新世界、任务、损伤角色及锚点生成 |
| research/dna_steering/go2/e4_world.py:32 | demand：因果任务命令 |
| research/dna_steering/go2/e4_world.py:40 | scheduled_faults：缓变/短暂恢复后再次失效，标签留在环境侧 |
| research/dna_steering/go2/e4_world.py:54 | capture：MuJoCo状态与低层/策略记忆快照 |
| research/dna_steering/go2/e4_world.py:63 | restore：恢复同一分支起点 |
| research/dna_steering/go2/e4_world.py:73 | settle：沿用1秒站立初始化 |
| research/dna_steering/go2/e4_world.py:83 | advance：20ms高层、10ms公共低层、2ms物理积分 |
| research/dna_steering/go2/e4_world.py:91 | state_record：真实身体状态、航向/速度误差及跌倒 |
| research/dna_steering/go2/e4_probe.py:19 | baseline：读取冻结E3适配前馈3301 |
| research/dna_steering/go2/e4_probe.py:24 | action_offsets：名义及8通道正负候选 |
| research/dna_steering/go2/e4_probe.py:31 | branch：受限动作纠偏及同反馈延续；保存完整分支 |
| research/dna_steering/go2/e4_probe.py:60 | source_anchors：真实运行及过去32步观测/自身动作 |
| research/dna_steering/go2/e4_probe.py:86 | probe_worker：每个世界成组执行，保留候选结果、状态和轨迹 |
| research/dna_steering/go2/e4_probe.py:130 | information_values：同当前状态、等概率隐藏状态的有限动作库信息价值 |
| research/dna_steering/go2/e4_probe.py:150 | run_probe：先保存协议再运行物理，归档回合表与完成状态 |
| research/dna_steering/go2/e4_run.py:6 | main：probe/history命令入口 |
| research/dna_steering/go2/e4_history.py:14 | load_dataset：按基础世界读取自然锚点，构建当前/一步/窗口/分数输入 |
| research/dna_steering/go2/e4_history.py:37 | interval：种子和基础世界配对描述区间 |
| research/dna_steering/go2/e4_history.py:50 | train_predictors：固定600更新、12单元的有限候选动作预测；不是TER控制训练 |
| research/dna_steering/go2/e4_analyze.py:10 | world_interval：基础世界重采样信息价值 |
| research/dna_steering/go2/e4_analyze.py:18 | prediction_quality：保存权重的训练/开发预测质量 |
| research/dna_steering/go2/e4_analyze.py:35 | analyze：物理预算、阶段统计、近状态诊断及图表 |

命令从项目根执行，结果目录必须不存在，防止覆盖已完成数据：

```powershell
.\.venv-go2\Scripts\python.exe -m research.dna_steering.go2.e4_run probe --out research/dna_steering/results/NEW_E4_DIRECTORY --workers 8
```

`history`保存健康/受损自然轨迹各自状态下的候选分支，不能用同状态信息价值公式直接解释；需另做跨世界预测/控制分析。

`python -m research.dna_steering.go2.e4_history --train <训练目录> --dev <开发目录> --out <新目录>`只训练候选结果预测器，从已执行的物理分支评价动作选择。`python -m research.dna_steering.go2.e4_analyze`仅重建派生分析。已有物理/模型目录不可重复执行。
