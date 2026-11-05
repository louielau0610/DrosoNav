# E7 执行协议与记录

> 历史归档：本文保留本阶段的结果、协议与当时计划；当前任务以[当前主线](../../../current_mainline.md)为准。模型、原始数据与命令工作目录保持原位。

2026-11-05。依据 [E7任务书](e7_closeout_handoff.md)执行。以下方法选择是本轮工程假设，不是 E6 已验证结论。

## 实施前协议

**主要假设**：E6 至多 1.5 s 的后续监督遗漏恢复尾段，而单一航向加权总分不能直接表达故障与恢复中航向、速度的共同要求；延长至当前回合终点并以多目标遗憾训练，有可能改善实际闭环取舍。身体状态/真实命令决定部署选择，不使用真实解除后的强制撤回。

证据来源仅使用 E6 开发产物：aggregated_dev_20261104_02、guard_dev_20261104_01、withdrawal_diagnostic_20261104_01，以及既有 oracle_feasibility.csv。代表性反转推进案例为开发 seed3602/world13：恢复航向差距离0.247608 rad·s；解除后绝对航向/速度误差均值约0.23767 rad/0.05214 m/s，偏移范数约0.271，受损推进分数约0.787。分数和命令变化不等于身体恢复。反转制动在该开发中另有未恢复；单次推进也保留，不能只优化反转。E6 原速度约束与特权撤回的取舍不重新作为新候选复跑。

### 方法与训练

- 固定原三维 Go2、公共低层、S/P、33候选、20 ms调用、100 ms再决策。新头43分配输入（27当前观测＋8上一拍真实命令＋8零）、12隐藏、33输出，957分配参数/861有效参数；继承161参数干线与原校准。不得改变旧代码或模型。
- 初始行为和后续均为同位置冻结 E6 closed_action。每个锚点候选只强制100 ms，之后原行为策略闭环，物理仿真至6.4 s。一次长分支同时读取1.5 s前缀，短/长窗口不重复仿真。保存总航向/速度、故障航向/速度、恢复航向/速度、跌倒与实际模拟秒数。
- 多目标代价：四个分窗指标（故障航向、故障速度、恢复航向、恢复速度），各候选减去同状态该指标最小值，再除以该种子训练集中该指标正候选极差的中位数；取四项最大值，乘以训练集长窗口总J候选极差中位数，并加20倍跌倒。J仅用于确定量纲＝总航向＋1.5总速度。相同长窗口训练尺度用于短窗口对照。该 minimax 遗憾是明确的研究选择，无任务安全保证，也不是 E6 原零偏移速度可行性约束。
- 复用既有期望遗憾＋0.10软标签交叉熵、温度0.005、Adam学习率0.003、batch64、600次更新、固定最终检查点；初始化为新种子3701/3702，重新拟合。仅训练本轮action，不自动扩展eta。短窗口头仅检验监督时域敏感性。
- 每种子独立的物理状态、续跑策略及训练归一化；不跨种子混用学生诱导数据。共享世界分布不等于共享学生状态。

### 划分、预算与验证

- 初始训练世界1442101，16基础世界，每种子健康/受损各4锚点（onset+0.2、switch+0.1、release+0.1、release+0.7，取100 ms边界）。两种子共8448候选长分支。
- 开发1442201，16基础世界，3701/3702。初始比较新long、针对性short、冻结E6 closed_action、冻结E5 current、人工heuristic，每方法每种子32完整回合。旧模型按3601/3602与3501/3502文件名加载，继承3301/3302。
- 保留最多一次有依据修订，最多再一轮种子内在策略采集，1442102/1442103；开发所有新增分支总额不超过16896。验证两条重放分支单列，不用于研究效果；如占研究额度则相应减后续锚点。
- 单物理进程池4 worker，不并行启动多个池。记录分支数、源运行数、源模拟时间（含1 s站立）、候选模拟时间、完整回合与墙钟时间；没有落盘的计算不虚报精确成本。
- 针对性验证：同锚点重放一次；核对短窗口来自长分支前缀；核对上一拍真实命令及8个效能输入为零，部署接口不接收环境日程；一个健康/受损配对恢复样例核对。

### 主要比较与停止原则

主要比较long/最终修订与冻结closed_action，同时看E5 current与heuristic。必须展示受损、健康、受损减自身健康的故障/恢复航向与速度、未恢复比例、成功子集恢复延迟、6.4 s观察终点、姿态、跌倒、命令饱和和调用成本。恢复定义沿用0.05 rad/0.03 m/s持续0.20 s；不是避障安全标准。

开发采用种子/基础世界两轴配对重采样95%描述区间，不称确认结果。进入独立确认需要两个种子均有方向一致的联合积极信号：相对closed_action，航向保留且速度/恢复改善，或明确展示优于E5的联合取舍；同时审视健康质量、另一故障及未恢复代价。没有任务依据的非劣效容差，不造5%等阈值。若收益仍只是代价迁移且无法支持联合判断，初始及最多一次修订后停止，不打开确认、不补齐其余种子。

仅当开发支持确认，才冻结选定模型/超参数/归一化与具体主要检验族，补齐3703–3705，打开1443301的32世界。预期四方法共1280回合；eta仅在action联合改善且效能线索仍值得验证时另作匹配条件。确认前须补记实际冻结，不把此预案当作已经冻结。

不声称新目标的独立因果优势（没有同新数据同预算旧目标训练对照）；只判断实际控制方案与时域标签差异。本轮无视觉避障、完整TER或普通架构竞赛，最终允许阴性结题。

## 实际执行记录

### 已完成的针对性验证与初始采集

- `results/go2_e7_validation_20261105_01/validation.json`：同起点重放完全一致；短前缀与原E6真实分支一致；上一拍命令等于源轨迹前一拍真实输出；action的8效能通道为零。实际用了1个源回合、2条长验证分支和1条原短分支（共3条，10.50模拟秒）；均不作为研究效果样本，最终也计入总开发分支额度。
- 旧开发诊断派生至`results/go2_e7_prior_diagnosis_20261105_01/`：三组任务/工况各取closed_action配对恢复距离最大/最小的案例，共六对既有轨迹，无新增物理，未读取确认轨迹选参。
- 首个新种子3701的初始训练完成：4224分支、10982.40分支模拟秒；32源回合、204.80源模拟秒和32秒站立；零跌倒，采集墙钟401.37秒。

项目根目录实际成功执行：

```powershell
.\.venv-go2\Scripts\python.exe -m research.dna_steering.go2.e7_train collect --out research/dna_steering/results/go2_e7_initial_3701_20261105_01 --world-seed 1442101 --seed 3701 --workers 4
```

后续按完成事实补记第二种子、拟合、开发、修订与停止/冻结决定。

### 唯一一次修订：在策略状态覆盖（开发后、实施前记录）

初始两种子长窗口方案的受损故障/恢复航向为0.667043/0.178422，速度0.170264/0.070119；冻结E6分别0.644944/0.163391、0.167945/0.067917。3701以更差航向换到少量速度改善；3702四项均更差，没有一致联合信号。短/长最优候选在早期及切换锚点有差异，较晚锚点因剩余时间≤1.5秒自然一致，不能把后一结果当作无效对照。训练只捕获约55%–57%的有限库目标收益，也不能归因于信息不足。

修订只检验新策略诱导状态覆盖与续跑策略错配：用冻结初始`e7_long`产生新状态并续跑，保持同一多目标、12隐藏、600更新、同种子固定初始化；原数据与新增数据合并后从原初始化重新拟合，不额外延长更新、不搜索权重。目标标准化尺度按聚合训练集同一规则重算并记录，未用开发数据求尺度。

新增1442102/1442103分别供3701/3702，每种子16世界、健康/受损、仅原四锚点中的index1（switch+0.1）与index2（release+0.1），每种子2112分支，共4224分支；初始及修订共12672，连3验证分支共12675，低于16896。新状态不跨种子共享。原四锚点的早期和较晚恢复已有128状态；本次针对最需衔接的切换/恢复反馈增加64状态，每个最终修订头192状态。

修订后只新增评价`e7_revised_long`两个种子的64回合，与原320开发回合配对；不重跑已成功基线。此后不再开展第二次目标修订。若仍未形成联合积极信号，停止、不补齐其余种子、不生成1443301、不启动eta。

### 完成记录与停止（2026-11-05）

两种子初始/修订均完整结束，共12672研究分支、128源运行、384完整开发评价、6拟合头；研究零跌倒。35878.00研究模拟秒含站立，物理采集/评价阶段墙钟和1267.90秒。另计3验证分支，额度共12675。统计中的一个配对恢复样例独立核对通过，图表完成视觉检查；只修正派生案例图配色及“未恢复优先”的展示规则，没有重新运行物理或统计。没有新的物理资源失败。

修订相对冻结E6的故障速度净收益0.002546 m，故障/恢复航向净收益−0.015092/−0.011126 rad·s、恢复速度−0.000726 m；1/32未恢复，E6为0/32。两个种子都失去航向、都减少故障速度，恢复速度方向不一致。健康质量与删失代价不支持无代价联合主张。按预先边界停止，不扩大五种子、不打开1443301、不启动eta。没有新的确认前冻结；旧E6冻结模型继续暂用，全部新头和超参数原样归档，停止后不再选参。

以下其余命令均在项目根实际成功执行。输出目录已存在，禁止原样重复；复现需改用新目录并相应替换依赖路径。

```powershell
.\.venv-go2\Scripts\python.exe -m research.dna_steering.go2.e7_train collect --out research/dna_steering/results/go2_e7_initial_3702_20261105_01 --world-seed 1442101 --seed 3702 --workers 4
.\.venv-go2\Scripts\python.exe -m research.dna_steering.go2.e7_train fit --out research/dna_steering/results/go2_e7_initial_models_20261105_01 --data 'research/dna_steering/results/go2_e7_initial_{seed}_20261105_01' --seeds 3701 3702
.\.venv-go2\Scripts\python.exe -m research.dna_steering.go2.e7_train evaluate --out research/dna_steering/results/go2_e7_initial_dev_20261105_01 --models research/dna_steering/results/go2_e7_initial_models_20261105_01 --workers 4
.\.venv-go2\Scripts\python.exe -m research.dna_steering.go2.e7_analysis --out research/dna_steering/results/go2_e7_initial_analysis_20261105_01 --inputs research/dna_steering/results/go2_e7_initial_dev_20261105_01
.\.venv-go2\Scripts\python.exe -m research.dna_steering.go2.e7_train collect --out research/dna_steering/results/go2_e7_onpolicy_3701_20261105_01 --world-seed 1442102 --seed 3701 --source e7_long --models research/dna_steering/results/go2_e7_initial_models_20261105_01 --anchor-indices 1 2 --workers 4
.\.venv-go2\Scripts\python.exe -m research.dna_steering.go2.e7_train collect --out research/dna_steering/results/go2_e7_onpolicy_3702_20261105_01 --world-seed 1442103 --seed 3702 --source e7_long --models research/dna_steering/results/go2_e7_initial_models_20261105_01 --anchor-indices 1 2 --workers 4
.\.venv-go2\Scripts\python.exe -m research.dna_steering.go2.e7_train fit --out research/dna_steering/results/go2_e7_revised_models_20261105_01 --data 'research/dna_steering/results/go2_e7_initial_{seed}_20261105_01' 'research/dna_steering/results/go2_e7_onpolicy_{seed}_20261105_01' --seeds 3701 3702 --labels long --method-prefix e7_revised_
.\.venv-go2\Scripts\python.exe -m research.dna_steering.go2.e7_train evaluate --out research/dna_steering/results/go2_e7_revised_dev_20261105_01 --models research/dna_steering/results/go2_e7_revised_models_20261105_01 --methods e7_revised_long --workers 4
.\.venv-go2\Scripts\python.exe -m research.dna_steering.go2.e7_analysis --out research/dna_steering/results/go2_e7_final_analysis_20261105_01 --inputs research/dna_steering/results/go2_e7_initial_dev_20261105_01 research/dna_steering/results/go2_e7_revised_dev_20261105_01
.\.venv-go2\Scripts\python.exe -m research.dna_steering.go2.e7_budget --out research/dna_steering/results/go2_e7_final_analysis_20261105_01 --collections research/dna_steering/results/go2_e7_initial_3701_20261105_01 research/dna_steering/results/go2_e7_initial_3702_20261105_01 research/dna_steering/results/go2_e7_onpolicy_3701_20261105_01 research/dna_steering/results/go2_e7_onpolicy_3702_20261105_01 --evaluations research/dna_steering/results/go2_e7_initial_dev_20261105_01 research/dna_steering/results/go2_e7_revised_dev_20261105_01 --models research/dna_steering/results/go2_e7_initial_models_20261105_01 research/dna_steering/results/go2_e7_revised_models_20261105_01 --validation research/dna_steering/results/go2_e7_validation_20261105_01/validation.json
```

实际产物索引、逐种子/工况、描述区间、效能未启动理由及后续接口见[e7_results.md](e7_results.md)和[e7_handoff.md](e7_handoff.md)。完整代价、失败与删失保留。实际仅做一次在策略采集修订，没有第二次方法修订或确认后调整。
