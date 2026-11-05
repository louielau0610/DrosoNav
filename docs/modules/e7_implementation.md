# E7 实现索引

路径相对项目根。执行状态与数值以 [E7协议](../../research/dna_steering/e7_protocol.md)、最终报告与交接为准。E0–E6 源码、模型和旧结果保持原样；新增代码只在独立 E7 模块。

| 代码位置 | 职责 |
|---|---|
| research/dna_steering/go2/e7_control.py:16 actor_for | 新头种子按位置映射旧E6/E5/3301干线；新头覆盖权重，复用action-only执行逻辑 |
| research/dna_steering/go2/e7_control.py:27 simulate | 6.4秒真实闭环；仅传观测给actor，离线查询时刻捕获完整快照；保存上一拍真实命令、目标、身体、命令、滤波活动、效能与激励 |
| research/dna_steering/go2/e7_control.py:79 evaluation_worker | 每个方法/种子/世界/健康状态独立存完整轨迹 |
| research/dna_steering/go2/e7_control.py:88 evaluate | 单4进程池评价、世界/协议、回合表、物理时间及墙钟台账 |
| research/dna_steering/go2/e7_train.py:18 branch_cost | 候选100毫秒后交给冻结策略，续跑至6.4秒；同时返回1.5秒短前缀与完整尾段八列代价 |
| research/dna_steering/go2/e7_train.py:52 branch_worker | 健康/受损源运行及四个完整快照，33候选同起点分支 |
| research/dna_steering/go2/e7_train.py:75 collect | 新训练世界与物理数据采集；支持明确选择原锚点，分支、源运行、站立分别计账 |
| research/dna_steering/go2/e7_train.py:114 dataset | 从指定批次读取种子内状态、43维特征及分项物理代价 |
| research/dna_steering/go2/e7_train.py:127 objective | 故障/恢复航向及速度的标准化minimax遗憾；与E6零偏移速度约束不同 |
| research/dna_steering/go2/e7_train.py:135 fit | 固定12隐藏、600更新、最终检查点；新种子不混用学生状态；训练归一化与目标尺度落盘 |
| research/dna_steering/go2/e7_train.py:178 main | collect/fit/evaluate CLI，所有物理/模型输出必须写新目录 |
| research/dna_steering/go2/e7_analysis.py:11 analyze | 合并相同世界、不同方法的已存评价；自身健康配对、恢复删失、按种子/工况统计与两轴描述区间；核对一个恢复样例 |
| research/dna_steering/go2/e7_analysis.py:92 plot_summary | 六项开发图，种子点与均值并列 |
| research/dna_steering/go2/e7_analysis.py:113 plot_cases | 三类工况优先未恢复、否则最大配对恢复距离的案例；跨子图一致配色，完整身体响应及逐腿命令/实际滤波活动图 |
| research/dna_steering/go2/e7_budget.py:8 summarize | 从明确列出的完成批次汇总分支、源运行、评价、拟合、模拟秒数与验证预算；不扫描旧阶段、不运行物理 |

## 数据契约

- branches/NNN.npz：每锚点健康状态的`aI_zH_x`为43维；`_short`/`_long`为33×8数组，列为总航向、总速度、故障航向、故障速度、恢复航向、恢复速度、跌倒、实际模拟秒数。短前缀不额外记为物理分支。
- sources/NNN_H.npz：源策略完整6.4秒轨迹；source_episodes.csv记录源回合。anchors.csv中的环境标签只供离线训练组织与诊断。
- models/<method>/<seed>.npz：mean/std、w1/b1、w2/b2；43→12→33；action最后8通道恒零。上一拍为上一次20毫秒调用的实际输出，非候选编号。
- traces/<method>/<seed>/NNN_H.npz：完整评价轨迹；H为0健康、1受损。效能、滤波活动及世界真值用于诊断，action决策头不读取效能，actor接口不接收世界或未来目标日程。
- trace.time为区间终点；observation/previous/raw/target/action/correction/eta/excitation对应time−0.02的起点，body/error/speed_error/filtered/fall为执行后终点，误差相对区间起点目标；未来响应预测须保留此因果对齐。
- 分析表中的`run`指向轨迹所属评价批次，因此修订只评价新方法，可复用同世界旧比较回合，避免重复物理。
- 所有E7区间在当前开发阶段均为描述性95%；没有自动继承E6的六项主要检验。若进入确认，必须先更新具体冻结协议。

CLI入口为`python -m research.dna_steering.go2.e7_train`与`python -m research.dna_steering.go2.e7_analysis`。实际成功命令写入E7协议与交接，不复跑已完成采集。

本轮已停止：12672研究分支、384评价回合、6拟合头；修订仍只有取舍，未打开1443301。旧E6暂用，E7头归档。具体停止和成本见最终报告，不由分析器自动宣称联合成功。
