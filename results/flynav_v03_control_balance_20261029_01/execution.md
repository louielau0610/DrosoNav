# 启动平衡续训执行

2026-10-29。原神经批的验证分层诊断发现：多个候选整体动作准确率约82%，首个有效观测却预测停车，教师对应标签从不停车。保留原批；按 balance_protocol.md 固定一次续训，没有搜索比例/学习率或改变结构以求BIO胜出。

继承 `results/flynav_v03_20261029_02` 的风险和动作模型以及原教师数据；冻结全部视觉/结构分支，仅动作头4361参数接受32轮额外训练。六候选、三种子；验证两组平衡CE选checkpoint。原始冻结风险头保留，不重新拟合风险。18个新动作检查点与18个Parent副本分开保存。

测试新种子333029–333058，与训练、验证、前两轮测试种子不重叠。先运行BioTrainable三个种子，再恢复完整4进程评价，已完成的确定性场景不重复计数。主新模型做30clean+五种OOD各6同源场景；Parent仅做共同30clean；Oracle使用同一新场景，明确几何信息优势。完整输出1680条episode指标，统计独立单位是基础场景而不是帧或训练种子。

所有并行评价结束后，预定第一种子/前2个clean场景进行单进程端到端时延回放，输出 isolated_latency.csv / isolated_latency_frames.csv。此回放不加入任务成功统计。

观察到多候选相近到达率后，追加一次共同30clean场景GoalOnly冻结控制，见 goal_only.csv；不改模型、不搜索参数，明确属于事后贡献诊断。没有把它隐入预登记主比较。

完整命令：

```
py -3 -B -m research.flynav_v03.balance --source results/flynav_v03_20261029_02 --out results/<new_balance_directory>
py -3 -B -m research.flynav_v03.parallel_evaluate --out results/<new_balance_directory> --workers 4
py -3 -B -m research.flynav_v03.parallel_evaluate --timing --out results/<new_balance_directory>
py -3 -B -m research.flynav_v03.goal_only --out results/<new_balance_directory>
py -3 -B -m research.flynav_v03.balance_report --out results/<new_balance_directory> --source results/flynav_v03_20261029_02
```

使用单线程BLAS/OMP、Python3.12及研究环境版本。主机16GB内存，评价最大4进程；未并行启动其他大评价池。新代码以Delivery快照为最终版本，初始训练源码code/保留；图只从保存数据重绘，不重新训练。
