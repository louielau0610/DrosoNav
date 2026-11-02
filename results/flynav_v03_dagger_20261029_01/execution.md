# DAgger执行记录

2026-10-29启动，跨午夜继续运行；目录日期标识冻结协议/启动日期。

M0：阅读用户规格与上批实际报告/实现，冻结dagger_protocol.md/config.json。CPU无GPU、16GB，预先限定每轮40训练组、12验证组、OOD同源12组；最终60新组与3种子保留。四DAgger共享标签并集，BC-extra逐轮匹配新增标签/更新。

M1：新增collect/train/run/evaluate/report。3项针对性检查通过：学生动作与教师标签隔离/一拍队列、精确有效标签额度与块标记、因果前缀采样与划分。没有重跑历史测试或静态实验。新增离线评测路径在冒烟验证世界实际运行，160步学生轨迹与25条事后标签，无在线专家查询。

M2：results/flynav_v03_dagger_20261029_smoke已完成两轮Bio/Small/BC-extra、4训练/2验证组、单种子。保存真实成功/失败采集例并明确接管身份；全部拟合参数有变化，策略输出有变化，BC标签严格等额、最后一轮接管0。最终测试未使用。

M3：正式4轮/3种子训练已完成（2026-10-30 01:23前后）。每轮四模型×40学生rollout、等额专家轨迹补充、五模型各512 AdamW更新，3种子41/42/43、两进程，线程各1。原始查询/特征/逐步轨迹/每轮权重按种子保存。模型选型只看验证碰撞约束与到达。

M4：training_complete.json生成后自动开放最终60世界，已完成独立学生/Oracle参考及同源OOD测试，共2100条真实episode、无测试复用。随后仅单进程时延与只读结果报告，不再改参数。M5已生成中文报告、配对区间、逐种子/交互学习曲线及真实轨迹图，并完成图像检查。

## 复现命令

在工程根目录使用新目录名，以下命令按顺序执行；任何阶段失败先处理该失败，不消费缺失权重。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:PYTHONIOENCODING='utf-8'
py -3 -B -m unittest research.flynav_v03.dagger_tests -v
py -3 -B -m research.flynav_v03.dagger_run --stage init --out results/flynav_v03_dagger_new
py -3 -B -m research.flynav_v03.dagger_run --stage train --out results/flynav_v03_dagger_new
py -3 -B -m research.flynav_v03.dagger_evaluate --out results/flynav_v03_dagger_new
py -3 -B -m research.flynav_v03.dagger_evaluate --out results/flynav_v03_dagger_new --timing
py -3 -B -m research.flynav_v03.dagger_report --out results/flynav_v03_dagger_new
```

## 文件责任

config.json/world.json/splits.json为冻结条件；code为训练启动时源码，新增评测/报告源在实际运行前补入，已有训练源不覆盖。checkpoints含每轮及selected PT状态；data为逐episode可用视觉输入和专家动作；teacher_queries_<seed>.csv是逐决策标签及动作/后继状态表。episode_metrics_<seed>.csv为训练/验证，episode_metrics.csv专指最终测试；final/trajectories为最终轨迹。相同种子同底层模型且选0轮的策略可复用确定性测试，保留trace_strategy与aliases，不能算额外独立样本。

时延单独运行一个动作网络，逐帧从render到动作命令；排除教师、World.step推进及落盘。采集日志的latency不是这个口径。历史双网络时延不能直接作为DAgger速度对比。

## 最终实际成本与收尾

两臂各174803条新增监督标签，合计349606次训练专家调用；固定恢复探针另16734次，最终事后离线动作注释42064次，Oracle参考11164次，后者均未进入训练或学生动作。DA学生采样1920条episode/176723步，BC-extra1746条/176549步。验证900条指标中36条0轮BC-extra与Bio确定性复用，最终测试2100条全部真实运行。计数不是独立世界数。

新增源码快照含dagger模块及25个未改动的v0.1共享前端/配置依赖，原始结构输入保留在配置记录的历史路径。模型/训练/选型在最终测试后未改变；测试后仅补充报告生成、恢复采样质量分析及静态成功轨迹描述，没有新rollout或参数选择。五张科学图已人工查看，文本路径改用可解析的正斜线。3项针对性检查通过，未重跑历史测试。

M0–M5全部完成。后续研究决策见interpretation.md，当前结束于报告，不自动开启新的采样配方实验。
