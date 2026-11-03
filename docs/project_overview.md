# S/P与Go2：项目概览

唯一主线是S/P在三维Go2中的控制、效能辨识与招募。旧项目已删除，仅有[冻结摘要](frozen_directions.md)，默认无需阅读。

## 当前结果

- **Go2基线完成。** 三方法×三种子，1200次示范拟合+16轮闭环搜索；有限预算方向增量，速度优势未稳定建立，转向过渡仍有瓶颈。[基线报告](../research/dna_steering/transfer_report_20261103.md)。
- **辨识完成。** 52,656条短分支：瞬时重叠、时间互补，接触/执行器影响效能；有界跨腿替代多数可行并有失败。[完整报告](../research/dna_steering/results/go2_sp_identification_20261103_01/report_zh.md)。
- **TER为候选。** 3,680参数效能头、成熟结果局部RLS、有界招募及126条新分支；未完成完整序列模型、跨状态快适应或闭环训练。[设计与结果](../research/dna_steering/temporal_recruitment_research_20261103.md)。

## 模块

数据流：任务/测量 → 独立S/P网络 → 滤波/足轨迹 → IK/PD/公共姿态低层 → MuJoCo → 接触/身体结果。

| 位置（相对research/dna_steering） | 责任 |
|---|---|
| policy.py、statistics.py | 当前网络与配对区间，无旧平面依赖 |
| go2/control.py、run.py | 模型、物理、解码与回合 |
| go2/experiment.py、replay.py | 训练、权重、确认与重放 |
| go2/identification*.py | 快照、配对探针、替代与分析 |
| go2/temporal_*.py | 候选机制及有限实验 |
| results/go2_engineering_20261102_03 | 最终公共平台 |
| results/go2_comparison_20261103_01 | 9模型、示范、确认与轨迹 |
| results/go2_sp_identification_20261103_01 | 辨识数据、失败、分析及报告 |
| results/go2_temporal_mechanism_20261103_01 | 效能头、分支与结果 |

重复源码副本已删除，执行使用规范源码；当前物理记录与权重保留。提取前后9模型递归输出及一个6.4秒物理回合完全一致。

## 工作入口

[运行](../research/dna_steering/go2/README.md)；[控制实现](modules/go2_implementation.md)/[原理](modules/go2_principles.md)；[辨识实现](modules/sp_identification_implementation.md)/[原理](modules/sp_identification_principles.md)；[TER实现](modules/temporal_recruitment_implementation.md)/[原理](modules/temporal_recruitment_principles.md)。

目标速度/航向只进入高层；自由基座无外部支撑。当前均为仿真。低P不证明结构缺陷，反冲不等于净推进，配对校准不等于在线适应。下一步先修训练，再检验新机制。

代码、接口和结果状态变化同步概览与模块文档；校验只针对实际风险。
