## 当前执行（2026-10-29）

用户已要求读取 Sol High 交接并推进实验。正式神经批为 `results/flynav_v03_20261029_01/`，正式多巴胺批为 `results/flynav_v03_dopamine_20261029_01/`。执行补充协议在 `research/flynav_v03/formal_protocol.md`；当前状态依实际权重、曲线和最终报告更新。以下为启动前的历史交付状态。

## 当前状态与用户最新分工（2026-10-29）

核心代码、架构、训练设计和研究决策已交付，[执行交接](../research/flynav_v03/sol_high_handoff.md)供 Sol High 使用。[多巴胺机制决策](../research/flynav_v03/dopamine_research_decision.md)已补充；当前无真实 KC/PPL101/MBON11 子图，新增记忆层是工程代用。梯度训练与非梯度局部塑性均有可运行核心，前者保留为比较基线。

M0 完成；M1/M2 完成核心实现与必要检查；M3/M4 仅工程冒烟；M5 正式效果结论尚待执行。最新[多巴胺冒烟](../results/flynav_v03_dopamine_20261029_smoke02/report.md)只含 3 训练 episode 和 2 个独立测试场景，不能证明方法优势。正式大批由用户安排 Sol High 执行。

# 唯一活跃主线：FlyNav v0.3

生效日期：2026-10-29。执行规格：工作区根目录 `FLYNAV_V03_CODEX_MAINLINE_PROMPT.md`。

研究目标：训练 MaleCNS 结构启发的视觉—运动网络，在共同因果视觉输入和相称预算下测量数据效率、泛化、碰撞率、目标到达与实际计算开销。BIO 胜出不是预设结论。

本轮连续执行 M0 主线切换、M1/M2 可训练网络与必要校验、M3 风险预训练、M4 行为克隆及二维闭环、M5 配对比较和失败分析。合理工程参数由本轮选择并记录；旧任务停止规则不限制新用户授权。

入口：[FlyNav v0.3](../research/flynav_v03/README.md)、[架构](../research/flynav_v03/architecture.md)、[协议](../research/flynav_v03/protocol.md)。当前 M0 已完成，其他里程碑以实际运行记录为准。

继承 `research/flynav_v01/` 的图像光流、工程柱投影、L0/L2、LEARNED-spatial；真实 LC4 来源为 `results/spatial_visuomotor_20261028_02/b_01/`。q 是解剖柱代理而非视角，DN 计数无已知兴奋/抑制符号；LPLC2 属生物启发，投影与策略属工程设计。

LC4 静态分解、固定 LPLC2、旧拓扑/损伤/学习、全脑 LIF 均为非活跃历史资产，不重跑、不覆盖。v0.2 matched 不是部署输入。

原主线完整保存于[切换前快照](mainline_before_flynav_v03_20261029.md)。旧引用 `docs/independent_function_reorientation.md` 和 `docs/frozen_routes.md` 在当前副本缺失，不虚构其内容；沿用现存 AGENTS 和历史报告的证据边界。
