# 唯一活跃主线：FlyNav v0.3

状态：2026-10-29，首批正式训练、强基线、多巴胺控制和二维闭环已执行，另完成一次验证驱动的启动平衡续训。全部原始结果、失败和修正保留。

**当前结论：尚未建立真实MaleCNS先验的额外任务价值，也未获得可靠避障。** 离线BioTrainable AP=.9461，与UnstructuredSmall=.9480相近、低于MOMENT=.9567。多巴胺与冻结到达均6.7%。启动续训后Bio在全新场景到达13.3%、碰撞48.9%，虽高于其Parent到达4.4%，仍低于事后GoalOnly到达23.3%的点估计；不能以低碰撞/权重变化冒充学习成功。

## 正式入口

- [工作区总报告](../../../FLYNAV_V03_EXPERIMENT_REPORT_20261029.md)
- [原神经/多巴胺完整结果](../results/flynav_v03_dopamine_20261029_01/report.md)
- [新留出场景续训/Parent比较](../results/flynav_v03_control_balance_20261029_01/report.md)与[研究判断](../results/flynav_v03_control_balance_20261029_01/interpretation.md)
- [可运行代码](../research/flynav_v03/README.md)、[实现索引](../research/flynav_v03/implementation.md)、[原则](../research/flynav_v03/principles.md)

## 已完成的实际预算

风险840视频/420独立组、10候选×3种子；BC九策略×3种子及30场景子集；局部塑性3×120训练episode与完整重放控制；启动续训六候选×3种子。共5190条episode指标，含360条等价控制轨迹复用。独立单位是基础场景，不是指标行、帧或训练种子。

风险仅在 `results/flynav_v03_20261029_01` 拟合一次。几何教师预测遗漏到达终止语义，已在任何神经测试前修正，原数据保留；有效教师/神经控制批为 `_02`。续训目录 `flynav_v03_control_balance_20261029_01` 使用全新30场景，与各Parent配对。多巴胺位于 `flynav_v03_dopamine_20261029_01`。

## 下一项研究

优先同预算DAgger，在学生访问的训练状态采集专家动作，补足启动、转向恢复和目标接近。保持真实先验/置换/人工预算一致；稳定基础策略后才研究多巴胺残差适应，并使用新的未用场景评价。当前不进入ROS2/Gazebo或硬件扩展，不追加静态LC4或固定LPLC2寻优。

真实结构限于LC4 K、DN计数和身份；q不是相机角度，DN计数不是已知兴奋/抑制符号。LPLC2为生物启发，KC/PPL1/MBON与视觉/动作接口为工程代用。局部可塑性未模拟真实PPL1脉冲或取得真实MB连接。

旧路线与旧授权状态保存于[静态/早期主线快照](mainline_before_flynav_v03_20261029.md)及[本次正式结果前快照](mainline_before_v03_formal_results_20261029.md)。历史停止规则不覆盖当前v0.3授权。
