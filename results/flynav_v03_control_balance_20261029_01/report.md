# FlyNav v0.3 启动平衡续训：新留出场景结果

[研究判断与失败分析](interpretation.md)

2026-10-29。冻结视觉分支，仅用同一教师数据续训动作头32轮；6候选×3种子。
测试使用全新333029–333058基础场景，Parent为相同新场景上的续训前模型。风险预训练指标来自原批，未重新拟合。

## 联合任务指标

| 模型 | 到达 | 碰撞 | 超时 | 停车秒 | Parent到达 | Parent碰撞 | 风险AP(原冻结头) |
|---|---:|---:|---:|---:|---:|---:|---:|
| BioTrainable | 0.133 | 0.489 | 0.378 | 3.73 | 0.044 | 0.011 | 0.9461 |
| BioFrozen | 0.144 | 0.611 | 0.244 | 2.00 | 0.033 | 0.000 | 0.9108 |
| BioScrambled | 0.144 | 0.411 | 0.444 | 4.77 | 0.089 | 0.011 | 0.8711 |
| UnstructuredSmall | 0.133 | 0.689 | 0.178 | 0.47 | 0.078 | 0.078 | 0.9480 |
| LEARNED_spatial | 0.122 | 0.689 | 0.189 | 0.76 | 0.067 | 0.033 | 0.9456 |
| MOMENT | 0.156 | 0.556 | 0.289 | 2.62 | 0.078 | 0.100 | 0.9567 |

完整几何教师参照：到达0.833、碰撞0.000、超时0.167。信息不等同视觉学生，不能当同监督算法优势。
每模型三种子、90个episode行来自30个独立基础场景。低碰撞若伴随永久停车/超时，不算避障成功。
启动修复会让更多机器人实际运动，因此必须同时看碰撞；到达增加不能直接解释成安全性提高。
事后GoalOnly诊断（相同30场景、一次确定性运行，无训练）：到达0.233、碰撞0.767。它检查是否只在可直行场景到达，不用于选参数。

## 场景配对区间

| 比较 | 指标 | 差 | 95%描述区间 |
|---|---|---:|---|
| BioTrainable − Parent_BioTrainable | success | +0.089 | [+0.016, +0.178] |
| BioTrainable − Parent_BioTrainable | collision | +0.478 | [+0.327, +0.633] |
| BioFrozen − Parent_BioFrozen | success | +0.111 | [+0.022, +0.211] |
| BioFrozen − Parent_BioFrozen | collision | +0.611 | [+0.444, +0.767] |
| BioScrambled − Parent_BioScrambled | success | +0.056 | [+0.000, +0.122] |
| BioScrambled − Parent_BioScrambled | collision | +0.400 | [+0.256, +0.556] |
| UnstructuredSmall − Parent_UnstructuredSmall | success | +0.056 | [+0.011, +0.100] |
| UnstructuredSmall − Parent_UnstructuredSmall | collision | +0.611 | [+0.467, +0.744] |
| LEARNED_spatial − Parent_LEARNED_spatial | success | +0.056 | [+0.011, +0.111] |
| LEARNED_spatial − Parent_LEARNED_spatial | collision | +0.656 | [+0.500, +0.795] |
| MOMENT − Parent_MOMENT | success | +0.078 | [+0.022, +0.133] |
| MOMENT − Parent_MOMENT | collision | +0.456 | [+0.267, +0.628] |
| BioTrainable − BioFrozen | success | -0.011 | [-0.033, +0.000] |
| BioTrainable − BioFrozen | collision | -0.122 | [-0.211, -0.056] |
| BioTrainable − BioScrambled | success | -0.011 | [-0.033, +0.000] |
| BioTrainable − BioScrambled | collision | +0.078 | [+0.016, +0.144] |
| BioTrainable − UnstructuredSmall | success | +0.000 | [-0.033, +0.033] |
| BioTrainable − UnstructuredSmall | collision | -0.200 | [-0.322, -0.089] |
| BioTrainable − LEARNED_spatial | success | +0.011 | [+0.000, +0.033] |
| BioTrainable − LEARNED_spatial | collision | -0.200 | [-0.322, -0.089] |
| BioTrainable − MOMENT | success | -0.022 | [-0.056, +0.000] |
| BioTrainable − MOMENT | collision | -0.067 | [-0.139, +0.000] |
| BioTrainable − GoalOnly | success | -0.100 | [-0.233, +0.000] |
| BioTrainable − GoalOnly | collision | -0.278 | [-0.417, -0.167] |

三种子先在场景内平均，500次基础场景配对bootstrap；条件于这批训练、参数与场景，不是跨标本/真实机器人不确定性。

## OOD（同源6场景）

| 模型 | clean | 低纹理 | 遮挡 | 噪声 | 快速障碍 | 丢帧 |
|---|---:|---:|---:|---:|---:|---:|
| BioTrainable | 0.333 | 0.056 | 0.333 | 0.000 | 0.333 | 0.056 |
| BioFrozen | 0.333 | 0.000 | 0.333 | 0.000 | 0.333 | 0.000 |
| BioScrambled | 0.333 | 0.000 | 0.333 | 0.000 | 0.333 | 0.000 |
| UnstructuredSmall | 0.333 | 0.111 | 0.333 | 0.222 | 0.333 | 0.333 |
| LEARNED_spatial | 0.333 | 0.056 | 0.333 | 0.056 | 0.333 | 0.167 |
| MOMENT | 0.333 | 0.111 | 0.333 | 0.056 | 0.333 | 0.222 |

每OOD条件6个基础场景，变体不是新独立样本；完整碰撞、超时、覆盖与轨迹见CSV。

## 校验与成本

| 模型 | 验证启动准确率 | 验证整体准确率 | p50 ms | p95 ms |
|---|---:|---:|---:|---:|
| BioTrainable | 0.681 | 0.831 | 13.14 | 14.50 |
| BioFrozen | 0.708 | 0.834 | 13.04 | 13.79 |
| BioScrambled | 0.681 | 0.843 | 13.17 | 14.50 |
| UnstructuredSmall | 0.667 | 0.835 | 11.55 | 12.20 |
| LEARNED_spatial | 0.667 | 0.818 | 11.92 | 12.97 |
| MOMENT | 0.681 | 0.827 | 12.89 | 13.78 |

续训可变参数均为4,361个动作头系数；视觉/结构分支冻结，参数总量和原输入不变。
时延在所有并行闭环作业结束后，以第一种子和预定前2个clean场景单进程回放，汇合帧p50/p95；包含图像编码与输出，排除渲染、初始化和通信。回放不增加任务样本。
没有加入目标先验、安全层或外部控制覆盖；动作来自训练后的同一网络。

## 关键边界

本批使用额外32轮动作头训练；Parent没有额外优化，因此配对差是整个续训方案的效果，尚未隔离额外训练和样本重权的单独贡献。不能用新旧不同场景的总体率替代Parent配对。
LPLC2和KC记忆是工程/生物启发；真实结构限于LC4。控制结果不证明真实布线独特性。
原正式批的风险、局部多巴胺和未修复BC结果全部保留，联合报告见原结果目录。进一步判断见本目录interpretation.md。

## 实际部署参数口径

| 模型 | 离线风险参数 | 控制风险头/分支 | 动作头/分支 | 双分支实际活跃学习参数 | 单检查点登记参数 |
|---|---:|---:|---:|---:|---:|
| BioTrainable | 2765 | 2765 | 5139 | 7904 | 7126 |
| BioFrozen | 1987 | 1987 | 4361 | 6348 | 6348 |
| BioScrambled | 2765 | 2765 | 5139 | 7904 | 7126 |
| UnstructuredSmall | 2624 | 2624 | 4998 | 7622 | 6985 |
| LEARNED_spatial | 183 | 2156 | 4530 | 6686 | 6517 |
| MOMENT | 2257 | 2257 | 4631 | 6888 | 6618 |

为了保持风险校准，实验使用独立冻结风险网络和经过动作训练的策略网络，分支版本不同；因此实际活跃学习参数不能只报单检查点数。模型固定buffer每份110570个元素，包含身份/统计元数据，前端局部池另有固定支持；不能把该数全部解释为真实突触数。
LEARNED_spatial离线183参数模型与控制时的神经策略/风险适配器分开；其闭环警报使用适配器的工程阈值.5，没有冒称原分类器的校准结果。
BioTrainable风险2765参数，UnstructuredSmall为2624；双网络活跃学习参数分别7904/7622。有效输入秩见deployment_complexity.csv。共享前端仍计算完整LC4/局部池，固定结构未裁剪，当前实现没有显示BIO计算成本优势。

![到达碰撞超时](task_metrics.png)

![同场景父模型与续训轨迹](paired_trajectories.png)

红圈为初始障碍膨胀半径；红箭头为截至Balanced episode结束的障碍位移。动态障碍可能离开初始圆，不能仅据路径与初始圆交叉判断碰撞。

参数口径补充：7,904是影响最终输出的已学习参数，当前代码还加载并计算未使用任务头，Bio两完整模块共14,252个参数元素，另有固定buffer。完整加载规模见deployment_complexity.csv，不能把活跃路径数当总内存/FLOPs。
