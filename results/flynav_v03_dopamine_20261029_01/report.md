# FlyNav v0.3 首批正式训练与闭环结果

[研究判断与失败分析](interpretation.md)

2026-10-29。结果来自保存的实际训练、权重和轨迹；三训练种子不是三个生物个体。
多巴胺记忆层为工程代用；真实连接组来源限于 LC4 K/DN。完整控制参数、剂量和来源见配置与执行记录。

## 多巴胺闭环（clean）

| 模型/控制 | 到达 | 碰撞 | 超时 | 停车s | 平均速度 | p50均值ms |
|---|---:|---:|---:|---:|---:|---:|
| paired | 0.067 | 0.933 | 0.000 | 0.20 | 0.616 | 12.16 |
| frozen | 0.067 | 0.933 | 0.000 | 0.20 | 0.616 | 11.99 |
| no_dopamine | 0.067 | 0.933 | 0.000 | 0.20 | 0.616 | 11.99 |
| time_shifted | 0.067 | 0.933 | 0.000 | 0.20 | 0.613 | 11.96 |
| no_eligibility | 0.067 | 0.933 | 0.000 | 0.20 | 0.616 | 11.99 |
| MatchedGradient | 0.078 | 0.922 | 0.000 | 0.20 | 0.599 | 12.01 |
| LC4ScrambledReplay | 0.067 | 0.933 | 0.000 | 0.20 | 0.616 | 11.90 |
| MOMENTReplay | 0.067 | 0.933 | 0.000 | 0.20 | 0.616 | 11.89 |
| quarter | 0.078 | 0.922 | 0.000 | 0.20 | 0.614 | 11.94 |

## 神经行为克隆（clean）

| 模型 | 到达 | 碰撞 | 超时 | 停车s | p50均值ms |
|---|---:|---:|---:|---:|---:|
| Oracle | 0.700 | 0.000 | 0.300 | 4.09 | 11.02 |
| BioTrainable | 0.011 | 0.044 | 0.944 | 15.11 | 14.48 |
| BioFrozen | 0.000 | 0.011 | 0.989 | 15.87 | 15.87 |
| UnstructuredSmall | 0.011 | 0.100 | 0.889 | 14.31 | 13.60 |
| BioScrambled | 0.022 | 0.044 | 0.933 | 14.69 | 15.53 |
| NoLC4 | 0.000 | 0.022 | 0.978 | 15.67 | 14.76 |
| NoLocalInhibition | 0.011 | 0.044 | 0.944 | 15.02 | 15.50 |
| MOMENT | 0.044 | 0.189 | 0.767 | 11.89 | 15.15 |
| L2_fixed | 0.000 | 0.011 | 0.989 | 15.85 | 13.64 |
| LEARNED_spatial | 0.022 | 0.044 | 0.933 | 14.53 | 13.23 |

Oracle 使用几何全状态，BC 使用教师动作，多巴胺只用接触反馈；三者的成绩是工程能力参照，不是同监督信息比较。
同数据 MatchedGradient 共享 KC/动作支持与接触来源，但使用2秒回报及32轮重放，不能把差值纯归因为生物规则。

## 风险预训练（单视频 natural）

| 模型 | AP种子均值 | AUROC | Brier | 整段负例任意报警 |
|---|---:|---:|---:|---:|
| BioTrainable | 0.9461 | 0.9399 | 0.1005 | 0.731 |
| BioFrozen | 0.9108 | 0.9025 | 0.1327 | 0.717 |
| BioScrambled | 0.8711 | 0.8876 | 0.1452 | 0.836 |
| UnstructuredSmall | 0.9480 | 0.9537 | 0.0866 | 0.494 |
| NoLC4 | 0.9482 | 0.9415 | 0.1000 | 0.781 |
| NoLocalInhibition | 0.9501 | 0.9464 | 0.0984 | 0.669 |
| MOMENT | 0.9567 | 0.9534 | 0.0894 | 0.722 |
| MASK-only | 0.6225 | 0.6351 | 0.2467 | 0.264 |
| L2_fixed | 0.8659 | 0.8530 | 0.1645 | 0.433 |
| LEARNED_spatial | 0.9456 | 0.9496 | 0.0911 | 0.619 |

matched历史AP不能与本表直接当增益比较。LEARNED_spatial保留原模型/目标，输入和求解器预算不同；主人工预算比较为UnstructuredSmall。

## 主要配对区间

| 比较 | 指标差 | 95%描述区间 |
|---|---:|---|
| paired − frozen / success | +0.000 | [+0.000, +0.000] |
| paired − frozen / collision | +0.000 | [+0.000, +0.000] |
| paired − time_shifted / success | +0.000 | [+0.000, +0.000] |
| paired − time_shifted / collision | +0.000 | [+0.000, +0.000] |
| paired − MatchedGradient / success | -0.011 | [-0.033, +0.000] |
| paired − MatchedGradient / collision | +0.011 | [+0.000, +0.033] |
| paired − LC4ScrambledReplay / success | +0.000 | [+0.000, +0.000] |
| paired − LC4ScrambledReplay / collision | +0.000 | [+0.000, +0.000] |
| paired − MOMENTReplay / success | +0.000 | [+0.000, +0.000] |
| paired − MOMENTReplay / collision | +0.000 | [+0.000, +0.000] |
| BioTrainable − BioFrozen / success | +0.011 | [+0.000, +0.039] |
| BioTrainable − BioFrozen / collision | +0.033 | [+0.000, +0.078] |
| BioTrainable − BioScrambled / success | -0.011 | [-0.039, +0.000] |
| BioTrainable − BioScrambled / collision | +0.000 | [-0.033, +0.033] |
| BioTrainable − UnstructuredSmall / success | +0.000 | [+0.000, +0.000] |
| BioTrainable − UnstructuredSmall / collision | -0.056 | [-0.100, -0.011] |
| BioTrainable − LEARNED_spatial / success | -0.011 | [-0.039, +0.000] |
| BioTrainable − LEARNED_spatial / collision | +0.000 | [+0.000, +0.000] |

三种子先在基础场景内平均，500次按独立场景配对bootstrap；clean为30场景，OOD每条件6个同源场景，区间是描述性而非多重性校正。
权重相同的 frozen/no-DA/no-eligibility 复用确定性轨迹，episodes.csv明确标记；复用不增加独立样本数。

## 图像条件化

| 控制 | 目标读出下降 | 其他线索下降 | 选择性差 | 剂量 |
|---|---:|---:|---:|---:|
| paired | 0.6221 | 0.5460 | 0.0762 | 0.20 |
| frozen | 0.0000 | 0.0000 | 0.0000 | 0.20 |
| no_dopamine | 0.0000 | 0.0000 | 0.0000 | 0.00 |
| time_shifted | 0.1388 | 0.1218 | 0.0170 | 0.20 |
| no_eligibility | 0.0000 | 0.0000 | 0.0000 | 0.20 |
| backward | 0.0000 | 0.0000 | 0.0000 | 0.20 |

## 数据效率

| 系统/模型 | 训练场景 | 到达 | 碰撞 |
|---|---:|---:|---:|
| neural_BC/BioTrainable | 30 | 0.033 | 0.767 |
| neural_BC/BioTrainable | 120 | 0.011 | 0.044 |
| neural_BC/BioScrambled | 30 | 0.033 | 0.700 |
| neural_BC/BioScrambled | 120 | 0.022 | 0.044 |
| neural_BC/UnstructuredSmall | 30 | 0.000 | 0.000 |
| neural_BC/UnstructuredSmall | 120 | 0.011 | 0.100 |
| local_LTD/paired | 30 | 0.078 | 0.922 |
| local_LTD/paired | 120 | 0.067 | 0.933 |

神经BC两组匹配优化步数，但都继承相同风险预训练；多巴胺组是实际30与120次在线接触经历，交互步数不相等。不能合并为同预算数据效率曲线。

## OOD到达率

| 模型 | clean同6场景 | low_texture | occlusion | noise | fast | frame_drop |
|---|---:|---:|---:|---:|---:|---:|
| paired | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| frozen | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| MatchedGradient | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| BioTrainable | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| BioFrozen | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| BioScrambled | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| UnstructuredSmall | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| LEARNED_spatial | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.056 |
| Oracle | 0.833 | 0.833 | 0.833 | 0.833 | 0.667 | 0.833 |

OOD与同源6个clean场景比较；局部学习在这6个clean场景也到达0，存在地板效应，不能从30场景总体值推断其OOD损失。
![任务表现与饱和](performance.png)
![条件化与风险训练](conditioning_and_training.png)
![首个成功碰撞停滞案例](trajectory_cases.png)

## 限制与完整文件

OOD、数据效率、代价、预警和失败例见补充分析与各CSV。路径效率使用直线下界，未计算标准SPL。
时延为图像数组到输出，包含共享前端与推理，排除渲染/初始化/通信；CPU单线程作业并行运行，数值受共享主机负载影响。
合成球体视觉、有限二维场景、固定目标先验、小位移LK以及尚未整段校准的风险警报限制泛化。
本批没有真实KC/PPL101/MBON11子图、真实机器人或全脑动力学证据，不将行为收益归结为两枚真实多巴胺细胞。

后续启动平衡续训及全新留出场景的Parent比较见 [续训报告](../flynav_v03_control_balance_20261029_01/report.md)。旧30测试场景的前2个曾出现在工程冒烟中；本批未按这些场景调参，新续训测试30场景则全部独立新生成。
