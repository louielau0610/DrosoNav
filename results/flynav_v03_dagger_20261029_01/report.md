# FlyNav v0.3：DAgger正式实验报告

本批已完成4轮真实采集—训练—验证、四种DAgger网络及同标签/同优化预算BC-extra、3训练种子和60个全新基础场景的封存测试。以下数字均来自本批实际文件，历史结果仅作背景。

**研究判断：** 同预算比较尚不能支持DAgger稳定改善安全到达；不能以训练loss或动作一致性代替这个结论。 Bio相对本批Parent，到达变化+25.0 个百分点（场景配对95%区间 +16.7 至 +33.9）；碰撞变化-13.3 个百分点（场景配对95%区间 -23.3 至 -3.3）。

Bio DAgger相对BC-extra，到达变化+22.8 个百分点（场景配对95%区间 +15.0 至 +31.7）；碰撞变化-3.3 个百分点（场景配对95%区间 -11.1 至 +3.9）。区间为1000次基础场景配对bootstrap，先在每场景内平均3种子；没有把180条episode当180个独立世界。

## 1. 冻结协议和实际预算

沿用120训练基础组/初始专家数据；每轮轮转40组，4轮beta=.5/.25/.1/0；固定12验证组，最终60新组403029–403088。主机16GB、CPU无GPU，因此在训练前缩减每轮组数和验证/OOD预算，未减少3种子/60新测试组。OOD为同源前12组×5条件，不增加独立样本数。完整约定见[协议](dagger_protocol.md)、[配置](config.json)、[划分](splits.json)。

四DAgger模型共享同种子四学生访问状态的并集，是pooled/ensemble DAgger。BC-extra仅用专家控制轨迹补充同样数量的新标签。双方共享小初态扰动、固定旧/新质量.25/.75和源内启动/其他各半采样，原可训练策略分支及动作头每轮512更新、batch64。风险头排除损失、归一化不重拟合；相机、特征、LC4定义、局部机制和物理接口均沿用。

| 种子 | DA新标签 | BC新标签 | DA共享采样步 | BC采样步 | 每模型更新 | 末轮接管 | 累计分钟 |
|---|---|---|---|---|---|---|---|
| 41 | 57054 | 57054 | 57694 | 57627 | 2048 | 0 | 47.9 |
| 42 | 58311 | 58311 | 58951 | 58897 | 2048 | 0 | 48.3 |
| 43 | 59438 | 59438 | 60078 | 60025 | 2048 | 0 | 45.0 |

这保证新增标签/优化预算相等，不保证交互步数相等；DA共享采样步含四策略总成本，不能算作一条策略的廉价私有数据。初始专家集及已有BC训练成本为双方共有历史成本，未冒充本批新增查询。逐轮成本见[budgets.csv](budgets.csv)，损失/参数变化见[train_curves.csv](train_curves.csv)。

累计分钟为每种子的采集/拟合/轮后验证墙钟时间，不含0轮验证；两个种子并行，不能相加当总墙钟。实际完成60次拟合，每次512步；策略参数变化范数范围1.350–4.244，固定旧数据探针的动作改变比例范围0.0%–7.0%。这些仅证明训练确实执行，任务效果由下表独立测试判断。

## 2. 独立闭环联合终点

| 模型 | 到达 | 碰撞 | 超时 | 停车秒 | 均速m/s | 路径m |
|---|---|---|---|---|---|---|
| Bio DAgger | 28.9% | 50.0% | 21.1% | 2.95 | 0.475 | 3.03 |
| Scrambled DAgger | 15.6% | 43.3% | 41.1% | 5.13 | 0.393 | 2.82 |
| Small DAgger | 35.0% | 39.4% | 25.6% | 3.28 | 0.468 | 3.21 |
| MOMENT DAgger | 27.2% | 46.1% | 26.7% | 3.49 | 0.455 | 2.99 |
| Bio BC-extra | 6.1% | 53.3% | 40.6% | 4.53 | 0.420 | 2.77 |
| Parent Bio | 3.9% | 63.3% | 32.8% | 3.77 | 0.457 | 2.67 |
| Oracle | 78.3% | 0.0% | 21.7% | 2.80 | 0.524 | 4.36 |

学生各180条clean episode=60世界×3种子；Oracle只有60条、可见完整几何，是信息更多的参考。到达/碰撞/超时互斥合计100%，停车是实际速度绝对值<.05m/s的时长，不等同于安全。所有学生测试在线专家查询/接管均为0；Oracle之外，几何标签仅在轨迹完成后用于离线一致性诊断。

![联合终点](figures/outcomes.png)

| 配对差：左−右 | 指标 | 百分点 | 场景95%区间 |
|---|---|---|---|
| Bio DAgger − Bio BC-extra | success | +22.8 | [+15.0, +31.7] |
| Bio DAgger − Bio BC-extra | collision | -3.3 | [-11.1, +3.9] |
| Bio DAgger − Bio BC-extra | timeout | -19.4 | [-28.3, -10.0] |
| Bio DAgger − Parent Bio | success | +25.0 | [+16.7, +33.9] |
| Bio DAgger − Parent Bio | collision | -13.3 | [-23.3, -3.3] |
| Bio DAgger − Parent Bio | timeout | -11.7 | [-21.7, -1.7] |
| Bio BC-extra − Parent Bio | success | +2.2 | [+0.0, +5.0] |
| Bio BC-extra − Parent Bio | collision | -10.0 | [-18.3, -2.2] |
| Bio BC-extra − Parent Bio | timeout | +7.8 | [+0.0, +16.1] |
| Bio DAgger − Scrambled DAgger | success | +13.3 | [+6.1, +21.1] |
| Bio DAgger − Scrambled DAgger | collision | +6.7 | [-1.7, +14.4] |
| Bio DAgger − Scrambled DAgger | timeout | -20.0 | [-29.4, -10.5] |
| Bio DAgger − Small DAgger | success | -6.1 | [-12.2, -0.6] |
| Bio DAgger − Small DAgger | collision | +10.6 | [+3.9, +17.8] |
| Bio DAgger − Small DAgger | timeout | -4.4 | [-11.1, +2.2] |
| Bio DAgger − MOMENT DAgger | success | +1.7 | [-4.4, +8.3] |
| Bio DAgger − MOMENT DAgger | collision | +3.9 | [-3.3, +10.0] |
| Bio DAgger − MOMENT DAgger | timeout | -5.6 | [-13.3, +2.2] |

区间为描述性、未做多重比较校正；不能从区间含0宣称等价。它们反映这3个训练种子下的场景不确定性，不充分估计总体训练种子方差。真实LC4的增量价值需相对Scrambled、MOMENT和Small的联合终点有可重复收益，单个点估计、AP、权重变化或生物命名均不足。

## 3. 学习曲线、选型与数据效率

曲线为固定验证集每轮真实独立学生rollout，横轴分别为累计新增专家标签和真实采样交互步；四DAgger曲线包含共享采样成本。图中3种子平均，完整逐种子数据保存在validation_curves.csv。0轮仅代表本轮新增成本为0，不代表没有历史训练。

![查询/交互学习曲线](figures/learning_curves.png)

![三个种子分别的学习曲线](figures/learning_curves_by_seed.png)

| 模型 | 种子 | 所选轮 | 0轮碰撞/12 | 所选到达/12 | 所选碰撞/12 |
|---|---|---|---|---|---|
| Bio DAgger | 41 | 4 | 9 | 3 | 4 |
| Scrambled DAgger | 41 | 4 | 9 | 4 | 5 |
| Small DAgger | 41 | 4 | 11 | 3 | 5 |
| MOMENT DAgger | 41 | 4 | 9 | 0 | 8 |
| Bio BC-extra | 41 | 4 | 9 | 0 | 7 |
| Bio DAgger | 42 | 4 | 7 | 1 | 7 |
| Scrambled DAgger | 42 | 0 | 4 | 0 | 4 |
| Small DAgger | 42 | 4 | 12 | 0 | 8 |
| MOMENT DAgger | 42 | 4 | 9 | 2 | 8 |
| Bio BC-extra | 42 | 3 | 7 | 1 | 7 |
| Bio DAgger | 43 | 4 | 8 | 2 | 8 |
| Scrambled DAgger | 43 | 0 | 5 | 0 | 5 |
| Small DAgger | 43 | 4 | 8 | 2 | 5 |
| MOMENT DAgger | 43 | 4 | 9 | 2 | 5 |
| Bio BC-extra | 43 | 3 | 8 | 1 | 7 |

选型仅使用验证：碰撞不超过自身0轮，优先到达、再碰撞/超时/停车；保留0轮候选。最终仅测试这个预先选定版本，不用测试回选后续轮。若所选0轮，它的测试结果就是Parent，并非新训练已改善。相同种子、同底层模型且均选0轮的策略只实际重放一次，指标明确复用，见final_complete.json及trace_strategy；这不增加独立证据。

## 4. 恢复、动作对齐与信息缺失

| 模型 | 恢复次数/机会 | 响应秒（可观测数） | 累计转动≥一圈 | 原地转动秒 | flow有效覆盖 |
|---|---|---|---|---|---|
| Bio DAgger | 11/98 | 0.250 (78) | 0.0% | 0.00 | 20.4% |
| Scrambled DAgger | 3/60 | 0.576 (74) | 0.0% | 0.00 | 30.4% |
| Small DAgger | 12/110 | 0.216 (87) | 0.0% | 0.00 | 21.2% |
| MOMENT DAgger | 14/106 | 0.234 (85) | 0.0% | 0.00 | 23.1% |
| Bio BC-extra | 4/62 | 0.403 (78) | 0.0% | 0.00 | 27.4% |
| Parent Bio | 1/65 | 0.634 (88) | 0.0% | 0.00 | 24.3% |
| Oracle | 17/42 | 0.100 (1) | 0.0% | 0.00 | 18.0% |

恢复机会：表面间隙<.45m且有转向；恢复：随后间隙>.65m、目标夹角<.35rad且前速>.25m/s。它是有限的行为代理，零机会不等于失败率100%。一圈指标是累计绝对角位移≥2π，可能包含有用绕障；必须结合原地转动时长与路径看，不能自动当重复闭环绕圈。响应定义为预测1秒内接触后首次低速/转向的实测时间差，已有低速也可满足，故不是纯认知反应时。

| 模型 | 切片 | 动作一致性 | 离线抽样状态数 |
|---|---|---|---|
| Bio DAgger | startup | 74.4% | 1080 |
| Bio DAgger | approach | 63.5% | 973 |
| Bio DAgger | recovery | 39.8% | 98 |
| Bio DAgger | cruise | 47.8% | 581 |
| Scrambled DAgger | startup | 71.3% | 1088 |
| Scrambled DAgger | approach | 58.1% | 1161 |
| Scrambled DAgger | recovery | 12.2% | 115 |
| Scrambled DAgger | cruise | 31.9% | 759 |
| Small DAgger | startup | 76.3% | 1080 |
| Small DAgger | approach | 68.0% | 1082 |
| Small DAgger | recovery | 46.6% | 133 |
| Small DAgger | cruise | 52.1% | 570 |
| MOMENT DAgger | startup | 74.6% | 1080 |
| MOMENT DAgger | approach | 59.7% | 1102 |
| MOMENT DAgger | recovery | 42.5% | 113 |
| MOMENT DAgger | cruise | 55.0% | 547 |
| Bio BC-extra | startup | 75.3% | 1080 |
| Bio BC-extra | approach | 50.7% | 1070 |
| Bio BC-extra | recovery | 1.6% | 122 |
| Bio BC-extra | cruise | 37.5% | 686 |
| Parent Bio | startup | 70.2% | 1088 |
| Parent Bio | approach | 57.1% | 975 |
| Parent Bio | recovery | 0.0% | 88 |
| Parent Bio | cruise | 35.5% | 595 |

切片互斥优先顺序为启动(path<.15m)、接近(gap<.6m)、恢复(偏向目标>.6rad或尚在近障恢复)、巡航；启动停滞会持续留在启动片。离线在每第8个ready状态及全部启动状态查询专家；不是全轨迹准确率，也不是新的训练输入。动作分布与逐轮覆盖见query_action_distributions.csv及training_episode_metrics.csv。

固定训练状态克隆恢复探针共183个，覆盖12个训练基础组：到达103、碰撞15、超时65；额外诊断专家调用16734次，不进入训练标签预算。探针在第20步、每10组抽取，最多再运行160步；提前终止的短轨迹没有该探针，不同策略/种子/轮次的探针也不是独立世界。结论限于这些被采样状态，不代表全部学生状态可救。

队列有一拍延迟：t的标签监督t入队命令，t实际执行的是上一拍命令。日志逐步存观察、学生/教师建议、入队/执行动作与下一世界。若下一拍发生接触，当前新命令已不能改变这一步；immediate_unavoidable只表示这个局部事实，不表示整条轨迹本来无法避免。标签与因果性/延迟的3项专门检查及完整冒烟已通过，未重跑历史静态检查。

教师依赖完整几何和动态障碍真值，学生仅使用过去/当前视觉、目标和合法自身状态；这一可观测性差距仍存在。当前行为数据不足以将“标签隐含不可见状态”和“特征/记忆容量或优化不足”唯一分开；不能把所有失败归结为结构，也不能通过真值输入消除它。

## 5. 全新同源OOD

| 模型 | 条件 | 到达 | 碰撞 | 超时 |
|---|---|---|---|---|
| Bio DAgger | clean | 41.7% | 33.3% | 25.0% |
| Bio DAgger | low_texture | 30.6% | 27.8% | 41.7% |
| Bio DAgger | occlusion | 16.7% | 83.3% | 0.0% |
| Bio DAgger | noise | 47.2% | 27.8% | 25.0% |
| Bio DAgger | fast | 36.1% | 38.9% | 25.0% |
| Bio DAgger | frame_drop | 50.0% | 38.9% | 11.1% |
| Scrambled DAgger | clean | 16.7% | 38.9% | 44.4% |
| Scrambled DAgger | low_texture | 11.1% | 11.1% | 77.8% |
| Scrambled DAgger | occlusion | 5.6% | 83.3% | 11.1% |
| Scrambled DAgger | noise | 13.9% | 47.2% | 38.9% |
| Scrambled DAgger | fast | 13.9% | 41.7% | 44.4% |
| Scrambled DAgger | frame_drop | 22.2% | 41.7% | 36.1% |
| Small DAgger | clean | 58.3% | 16.7% | 25.0% |
| Small DAgger | low_texture | 41.7% | 41.7% | 16.7% |
| Small DAgger | occlusion | 16.7% | 83.3% | 0.0% |
| Small DAgger | noise | 27.8% | 66.7% | 5.6% |
| Small DAgger | fast | 55.6% | 19.4% | 25.0% |
| Small DAgger | frame_drop | 55.6% | 44.4% | 0.0% |
| MOMENT DAgger | clean | 38.9% | 36.1% | 25.0% |
| MOMENT DAgger | low_texture | 44.4% | 8.3% | 47.2% |
| MOMENT DAgger | occlusion | 16.7% | 83.3% | 0.0% |
| MOMENT DAgger | noise | 30.6% | 47.2% | 22.2% |
| MOMENT DAgger | fast | 38.9% | 36.1% | 25.0% |
| MOMENT DAgger | frame_drop | 63.9% | 27.8% | 8.3% |
| Bio BC-extra | clean | 5.6% | 47.2% | 47.2% |
| Bio BC-extra | low_texture | 5.6% | 22.2% | 72.2% |
| Bio BC-extra | occlusion | 0.0% | 83.3% | 16.7% |
| Bio BC-extra | noise | 8.3% | 44.4% | 47.2% |
| Bio BC-extra | fast | 2.8% | 50.0% | 47.2% |
| Bio BC-extra | frame_drop | 13.9% | 41.7% | 44.4% |
| Oracle | clean | 83.3% | 0.0% | 16.7% |
| Oracle | low_texture | 83.3% | 0.0% | 16.7% |
| Oracle | occlusion | 83.3% | 0.0% | 16.7% |
| Oracle | noise | 83.3% | 0.0% | 16.7% |
| Oracle | fast | 83.3% | 0.0% | 16.7% |
| Oracle | frame_drop | 83.3% | 0.0% | 16.7% |

每条件仅12独立基础场景；clean行也只取相同12组。不得与60组clean混合计算退化，或把条件/种子扩成独立样本。OOD不参与选型；模型间场景配对区间见[ood_paired_comparisons.csv](ood_paired_comparisons.csv)，小样本下仅作探索性描述。

## 6. 实际成功/失败轨迹

![真实轨迹与动作](figures/trajectory_examples.png)

按Bio所选策略的种子/场景顺序，取实际存在的首条成功、碰撞和超时，未挑选视觉最优例。圆为初始障碍及机器人半径膨胀区，红箭头为该episode内动态障碍位移；下图为入队速度、实测速度与表面间隙。

| 结果 | 种子/场景 | 轮 | 首次运动秒 | 终点距目标m | 末拍入队/执行 | 轨迹文件 |
|---|---|---|---|---|---|---|
| success | 41/403029 | 4 | 0.30000000000000004 | 0.345 | 4/2 | [JSON](final/trajectories/BioTrainable_DAgger_41_clean_403029.json) |
| collision | 41/403030 | 4 | 0.30000000000000004 | 3.491 | 2/1 | [JSON](final/trajectories/BioTrainable_DAgger_41_clean_403030.json) |
| timeout | 41/403037 | 4 | 0.30000000000000004 | 2.347 | 7/7 | [JSON](final/trajectories/BioTrainable_DAgger_41_clean_403037.json) |

这些是定性定位例而非新的独立验证。所有学生例均无接管；启动时长、接触前一拍动作和末态距离可直接核对。未出现的终点类型不伪造轨迹。

首条成功403029包含动态障碍让开后的直行，不能单凭它证明主动绕障。补充检查全部52条Bio成功轨迹，32条在距目标>1m时有gap<.6m且实测角速率>.2rad/s的近障转向；这只是事后描述，不是因果绕障判据。按种子/场景顺序取首条满足条件的静态成功例41/403031：

![静态近障转向成功](figures/static_turn_success.png)

该例实际路径4.73m、最小观测表面间隙0.065m；详细来源和判据见static_turn_success.json。碰撞例403030在gap降至约.003m时仍执行前一拍动作1，新入队动作2也没有制动；超时例403037在约4秒后停车，16秒末仍距目标2.35m。

## 7. 参数与真实时延

| 模型 | 策略可训参数 | 注册参数总数 | 固定buffer元素 | LC4非零支持 |
|---|---|---|---|---|
| Bio DAgger | 5139 | 7126 | 110570 | 7198 |
| Scrambled DAgger | 5139 | 7126 | 110570 | 7198 |
| Small DAgger | 4998 | 7763 | 110570 | 7198 |
| MOMENT DAgger | 4631 | 7126 | 110570 | 7198 |
| Bio BC-extra | 5139 | 7126 | 110570 | 7198 |

所有策略共享同一图像前端、16维有效性、8×8图像外观和4维合法context。Bio用4维LC4读出与9维局部特征，Scrambled置换空间/方向对应；Small使用64维q的64→8→13人工MLP，MOMENT用固定LC4响应的双侧均值/位置矩。各自13维表征加有效性，拼接当前与块内过去均值，再由126→32→9动作头分类。输入/架构不同，因此这里只是相近容量对照，不称严格等计算量。

注册模块保留未用于决策的risk head，以及部分对照中不用的LC4/局部分支；固定buffer包含真实结构和元数据，不全是参与运算的连接。上述策略参数排除了风险头且遵循架构冻结状态。MOMENT仍从固定LC4响应计算低维统计，不能称为完全不接触LC4的消融；Scrambled同时改变空间对应和局部方向组织，不能独立定位某一LC4边的作用。未宣称生物网络复杂度更低。

| 模型 | ready帧 | 端到端p50/p95 ms | 渲染p50 | 编码p50 | 策略p50 |
|---|---|---|---|---|---|
| Bio DAgger | 116 | 12.99/13.85 | 3.26 | 8.46 | 1.16 |
| Scrambled DAgger | 110 | 12.70/13.47 | 3.22 | 8.36 | 1.11 |
| Small DAgger | 252 | 14.83/15.87 | 3.77 | 10.36 | 0.63 |
| MOMENT DAgger | 242 | 15.50/17.06 | 3.81 | 10.54 | 1.17 |
| Bio BC-extra | 213 | 17.11/20.61 | 4.20 | 11.45 | 1.54 |

时延在训练/并行测试结束后单进程CPU、线程1，用seed41的首2个测试世界测量；逐帧测量区间从图像渲染到视觉前端、合法context、策略命令生成，不含World.step物理推进/教师/写盘。它是仿真软件端到端命令时延，不含真实相机/驱动/通信。只加载一个动作网络；历史时延另加载风险网络，不能据此宣称DAgger本身加速。每模型实际帧数不同，见latency_frames.csv。

## 8. 研究决策与交付

本轮继续限定二维仿真，不进入ROS2/Gazebo或真实硬件。多巴胺/PPL1分支保持冻结；不重复静态LC4/固定LPLC2。下一批优先比较固定恢复状态分层采样，保持网络/观测/物理接口与标签、优化预算相同；检验采样覆盖后再决定是否需要跨块记忆。

现有启动平衡规则下，新增恢复标签对总抽样质量的贡献仅1.5%–4.4%，见recovery_sampling_coverage.csv；这是新增数据部分，不含旧数据中的恢复状态。Bio测试恢复片一致性39.8%、恢复事件11/98，支持先定位恢复监督不足；183个教师克隆探针只成功103个，故教师可行性也不能假定。详见[最终研究判断](interpretation.md)与[下一步决策](../../research/flynav_v03/dagger_next_steps.md)。

本批没有把传统监督训练改称多巴胺机制；DAgger使用AdamW解决状态分布偏移。PPL1-like局部调制的历史负结果原样保留。真实MaleCNS部分限于LC4结构/身份与计数，LPLC2、视觉映射和动作读出仍是工程抽象，未声称生物实验或连接组机制已经被证实。

复现见[execution.md](execution.md)。源码快照、环境、配置、PT权重、全部采集特征NPZ、逐步查询和轨迹都保存在本目录；teacher_queries_<seed>.csv为流式分种子表，不额外复制巨型合并文件。完整最终结果在episode_metrics.csv，逐场景区间在summary.csv/paired_comparisons.csv。
