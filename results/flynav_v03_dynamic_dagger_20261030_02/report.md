# FlyNav v0.3 Dynamic Obstacle Curriculum DAgger 正式报告

本批完成三训练策略×四架构×三种子，36模型各2048更新，共73728实际优化步；120新训练基础世界、24固定验证世界、180新主测试世界（六类各30），另12个运动关键反事实世界、8类同源小样本OOD。实际执行9060条评价episode、11268条策略指标行，学生在线教师查询/接管均0。全部统计来自本目录；历史报告仅作背景。

同架构同种子若多个训练臂最终都选r0，逐张量核实权重相同后只执行一次确定性评价，其他组显式引用；evaluation_aliases.json和逐行trace_strategy/evaluation_reused_from记录真实轨迹来源，replayed_this_group=0不产生额外交互成本或独立样本。未复制伪造新轨迹，所有组仍在完全相同世界比较。

**主结论：工程目标未达到；到达率统计改善且碰撞区间满足非劣约束：否。** Bio Curriculum−Mixed到达-3.5个百分点 [-5.6, -1.3]；碰撞+2.2个百分点 [-0.4, +4.8]。预定目标为到达点增至少10个百分点、碰撞95%上界≤+5；小于该目标的效应与不确定性另见区间，不用“未显著”宣称等价。

## 1. 原系统能力与实际扩展

原环境约1/3种子有一物体以0.12m/s横移，fast仅速度翻倍；其余物体静态，旧教师已做2.4秒恒速外推。本轮不是从纯静态首次加入动态。纹理随机化限于障碍表面相位，背景墙纹理形式仍沿用旧实现，不能将本批外推为任意背景泛化。新增接近/斜接近、横穿、同向超越、平滑转向变速、多个移动障碍，并保留静态。速度峰值为机器人0.7m/s的easy0.2–0.4、medium0.4–0.7、hard0.7–1.0倍；转向/变速有界、位置连续，无接触时自动避让。真实接触用5×0.02秒相对扫掠线段。

旧Standard在这些新物理世界上的实际迁移成绩见PriorStandard行；其训练预算/教师不同，仅是迁移参照。历史28.9%/50.0%与Recovery36.7%/38.1%不混入新配对。旧Recovery15%采样未沿用，所有失败证据保留。

## 2. 教师闸门与信息差

| 分组 | 教师 | 世界数 | 到达 | 碰撞 | 超时 |
| --- | --- | --- | --- | --- | --- |
| gate | legacy | 36 | 86.1% | 0.0% | 13.9% |
| gate | predictive | 36 | 94.4% | 0.0% | 5.6% |
| validation | legacy | 24 | 79.2% | 0.0% | 20.8% |
| validation | predictive | 24 | 95.8% | 0.0% | 4.2% |


预测教师使用当前完整几何、障碍速度、机器人实测状态与待执行队列，2.8秒时域，27条合法先转/等待后前进候选；不使用真实未来正弦命令。以扫掠最小间隙、运动不确定裕量、目标进展/朝向与停滞代价择动作。0.05秒预测近似0.02秒执行，实际闸门在真实延迟下运行。主测试Oracle到达95.0%、碰撞0.0%、超时5.0%；仍保留全部失败。Oracle有特权信息，不能作为等视觉学生的算法成绩。

## 3. 同预算闭环主终点

| 模型/训练 | 到达 | 碰撞 | 超时 | 停车秒 | 均速m/s |
| --- | --- | --- | --- | --- | --- |
| Scrambled Curriculum | 26.5% | 48.5% | 25.0% | 2.97 | 0.473 |
| Scrambled Mixed | 26.3% | 46.1% | 27.6% | 2.84 | 0.484 |
| Scrambled Static | 39.3% | 38.3% | 22.4% | 2.79 | 0.484 |
| Bio Curriculum | 25.2% | 53.9% | 20.9% | 2.30 | 0.515 |
| Bio Mixed | 28.7% | 51.7% | 19.6% | 1.97 | 0.532 |
| Bio Static | 35.6% | 46.7% | 17.8% | 2.11 | 0.522 |
| MOMENT Curriculum | 26.3% | 55.7% | 18.0% | 1.17 | 0.564 |
| MOMENT Mixed | 28.0% | 60.0% | 12.0% | 0.74 | 0.579 |
| MOMENT Static | 39.8% | 45.4% | 14.8% | 0.57 | 0.582 |
| Oracle | 95.0% | 0.0% | 5.0% | 0.93 | 0.599 |
| PriorStandard Bio | 41.1% | 42.6% | 16.3% | 2.36 | 0.502 |
| PriorStandard Small | 42.0% | 44.4% | 13.5% | 1.89 | 0.528 |
| Small Curriculum | 26.1% | 60.2% | 13.7% | 0.65 | 0.593 |
| Small Mixed | 33.1% | 58.1% | 8.7% | 0.22 | 0.606 |
| Small Static | 55.6% | 43.5% | 0.9% | 0.26 | 0.593 |


![联合终点](figures/outcomes.png)

到达/碰撞/超时互斥；碰撞即终止所以每episode次数0/1。停车为实测前速绝对值<0.05m/s；低碰撞若伴随超时增加不算进步。路径效率仅到目标区域欧氏下界/实际路径，不称SPL。原始每世界三种子与完整实际轨迹见episode_metrics.csv和final/trajectories。

排除静态类别后的150动态世界作为次要分析，Bio Curriculum−Mixed到达-2.2个百分点 [-4.7, +0.0]、碰撞+0.4个百分点 [-2.2, +3.3]；主比较仍为预定180世界，不用这个子集替换主终点。所有策略动态子集成绩见dynamic_only_summary.csv。

| 左−右 | 指标 | 差与95%世界配对区间 |
| --- | --- | --- |
| Bio Curriculum − Bio Mixed | success | -3.5个百分点 [-5.6, -1.3] |
| Bio Curriculum − Bio Mixed | collision | +2.2个百分点 [-0.4, +4.8] |
| Bio Curriculum − Bio Mixed | timeout | +1.3个百分点 [-0.7, +3.3] |
| Small Curriculum − Small Mixed | success | -7.0个百分点 [-11.1, -3.5] |
| Small Curriculum − Small Mixed | collision | +2.0个百分点 [-2.0, +6.1] |
| Small Curriculum − Small Mixed | timeout | +5.0个百分点 [+1.5, +8.5] |
| Scrambled Curriculum − Scrambled Mixed | success | +0.2个百分点 [-1.5, +1.7] |
| Scrambled Curriculum − Scrambled Mixed | collision | +2.4个百分点 [+0.0, +5.0] |
| Scrambled Curriculum − Scrambled Mixed | timeout | -2.6个百分点 [-5.0, +0.0] |
| MOMENT Curriculum − MOMENT Mixed | success | -1.7个百分点 [-4.8, +1.7] |
| MOMENT Curriculum − MOMENT Mixed | collision | -4.3个百分点 [-8.9, -0.0] |
| MOMENT Curriculum − MOMENT Mixed | timeout | +5.9个百分点 [+2.2, +9.6] |
| Bio Curriculum − Small Curriculum | success | -0.9个百分点 [-4.8, +3.3] |
| Bio Curriculum − Small Curriculum | collision | -6.3个百分点 [-11.7, -1.1] |
| Bio Curriculum − Small Curriculum | timeout | +7.2个百分点 [+2.2, +12.0] |
| Bio Curriculum − Scrambled Curriculum | success | -1.3个百分点 [-4.6, +2.0] |
| Bio Curriculum − Scrambled Curriculum | collision | +5.4个百分点 [+1.3, +9.6] |
| Bio Curriculum − Scrambled Curriculum | timeout | -4.1个百分点 [-8.7, +0.4] |
| Bio Curriculum − MOMENT Curriculum | success | -1.1个百分点 [-5.0, +2.8] |
| Bio Curriculum − MOMENT Curriculum | collision | -1.9个百分点 [-7.4, +3.5] |
| Bio Curriculum − MOMENT Curriculum | timeout | +3.0个百分点 [-1.7, +7.6] |
| Bio Curriculum − Bio Static | success | -10.4个百分点 [-13.1, -7.4] |
| Bio Curriculum − Bio Static | collision | +7.2个百分点 [+4.3, +10.0] |
| Bio Curriculum − Bio Static | timeout | +3.1个百分点 [+1.3, +5.0] |
| Bio Mixed − Bio Static | success | -6.9个百分点 [-9.8, -3.9] |
| Bio Mixed − Bio Static | collision | +5.0个百分点 [+2.2, +7.8] |
| Bio Mixed − Bio Static | timeout | +1.9个百分点 [-0.0, +3.7] |


先每世界平均三个训练种子，再1000次同世界配对bootstrap；种子、相邻帧与同源扰动不当独立世界。区间条件于三个种子，不充分估计总体训练种子方差；跨类别/跨模型均为探索性，未作多重确认。是否支持真实结构需共同联合终点，单个显著差或最好的点值不自动证明真实连接机制。既有BioScrambled同时打乱LC4空间对应和局部方向对应，因此它不是只改变LC4连接的干净单变量消融；本轮不修改该网络，解释时保留归因限制。LC4的解剖q未标定相机角度，DNp02/DNp11不等于左右转向；真实来源限LC4输入核/身份/计数与LC4→DN，局部方向、视觉投影、融合和动作映射均为文献启发/工程实现。

## 4. 训练、覆盖、预算与选择

每臂种子：120世界各128真实步/96有效教师标签，合计15360步/11520标签；四轮每轮3840/2880。终止后合法初态复位并清前端，新episode分开；达到标签限额后仅学生运行剩余交互步，不偷加查询。四学生轮转贡献，同臂同种子共享并集，全部架构同一抽样随机种子。原专家11905帧为共用历史成本，旧标签来自旧教师，不能当新教师额外标签。新池只含新教师标签。预算、动作分布和实际分组覆盖见budgets.csv、expert_action_distribution.csv、training_coverage.csv。

真实采集日志中，有643个已查询状态在本拍执行旧pending时发生接触；新入队标签无法改变该拍，单列late_training_labels.json及分组汇总，全部保留。这是当前一拍不可干预的下界，不等于整条轨迹/状态绝对不可解；未对全部访问状态穷举教师恢复上限，也不将教师失败自动删掉。

Mixed每轮静态30%+动态70%，easy/medium/hard固定混合；Curriculum静态60/46.7/33.3/30%，难度easy→easy/medium→medium→medium/hard；Static新增采集仅静态；共同BC热启动与旧专家池仍有原有动态经验，不是从零纯静态训练。最终类别比例相同但全课程累计分布/难度组成不同，无Same-Pool-Shuffled，因此是整套训练方案净效应，不是纯排序效应。每世界标签前缀截断可能限制后段覆盖，重复复位也不增加独立支持。

BC初始化为相同历史r0，网络/前端/动作/延迟、归一化不改，AdamW每轮512更新，batch64、lr.001、wd.001；Standard25%旧/75%新且源内首帧/其他各半。风险头不参与损失。每个模型的2048条真实训练记录已核实，所有轮次checkpoint保留。验证24固定世界，r0–4等次，碰撞不超自身r0者中优先到达，再低碰撞/超时/停车；包含r0，不用测试择模。所选0轮的组最终使用历史BC权重：即便它展示运动输入使用或主动避让，也不能归于本轮课程更新；应把未找到满足验证约束的新策略与“训练未执行”区分。

![学习曲线](figures/learning_curves.png)
![各种子曲线](figures/learning_by_seed.png)
![实际逐步训练损失](figures/training_loss.png)

| 模型 | 种子 | 所选轮 |
| --- | --- | --- |
| Bio Mixed | 41 | 3 |
| Small Mixed | 41 | 3 |
| Scrambled Mixed | 41 | 2 |
| MOMENT Mixed | 41 | 2 |
| Bio Mixed | 42 | 0 |
| Small Mixed | 42 | 4 |
| Scrambled Mixed | 42 | 0 |
| MOMENT Mixed | 42 | 4 |
| Bio Mixed | 43 | 0 |
| Small Mixed | 43 | 4 |
| Scrambled Mixed | 43 | 0 |
| MOMENT Mixed | 43 | 0 |
| Bio Curriculum | 41 | 0 |
| Small Curriculum | 41 | 2 |
| Scrambled Curriculum | 41 | 0 |
| MOMENT Curriculum | 41 | 4 |
| Bio Curriculum | 42 | 0 |
| Small Curriculum | 42 | 2 |
| Scrambled Curriculum | 42 | 0 |
| MOMENT Curriculum | 42 | 0 |
| Bio Curriculum | 43 | 0 |
| Small Curriculum | 43 | 3 |
| Scrambled Curriculum | 43 | 0 |
| MOMENT Curriculum | 43 | 3 |
| Bio Static | 41 | 4 |
| Small Static | 41 | 4 |
| Scrambled Static | 41 | 4 |
| MOMENT Static | 41 | 4 |
| Bio Static | 42 | 0 |
| Small Static | 42 | 4 |
| Scrambled Static | 42 | 0 |
| MOMENT Static | 42 | 4 |
| Bio Static | 43 | 0 |
| Small Static | 43 | 4 |
| Scrambled Static | 43 | 0 |
| MOMENT Static | 43 | 4 |


## 5. 时序运动是否改变行动

12独立反事实世界，每个toward/away版本在1秒暖启动后当前图像/障碍位置/合法机器人状态完全相同，但真实过去视频与当前速度相反；motion_bank_interface_audit.json逐对记录误差。相同过去视频用于合法运动移除：完整前端照常工作，再置零运动派生通道，保留外观、context与有效性标记，不用非法单帧输入。有效性仍可能带间接时序线索，因此不是彻底删除一切时序信息。

| Bio Curriculum输入 | 方向 | 到达 | 碰撞 | 超时 |
| --- | --- | --- | --- | --- |
| full | away | 63.9% | 25.0% | 11.1% |
| full | toward | 11.1% | 58.3% | 30.6% |
| no_motion | away | 66.7% | 33.3% | 0.0% |
| no_motion | toward | 0.0% | 100.0% | 0.0% |


Bio Curriculum full−no_motion到达+4.2个百分点 [-1.4, +9.7]、碰撞-25.0个百分点 [-34.7, -15.3]；按12基础世界聚类，两个方向不视为24独立世界。完整与移除输入在共享起点第一动作发生变化的比例为19.4%。同当前画面、相反过去的toward/away第一动作不同占16.7%。后续动作差同时含不同控制引起的状态分化，不能全归因于纯历史效应。所有架构诊断见motion_action_diagnostics.csv、motion_same_picture_actions.csv、motion_ablation_paired.csv。

沿完整/移除运动的每对轨迹查找最早入队动作差，并核实该刻机器人/障碍/队列/时间仍完全相同，Bio Curriculum有59.7%的轨迹对出现这种匹配状态下的动作变化；首次差异时刻逐条保留。它能说明运动派生输入改变行动；之后的差异则混入了控制导致的状态分化，不能重复当作独立历史效应。

| Curriculum模型 | 完整输入到达/碰撞 | 移除运动到达/碰撞 | 到达差95%世界区间 | 匹配状态动作改变 |
| --- | --- | --- | --- | --- |
| Bio | 37.5%/41.7% | 33.3%/66.7% | +4.2个百分点 [-1.4, +9.7] | 59.7% |
| Small | 38.9%/55.6% | 33.3%/66.7% | +5.6个百分点 [+0.0, +11.1] | 43.1% |
| Scrambled | 43.1%/37.5% | 33.3%/66.7% | +9.7个百分点 [-1.4, +20.8] | 68.1% |
| MOMENT | 44.4%/44.4% | 33.3%/66.7% | +11.1个百分点 [+2.8, +20.8] | 61.1% |


这些证据可证明/反驳行动依赖运动派生信息，但不直接证明内部表征准确预测未来位置。是否改善动态安全到达仍看完整闭环。非反应直行在同一真实动态世界的反事实另存nonreactive_straight_counterfactual.csv，不作为额外独立测试样本。

![运动反事实与动作](figures/motion_case.png)

运动例取种子41中首个toward在完整输入成功、移除运动未成功的基础世界；若无则取首个基础世界并明确展示失败。两个方向起点当前图像相同，图中控制后的轨迹/图像会因动作不同而分化，不能把整段都称匹配当前画面。

## 6. 类别、教师可行性与OOD

| 策略 | 类别 | 到达 | 碰撞 | 超时 |
| --- | --- | --- | --- | --- |
| Bio Curriculum | approach | 11.1% | 82.2% | 6.7% |
| Bio Curriculum | crossing | 28.9% | 52.2% | 18.9% |
| Bio Curriculum | multiple | 41.1% | 42.2% | 16.7% |
| Bio Curriculum | overtake | 32.2% | 42.2% | 25.6% |
| Bio Curriculum | smooth | 37.8% | 45.6% | 16.7% |
| Bio Curriculum | static | 0.0% | 58.9% | 41.1% |
| Bio Mixed | approach | 18.9% | 75.6% | 5.6% |
| Bio Mixed | crossing | 33.3% | 51.1% | 15.6% |
| Bio Mixed | multiple | 37.8% | 48.9% | 13.3% |
| Bio Mixed | overtake | 34.4% | 41.1% | 24.4% |
| Bio Mixed | smooth | 37.8% | 45.6% | 16.7% |
| Bio Mixed | static | 10.0% | 47.8% | 42.2% |


教师到达世界171/180，其余也保留；按教师成功/失败分组见teacher_conditioned_metrics.csv，教师失败不等于数学不可解。主表不只选教师可解样本。

停车分组在轨迹结束后离线计算：用原一拍延迟、线加速度和速度上限预测恢复直行，并将物体按当前速度外推2秒，间隙<0.1米视为直行受阻。necessary/unnecessary字段只是直行受阻/可直行时停车代理，不证明全局上必须等待，也不把一直停住时原地无碰撞当可通行。

各轮真实类别/难度比例见scenario_distribution.csv。difficult_negative是第一个目标物体的构造抽签，不是世界安全标签；multiple其他物体仍可危险。static保留首个路径阻塞物体，安全接近来自侧向物体/绕行后状态，没有保证完全无阻静态世界；该覆盖限制见negative_construction_semantics.md，不以抽签数冒充独立安全负例支持。

| 策略 | OOD | 到达 | 碰撞 | 超时 |
| --- | --- | --- | --- | --- |
| Bio Curriculum | density_ood | 33.3% | 44.4% | 22.2% |
| Bio Curriculum | direction_ood | 50.0% | 22.2% | 27.8% |
| Bio Curriculum | frame_drop | 5.6% | 38.9% | 55.6% |
| Bio Curriculum | low_texture | 5.6% | 44.4% | 50.0% |
| Bio Curriculum | noise | 0.0% | 55.6% | 44.4% |
| Bio Curriculum | occlusion | 44.4% | 50.0% | 5.6% |
| Bio Curriculum | speed_ood | 50.0% | 33.3% | 16.7% |
| Bio Curriculum | turn_ood | 16.7% | 50.0% | 33.3% |
| Bio Mixed | density_ood | 38.9% | 38.9% | 22.2% |
| Bio Mixed | direction_ood | 61.1% | 22.2% | 16.7% |
| Bio Mixed | frame_drop | 5.6% | 38.9% | 55.6% |
| Bio Mixed | low_texture | 5.6% | 38.9% | 55.6% |
| Bio Mixed | noise | 0.0% | 55.6% | 44.4% |
| Bio Mixed | occlusion | 44.4% | 50.0% | 5.6% |
| Bio Mixed | speed_ood | 55.6% | 33.3% | 11.1% |
| Bio Mixed | turn_ood | 27.8% | 50.0% | 22.2% |


OOD每类仅1个hard基础世界、共6，八条件共用同子集；对应clean见ood_matched_clean.csv，不能同180世界总体直接作退化差。速度×1.6使hard峰速0.784–1.12m/s，高于训练上限；瞬时速度受平滑调制。方向+0.65rad是分布变化，部分实际方向可能与其他训练类别重叠，不冒称所有角度严格未见；转向幅度/频率变化、多障碍密度×2与四视觉扰动独立列示。小样本区间粗，只作诊断，不用于调参。封存时发现最早6世界全easy，速度乘1.6仍不越训练范围，已在任何学生分数前改为每类首个hard（索引12–17），原协议与修正均保留。

## 7. 实际成功/失败与主动性

![真实动态轨迹](figures/trajectory_examples.png)

Bio Curriculum全部成功中，有3条同时满足：确有移动障碍、同世界非反应直行发生移动物体接触（终止间隙≤0且实际在动）、轨迹侧偏>0.15米、在当前移动物体走廊尚空且gap>0.35时选择前进转向，并在未来2秒真实物体轨迹中验证其进入当时走廊。该筛选排除了单凭障碍让路即可直行成功的解释，但仍只是行动证据，不是内部精确未来预测或LC4因果机制证明。实际案例来源与主动性状态见trajectory_examples.json。图中物体虚线是真实时序路径，圆仅初始膨胀半径。

图中主动成功按预先固定的Bio/Small/MOMENT/Scrambled Curriculum、种子、世界顺序搜索，来源标在图题；碰撞/超时优先Bio首例。若所有架构均无符合条件的成功，展示首个普通成功并标明预判未经验证，不补造主动性。逐策略合格轨迹数为{'BioTrainable_Curriculum': 3, 'UnstructuredSmall_Curriculum': 2, 'MOMENT_Curriculum': 3, 'BioScrambled_Curriculum': 2}，不是额外独立世界数。

## 8. 资源、可复现性与结论范围

实际评价环境步638111、墙钟50.7分钟（并行、含写盘；不含训练）。学生在线教师查询0，参考Oracle查询单列evaluation_complete.json；训练监督103680条总查询、138240交互步为9个臂种子共享池成本，不可每架构重复称私有低成本。模型注册参数、固定buffer、冻结/未用风险头均见train_curves.csv/latency.csv，不把未裁剪前端或未用头隐藏。所有并行作业后独立CPU单线程两世界、种子41测得输入到动作时延，含渲染/前端/历史/网络，物理更新另列，不能当硬件部署时延或理论FLOPs。

| Curriculum模型 | 可训参数 | 冻结参数 | 固定buffer元素 | 输入→动作p50/p95 ms | 物理p50 ms |
| --- | --- | --- | --- | --- | --- |
| Bio Curriculum | 5139 | 1987 | 110570 | 15.68/16.99 | 0.410 |
| Small Curriculum | 4998 | 2765 | 110570 | 15.00/17.01 | 0.416 |
| Scrambled Curriculum | 5139 | 1987 | 110570 | 15.61/17.04 | 0.421 |
| MOMENT Curriculum | 4631 | 2495 | 110570 | 15.43/16.67 | 0.421 |


主目标NO-GO；生物独特机制未由本报告自动确立。网络性能、运动输入的使用和真实结构增益是三个不同问题。若所有模型闭环差而教师好，应优先诊断运动可观测性、视觉到教师信息差、标签前缀覆盖与控制延迟；不回到手工静态LPLC2调参、堆大网络或多巴胺。明确研究判断与下一步见interpretation.md；运行命令和全部成本见execution.md。原始配置、封存世界、模型每轮权重、源码与失败记录全部保留。
