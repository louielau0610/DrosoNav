# 主方向二：感知与执行变化下的状态适应导航

## 可撤销通行意图网络

2026-11-14 后续完成完整状态闭环分支、公共执行修复试验和动作条件读出。[DESIGN 第 9 节](intent/DESIGN.md#9-2026-11-14-完整状态分支恢复执行与动作条件价值)集中记录实现、因果证据和未通过的验收；[原始分析](results/intent_action_03/analysis.json)保留全部结果。原回合首次无解是 3.5 s，8.2 s 是再次无解；16.2 s 的备用失败主要仍由第一物体触发。10.2 s 的两个动作同时改变通道与延迟；同状态改成中线实现后继续公共闭环也发生接触，首次实体接触定位到 20.798 s。

新增未来到达/停留区间检查、绝对备用序列与恢复评分起点修复，但物理回归退化，未替换默认。动作读出基于 32 个完整交互分支训练普通证据、无递归、单群体和双群体，使用具体候选的速度、等待、几何、风险及历史状态；删失结果没有填成任意短时失败。训练部分缺少失败样本，风险读数未校准。冻结的三组新相位/几何/第二障碍条件中，公共方法 **1/3** 安全完成，四种学习读出均 **0/3**；不能把网络改了动作或预测损失降低解释为收益。102 次执行含 56 个分支、15 个完整新条件回合，其余为诊断/开发；26 项针对性测试通过。

**本轮主目标尚未达到，不升级默认算法。** [公共安全完成录像](results/intent_action_03/validation/public_safe.mp4)、[双群体动作读出接触录像](results/intent_action_03/validation/split_contact.mp4)、[冻结结果图](results/intent_action_03/validation_comparison.png)均可直接检查。以下保留此前批次结论。

2026-11-14 按新审查完成接入层归因、代码修复和第二批训练/验收。新证据位于 [intent_decision_02/analysis.json](results/intent_decision_02/analysis.json)，集中原理与接口定义见 [DESIGN 第 8 节](intent/DESIGN.md#8-2026-11-14-接入规则与机会读出修订)。通道摘要现在绑定同一个可执行候选，单列名义代价、立即出发/等待及拒绝原因；全部可行动作参与排序，已由公共规划器确认继续执行的路线保留执行权，记忆仅在重新选路时以有界公共代价偏好参与。

“同接口、零记忆”对照把等待从 0.4 s 增至 2.0 s，45 次改掉公共规划器的保留路线，证实旧接口自身会退化。最终修复后，双群体/单群体在评审窗口均等待 0.4 s，11.36/16.68 s 完整越过两个障碍，命令和轨迹与公共方法完全相同。这是恢复原能力，不能算神经收益。新增历史记忆与未来 0.6 s 可用机会的分离监督，但预测误差仍高于直接延续当前可用状态；两项新条件的冻结验收中，公共方法和双群体各 2/2 安全完成，开发损失选出的单群体 1/2，接触累计 0.386 s。已完成全部预定六回合，没有在验收后调参。

本批共 16 个物理回合/窗口、72 次梯度更新、20 项针对性测试通过。新网络不升级为默认；公共规划在新条件中仍有较长后退，完整交互价值训练仍待解决。录像：[修复后的评审窗口](results/intent_decision_02/handoff/decision_split_window.mp4)、[新条件安全完成](results/intent_decision_02/validation/split_safe_complete_validation.mp4)、[单群体接触失败](results/intent_decision_02/validation/single_contact_failure_validation.mp4)。以下保留前一批原型的历史结果。

2026-11-13 后续按设计提示词，将重点转为可训练的通行记忆。集中设计、方程、证据边界和实现索引见 [intent/DESIGN.md](intent/DESIGN.md)，代码在 [intent](intent/)，原始协议、全部训练尝试和失败位于 `results/intent_memory_01/`。没有修改 PFL、身体策略或到达标准，也没有继续搜索公共规划器参数。

已完成方向模型数值核实，训练强普通门控、GRU、单群体、双群体及主要消融，并运行 7 个已见场景的 20 秒 MuJoCo 窗口。状态干预在 3.9 秒改变候选及实际命令，证实记忆有因果作用；**尚未证明双群体优势，原型不升级为默认导航。** 修正后的双群体仍等待 7.9 秒，首障碍未在窗口内通过；旧公共路线保持在原窗口内通过两个障碍。所有未完成结果均保留。

本轮修复两处明确问题：通道身份不再随进入/退出点纵向更新而失联；已知任务变化可独立于局部观测置信度驱动记忆释放，普通门控共享后者的证据处理。数值反例中，双群体修正版 0.3 秒重写、普通修正版 0.1 秒重写，属于机制接口修复。共同变化事件的延迟和回合错误撤销率见 [analysis.json](results/intent_memory_01/analysis.json)，动态状态与实际轨迹见[对齐图](results/intent_memory_01/aligned_neural_navigation.png)，[未通过首障碍的窗口视频](results/intent_memory_01/closed_loop/association_revision/split_window_scoped.mp4)可直接查看。同步仿真出现整链超过 100 ms 的计算，尚无实时性验收。

上述为 `intent_memory_01` 阶段结论；后续接口修复、完整状态动作分支及小型独立导航验收见本节开头。LPLC1 风险因子实验及第二层神经候选生成仍未运行。原有公共规划诊断和失败证据继续保留如下。

## 完整通行交互诊断与候选实现

2026-11-13 按最新审查，先重放旧记录定位首次“可行→无解”，再实现预测、完整退出及第二障碍诊断，最后进行开发验收。**本批未通过验收，新 `PassageNavigator` 不升级为默认方案。** 已有终端横向死区、实际轨迹显示和目标网格修复保留；真实到达和观测声明门槛均未放宽。全部 28 个新增物理回合、失败变体、逐候选证据及成本见 [passage_results.json](passage_results.json)，本地完整数据位于 `results/dynamic_passage_04/`。

### 定位结果

三份原始记录共重放 346 次规划，可行候选数全部一致，输出命令最大差异小于 0.000001。评审视频对应的组合方法 21301 首次无解发生在 **3.3 s**，随后还有 7.9 s 等恢复事件；不能把第一次中断直接归因于约 7.8 s 的反转。3.2 s 尚有 17 个可行候选，3.3 s 横穿障碍的置信边界排除了全部 21 个候选，63 个短备用分支也都被它拒绝；当时名义路径仍有净空。

两个原验证接触案例的首次无解分别在 2.8／3.3 s。22302 在 3.2 s 选中的路线，已经预测到 3.48 s 后名义净空为 **−0.165 m**，但近期检查及短停车备用仍允许进入。这给出了“当时能否预见问题”的具体反例：远期风险被看见，却没有变成完整通过／退出的约束。评审成功案例在首次中断前没有同样的名义冲突，不能把三例归为单一原因。关键窗口中的跟踪仍在更新，过期移除不是这些窗口已经确认的原因。

新增 [passage_diagnostics.py](passage_diagnostics.py) 保存每次候选拒绝的障碍、预测时刻及条件，并按 0.3／0.6／1.2 s 对齐预测与实际。机器人响应检查使用随后实际发出的期望命令，避免把后续重新规划误差算成响应模型误差。历史重放和真值对照只用于离线诊断，不进入在线控制。

航向侧还定位到独立接口错误：原机体 Z 轴陀螺被当作平面航向角速度。倾斜时两者不相同。保持原物理轨迹的离线坐标转换干预，使普通／仅 PFL 的末段估计误差绝对值从约 0.121／0.130 rad 降到 0.026／0.043 rad。这支持修正陀螺坐标接口，**不证明新闭环置信界已经校准**；该离线干预使用录制姿态导数，不能冒充真实传感闭环。

### 实现及边界

| 实现 | 具体改变 | 当前边界 |
| --- | --- | --- |
| [dynamic_prediction.py](../common/go2w/dynamic_prediction.py) | 同一拟合模型生成中心和方向性不确定性；观测到反转后才使用振荡模型集合；按模型类别保存因果预测残差 | 只使用已收到的观测及声明的速度／加速度范围。旧记录 2–12 s 窗口中，横穿障碍 1.2 s 预测覆盖率约为 85.1%、99.0%、86.1%，尚不能作为安全概率保证 |
| [dynamic_passage.py](../common/go2w/dynamic_passage.py) | 联合检查进入、机体尾部离开、曲线退出及区外制动；等待点与路径使用相同航向余量；若制动停进第二冲突区，则沿同一路线继续验证到其区外 | 相邻冲突区范围决定必要交互时长，上限 14 s；完整检查仍会无解，尚未建立连续通行可靠性 |
| 路线保持 | 可行的准备动作及已进入的通过意图保持执行，轨迹可更新；安全条件失效仍允许退出 | 保持意图本身没有消除停退和候选不足 |
| 障碍存在状态 | 运动过期后停止加速度外推，保留未知占据；有观测运动轴时使用有限可达段，结合声明的场地边界 | 未建立基于可见空闲区域的占据消除；无方向约束的可达圆可能阻塞后续路线 |
| [planar_gyro.py](../common/go2w/planar_gyro.py) | 用机体三轴角速度和带噪声的横滚／俯仰转为平面角速度 | 新增合成倾斜测量接口，未提供绝对 IMU 航向，未做硬件验证 |
| 第二障碍与视频 | 增加持续占道、独立运动及独立初始相位；逐障碍记录跟踪状态、净空、拒绝贡献与完整经过时间 | 不把一次连续绕过两个障碍排除在有效解外；场景扩展本身不是性能收益 |
| 末段交接 | 已对齐且低速的最后直线可提前交给受障碍检查的停靠轨迹 | 横向死区修复保留，但航向确认迟缓仍存在 |

振荡模型频率集合为声明的拟合假设，环境周期、反转时刻和未来位置不提供给控制器。运动轴约束、速度 1.2 m/s 与加速度 0.8 m/s² 上界均属于当前候选的适用条件，不是任意动态障碍保证。参考航向变化会影响过去观测的位置拟合，尚未完成联合参考误差处理。

另实现 [bearing_rate_bias.py](../transient_persistent/bearing_rate_bias.py)：位置稳定时比较地标方位变化与陀螺积分，允许机体继续缓慢转动。开发中仍出现真实朝向 0.1029 rad 的错误声明，**该候选已关闭**；没有以缩小协方差或放宽完成门槛宣布解决问题。PFL 读出与可塑关联学习规则未改，新增计算属于公共工程候选。

### 开发验收与研究决定

| 阶段 | 安全完成 | 结果用途 |
| --- | --- | --- |
| pilot／pilot_spatial／pilot_model／pilot_staging／pilot_memory | 0/2、0/2、0/2、1/2、0/1 | 保留初始空间退出、预测及路线选择失败 |
| develop | 1/6 | 覆盖原评审、旧接触、静态、持续第二障碍和独立第二障碍 |
| develop_intent | 1/6 | 路线保持与偏置候选检查；出现一次错误完成声明 |
| develop_coupled | 1/3 | 最后多障碍退出修复：21301 超时，22301 安全完成，22303 已真实到达但未确认 |
| interface_regression | 0/4 | 将陀螺转换与占据保留单独接回旧规划器；两次接触、两次静态超时，不能直接升级默认接口组合 |

最终候选中，22301 在 **50.06 s** 安全完成，但后退模式累计 **11.10 s**，仍不符合高效连续通过目标；21301 等待 **26.90 s**、后退 **14.80 s** 后超时。静态 22303 最终位置误差 1.49 cm、真实朝向误差 0.0719 rad，但航向标准差约 0.052 rad，原声明条件无法通过。不能将它记为没有抵达，也不能称作停靠已解决。

保留可复现的诊断工具、显式接口、场景及实验候选，停止本轮参数试探。四组方法配置继续保留；由于公共候选在开发中失败，预先声明的 16 回合四组独立验证**没有运行**，没有据此排名或宣称生物收益。旧协议未指定 `retain_occluded_occupancy` 时仍按历史行为复现；新批次显式启用保留占据，历史模式的遮挡安全缺口不因此视作修好。

下一项主导问题已经缩小为：在共同参考误差下建立可信的动态占据区间，并利用观测到的空闲空间释放未知占据；据此决定完整交互是否可执行。继续单纯增加路线保持权重、缩小边界或延长固定预测时域，现有证据均不支持。

### 复现、成本与录像

[passage_experiment.py](passage_experiment.py) 提供 `setup/run-stage/freeze/report` 入口；阶段名直接作为命令参数。每个物理阶段在运行前保存参数、条件及源码，已看过的案例均为开发。最终审阅源码另保存在 `results/dynamic_passage_04/reviewed_code/`，不表示已经通过固定验证。

```powershell
.\.venv-go2\Scripts\python.exe -m unittest tests.test_dynamic_passage tests.test_dynamic_repair tests.test_navigation tests.test_navigation_reliability tests.test_fusion -q
.\.venv-go2\Scripts\python.exe -m channel_competition.passage_experiment setup --root channel_competition/results/passage_reproduction
.\.venv-go2\Scripts\python.exe -m channel_competition.passage_experiment develop_coupled --root channel_competition/results/passage_reproduction --workers 2
.\.venv-go2\Scripts\python.exe -m channel_competition.passage_experiment report
```

39 项相关测试通过，包括旧 4.7 cm 横向反例、倾斜角速度转换、失踪占据、运动暂停／反转记忆、第二冲突区制动与提前停靠交接。新增 **28 物理回合、1712.30 模拟秒、80659 控制样本**；回合墙钟总和 **2357.01 s**，为并行工作者之和。零新增梯度训练和身体标定，复用 195984 参数低层策略；外部预训练及货币成本未知。最终动态候选的状态估计＋规划平均约 30–32 ms，95 分位约 173–175 ms，未达到 20 ms 控制周期的实时要求。离线录像没有新增物理回合。

- [最终候选：动态安全完成但停退仍多](results/dynamic_passage_04/videos/coupled_dynamic_success.mp4)，22301，50.06 s。
- [最终候选：评审种子等待超时](results/dynamic_passage_04/videos/coupled_review_timeout.mp4)，21301，保留失败全过程。
- [较早开发版：第二障碍持续占道](results/dynamic_passage_04/videos/persistent_second_development_success.mp4)，21304，51.50 s；该录像属于含偏置候选的 develop_intent，不冒充最终代码结果。

## 评审后行为链条修复

以下为上一批历史记录；最新实现和未通过的验收见上节。

2026-11-13 已完成问题定位、代码修复和物理验收，**整体动态安全验收未通过**。30 项针对性测试通过；选定开发版在六个评审／静态案例中全部安全完成，但随后固定验证仅 **8/24 安全完成**。没有放宽原真实位置 5 cm、朝向 0.10 rad、速度及连续 0.6 s 标准，也没有把开发成功写成泛化收益。完整记录见 [repair_results.json](repair_results.json)，包含两批全部 90 回合及被拒绝的改法。

### 已定位问题与最终保留的修改

| 问题 | 修改与验收边界 |
| --- | --- |
| 横向残差 4.7 cm 时静止、完成判定永远不接受 | 停靠与声明器共用参数；控制位置目标 3.4 cm、进入保持的横向门槛 2.55 cm，超出 3.4 cm 重新修正。正负 4.7 cm 反例均能满足原观测完成条件 |
| 近终点总是倒车重进、中间路点残差卡住 | 按前后／横向／朝向误差选择保持、直接前进或短倒车；曲线长度与曲率匹配；倒车路点按前后进度交接，横向残差交给前进曲线继续消除 |
| 只按 35 cm 距离接管，默认停靠区域空旷 | 加入姿态和速度条件；停稳但未对齐时允许受检查的修正；以控制器副本预览当前停靠及制动路径，受阻就交回局部规划 |
| 终端显示旧路径与旧转向误差 | 记录并显示实际停靠预测、子状态、位置／目标朝向误差、完成阻塞及期望／实际转速；补上误差圆、朝向箭头、机体参考点 |
| 长预测与无限运动条带过度排除动作 | 近期 1.2 s 净空和备用动作检查，远期路线风险单独计代价；运动条带改为有限可达段，显式计算等待时间，并按绝对时刻执行已保存的短备用动作。**这些改变尚不足以保证持续退出** |
| 绕过后接回迟缓 | 保留世界路线，加入前方接回候选及末段对齐点；检查机体尾部是否脱离障碍，风险解除后重新比较等待与前进。未证明在新动态条件下稳定提效 |
| 丢失目标后加速度／协方差外推到整个场地 | 运动估计超过 1.2 s 未更新即过期，重新发现后重建状态；解决无限外推，长期遮挡安全仍未解决 |
| 低速接近时不能获得运动方向观测 | 合格直行窗口可由 0.8 s 延至 1.6 s，保持 20 cm 位移和转向／侧滑门槛；不把原地保持解释为新的绝对航向信息 |
| 8.5 m 场景全程等待 | 目标取整进入停车墙膨胀区，导致路线场仅一个格点可达。仅在目标格被占用时连接最近自由邻格；最终两次静态回归均安全完成 |

实现与精确入口见 [common README](../common/README.md#动态导航共享组件)。公共 PI 保留原公式，新增双层积分记录，没有凭现象直接改增益或清零。以上为四组方法共享的工程修改，PFL 与可塑映射实现没有改变。

### 开发改善与固定验证失败

第一批 `dynamic_repair_02` 共 48 个开发回合，保存八个版本及全部失败。新发现的停稳交接空档、倒车中间路点卡住、过期障碍预测均在这些回归中定位。最后六回合安全完成，首次真实停稳至声明间隔为 1.02–1.66 s；该间隔可能包含真实达标状态中断，不能一概称作多余等待。

| 评审中的同条件案例 | 总耗时：修复前 → 开发修复后 | 等待：前 → 后 | 停靠：前 → 后 | 安全结果 |
| --- | --- | --- | --- | --- |
| 普通版，动态遮挡，21303 | 44.00 → 41.52 s | 5.60 → 1.20 s | 14.58 → 12.86 s | 原有接触；开发修复后安全完成 |
| 可塑映射＋PFL，动态遮挡，21301 | 47.96 → 37.64 s | 9.50 → 1.40 s | 8.50 → 12.18 s | 两次均安全完成 |

第二例总时间改善来自途中，停靠反而增加 3.68 s，因此没有宣称末端效率已普遍提高。两例条件不同，不能横向给普通与 PFL 排名。

随后冻结代码与参数，以 **22301–22303**、路线长度 **7.9／8.3／8.5 m**、镜像 **+1／−1／+1**、运动相位 **−0.2／0.5／1.1 s**，执行普通／仅 PFL／仅可塑映射／二者组合 × 静态及动态遮挡，共 24 回合。四组共享规划、传感接口、随机种子、PI 与执行策略；闭环轨迹不同会产生不同观测，不声称逐帧输入完全相同。

| 固定方法 | 安全完成 | 接触回合 | 全程等待超时 | 观测声明但真实停稳未通过 |
| --- | --- | --- | --- | --- |
| 普通 | 2/6 | 2/6 | 2/6 | 1/6 |
| 仅 PFL | 2/6 | 2/6 | 2/6 | 1/6 |
| 仅可塑映射 | 2/6 | 2/6 | 2/6 | 0/6 |
| 可塑映射＋PFL | 2/6 | 2/6 | 2/6 | 0/6 |

八次接触均发生在前两个种子的动态条件，组合方法一次跌倒；8.5 m 条件的八次超时来自上述目标网格缺陷。前两个种子的静态条件八次全部安全完成。两个错误声明的最终真实朝向误差分别为 **0.1167、0.1237 rad**；位置已达标，但航向置信界没有覆盖实际误差。**消除横向保持死区不等于估计置信度已经校准，也不等于完成声明始终可信。**

碰撞前观测显示：机器人进入横穿空间时仍有短期可行候选，障碍反向后备用动作失效，恢复动作把它留在返回路径上。短时制动可行不等于停下后仍安全。另发现历史约束均值与无约束加速度协方差不一致；针对这些问题，第二批 `dynamic_repair_03` 尝试了完整退出动作及匹配预测边界，两版分别仅 **3/8、2/8** 安全完成，还破坏了原先成功的评审案例，已撤回，快照和失败仍保存。

最终保留第一批选定实现，加上独立的目标网格补丁。最后两次 8.5 m 静态回归分别在 **21.48、21.08 s** 安全完成，等待均为零，停靠 **3.92、4.12 s**；这是已见案例回归。第二批预先写入的 23301–23303 新种子验证没有执行，因为退出候选已经在开发中失败；最终网格补丁没有被包装成又一次独立验证。

**研究决定：保留明确的终端／显示／网格修复，不将当前连续规划组合升级为可靠默认方案。** 尚未完成的核心工作是进入横穿空间前建立可持续退出条件，以及校准末端航向置信度。当前结果不能证明映射或 PFL 的独立性能增益；也不支持继续凭等待权重、远期时域或网络容量寻优。

### 复现、成本与视频

本轮共 **90 个物理回合＝66 开发／回归＋24 固定验证**，累计 **4027.92 模拟秒、185466 控制样本**，回合墙钟总和 **3093.40 s**，为并行工作者之和。复用 195984 参数的低层策略，零新增梯度训练和身体标定；外部预训练与货币成本未知。离线渲染没有增加物理回合。

[repair_experiment.py](repair_experiment.py) 的 `setup`（32 行）声明协议，`snapshot`（27 行）保留源文件，`run`（57 行）运行并保留全部回合，`freeze`（75 行）保存参数与源文件，`diagnose`（87 行）和 `terminal_diagnostics`（106 行）定位失败，`videos`（116 行）离线渲染，`report`（137 行）汇总两批数据，`main`（191 行）提供命令入口。最终源码快照位于 `results/dynamic_repair_03/frozen_code/`；第一批失败验证保留在 `results/dynamic_repair_02/validate/`。

```powershell
.\.venv-go2\Scripts\python.exe -m unittest tests.test_dynamic_repair tests.test_navigation tests.test_navigation_reliability tests.test_fusion -v
.\.venv-go2\Scripts\python.exe -m channel_competition.repair_experiment report
# 在新目录复现最终网格补丁；已查看的案例仍属于回归。
.\.venv-go2\Scripts\python.exe -m channel_competition.repair_experiment setup --root channel_competition/results/repair_reproduction
.\.venv-go2\Scripts\python.exe -m channel_competition.repair_experiment run --root channel_competition/results/repair_reproduction --stage grid_regression --workers 2
```

视频均重放完整关节状态和障碍位置；字幕区分航向估计误差与目标朝向误差，终端显示当前停靠预测与完成阻塞，地标红蓝线仍仅表示遮挡／可见。

- [普通评审案例修复，41.52 s](results/dynamic_repair_03/videos/review_ordinary_repaired.mp4)：已见案例开发结果。
- [组合方法评审案例修复，37.64 s](results/dynamic_repair_03/videos/review_combined_repaired.mp4)：途中等待减少，但停靠仍较长。
- [目标网格修复回归，21.08 s](results/dynamic_repair_03/videos/grid_regression_combined.mp4)：最终保留代码。
- [首次固定验证中的横穿接触失败](results/dynamic_repair_02/videos/frozen_dynamic_collision.mp4)：保留失败全过程，终点停稳不能抵消途中接触。

## 绕行连续性与停止后续轨迹

2026-11-13 后续按用户讨论修复等待、绕行、脱离与重新接入的行为链条。完成 **102 个新物理回合：54 开发＋48 固定参数验证**。实现保留于 [dynamic_continuation.py](../common/go2w/dynamic_continuation.py)，完整数据为 [continuation_results.json](continuation_results.json)。**固定验证没有支持新组合的整体收益，当前不替换默认 `LocalNavigator`。** 原 PFL、映射后端、障碍滤波器、低层策略及真实到达标准未改动。

### 已实现的计算与研究问题

本轮假设是：保存可执行的绕行／接入路线，并在候选末端检查制动和等待位置，能够减少反复改向及无解状态，改善动态安全到达。新增 `ContinuationNavigator`（20 行）保存五点世界坐标路线，按弧长选择前视点；路线仍可行且代价接近最优时继续执行，风险变化时重新选择。候选包含绕行后保持侧向通道、前方接入、到达等待位置、后退和停留。等待时保持位置并朝向路线，普通版和 PFL 版使用相同动作接口。

预测包含 **4.8 s 行驶＋1.2 s 制动／停留**，步长 0.12 s。除了沿途预测净空，还检查末端是否落在已观测运动方向的横穿带内。两秒历史中的相干位移用于建立运动方向；方向存储与当前使用分开，三秒没有相干运动后释放对等待位置的限制。远期预测由短时滤波逐渐过渡到两秒历史二次拟合及一秒衰减加速度，防止瞬时加速度被无限外推；新出现的运动可及时释放静止预测。这些均为公共工程计算，不是新增生物机制。

绕行增加对可移动物体 0.6 m 净空的代价偏好，停车墙仍只用原硬净空；只有已有运动证据时才考虑延迟出发，避免静态障碍前不断推迟承诺。局部路线接入点距终点 0.20 m，使 0.12 m 路径容差位于原 0.35 m 停车接管范围内。最终位置、航向、速度与连续停留标准保持不变。所有候选不满足预测条件时，记录无解并比较停留与退出的预测最小净空；这个回退在本轮仍有失败。

本轮没有增加 PFL 时间常数、网络容量或训练。此前生物读出直接响应航向和目标；本轮工程修改发生在目标选择、等待时的动作表达和障碍预测。PFL 与普通前端仍共用导航器、检测、时间戳、动作上下界、PI 和预训练执行策略。旧版候选最多 25 个，新版最多 40 个；新版本也使用更多历史与更长预测，因此容量与计算成本分别报告。

### 开发与冻结

先核对前轮失败／成功记录：失败案例 33 次模式切换、54 次无可行候选、等待 0.5 s；成功案例分别为 14 次、8 次、2.6 s。失败前 2–9 s 内，期望／实际转速 RMSE 约 0.101 rad/s，不能据此认定 PFL 自身反应慢。诊断及窗口定义保存在 `results/dynamic_continuation_01/prior_diagnosis.json`。

54 个开发回合使用已查看的 20301、20302，全部失败和各版控制代码保留。开发暴露并修正了远期恒加速度外推、静止物体误判运动、等待位置漂移、侧向等待后无法及时朝前、净空偏好误罚停车墙，以及静态条件下无限续延出发时间等问题。另有 **9251 帧离线候选诊断**，不是新增交互或独立验证。修订理由与参数均在 `development_protocol.json`；没有网格参数搜索或新增梯度训练。

最后选择的开发子集为静态可见与动态遮挡，两种前端各四回合：普通版 4/4 安全完成；PFL 版 4/4 实际到达，但一例碰撞、一例已停稳未确认，安全完成为 2/4。随后冻结配置，明确检验迁移而不是宣称问题已解决。

独立验证为 **旧／新规划器 × 普通／可塑映射＋PFL × 四条件 × 三种子 = 48 回合**。新种子 **21301–21303**，路线长度 7.8／8.2／8.6 m，运动相位 0.3／−0.6／1.3 s，并改变镜像；四条件族与原障碍运动形式保持不变。验证前保存 `frozen.json` 和 `frozen_code/`，验证后只做后处理、视频与文档，没有再修改控制器。

### 实际结果与判断

| 方法 | 物理到达 | 宣布完成且真实停稳 | 安全到达 | 碰撞 | 安全违反 | 安全成功条件下时间 s |
| --- | --- | --- | --- | --- | --- | --- |
| 普通＋旧规划 | 12/12 | 11/12 | 10/12 | 1/12 | 2/12 | 31.134 |
| PFL＋旧规划 | 12/12 | 12/12 | 10/12 | 0/12 | 2/12 | 30.864 |
| 普通＋新规划 | 12/12 | 12/12 | 10/12 | 1/12 | 2/12 | 38.758 |
| PFL＋新规划 | 11/12 | 11/12 | 9/12 | 0/12 | 3/12 | 36.438 |

静态条件四方法均 **6/6 安全到达**。动态安全到达依次为 **4/6、4/6、4/6、3/6**。第三种子的动态条件四方法均未安全完成；没有跌倒或错误完成声明。普通旧版第三种子动态可见任务在 31.82 s 已真实停稳，但没有确认完成且此前已违反净空；新 PFL 第一种子动态可见任务则确实未到达，并发生净空违反，两者没有混为同一类失败。

相对于同前端旧规划，普通新版在 10 个配对安全回合中平均慢 **7.624 s**，95% 种子块区间 **[2.88, 10.02] s**；PFL 新版在九对中慢 **6.038 s**，区间 **[3.97, 8.375] s**。新规划下 PFL 对普通的配对时间差为 −0.413 s，区间 [−2.307, 0.545] s。区间只重采样三个种子块，不把控制帧当独立样本。安全条件下路径效率依次为 0.7578／0.7605／0.7186／0.7686。

动态任务中，普通版平均等待由 **1.55 增至 8.15 s**，PFL 由 **1.43 增至 9.92 s**；非停车阶段模式切换频率分别由 1.01 增至 1.03 次/s、由 0.87 增至 1.16 次/s。平均无解重规划次数分别由 16.8 增至 28.8、由 18.5 增至 45.0；最长连续无解分别由 2.7 增至 3.1 s、由 2.0 增至 6.8 s。当前组合既没有减少反复，也没有让安全成功率提高，不能将更多等待解释成已经获得安全收益。

第三种子中，旧版首次净空违反主要出现在约 10.6–10.7 s 的横穿障碍处；普通新版先通过该处，约 20.3 s 在占道物体开始运动后违反净空，其中遮挡任务发生接触。新 PFL 另有第一种子动态可见任务在 40.72 s 再次进入横穿冲突，以及第三种子可见任务在 30.84 s 冲突。新失败前仍有连续无解，部分当时航向误差只有约 0.008 rad；更长预测和路线保存并没有建立持续退出能力。

**科研决策：修改整体组合假设，不将本候选替换为默认导航器。** 已建立可执行路线、等待位置和后续制动检查的接口，但收益没有迁移为更好的任务结果。保留这些代码与负结果；下一步应分离路线保持、出发时机和远期预测的作用，优先检查新运动出现时的短时退出可行性，而不是继续扩大时域、增加神经结构或寻找更有利场景。当前没有新的生物特异性结论。

### 成本、入口和录像

102 回合共 **4671.94 模拟秒、215543 控制样本**，回合墙钟总和 **1889.20 s**（并行工作者之和）。复用原 195984 参数低层策略；零新增梯度训练、零身体标定。历史运动拟合属于在线计算，已计入运行时；外部预训练与货币成本仍未知。

普通旧／PFL 旧／普通新／PFL 新的估计＋规划＋PI 平均延迟分别为 **0.943／1.231／3.428／4.376 ms**；各回合 p95 的均值分别为 **6.393／7.966／23.655／29.598 ms**。旧版 10 步预测，新版 50 步；新版另保存十个路线坐标、一个出发步及每物体最多 21 条位置／时间历史和运动方向状态。PFL、映射及共享障碍滤波状态容量与前轮相同。新增计算成本没有换来本批导航收益。

入口 [continuation_experiment.py](continuation_experiment.py)：`setup`（24 行）声明协议并整理旧记录；`run`（89 行）保存版本并运行；`freeze`（108 行）冻结；`report`（114 行）生成同批比较、种子不确定性及失败。实际执行复用 `dynamic_experiment.navigate`，仅通过 `navigator` 字段选择新旧规划器。以下在新目录复现最终配置；已查看种子的重跑属于复现，不重新标成独立验证：

```bash
python -m channel_competition.continuation_experiment setup --root channel_competition/results/continuation_reproduction
python -m channel_competition.continuation_experiment run --root channel_competition/results/continuation_reproduction --stage develop --methods ordinary_new bio_new --tasks static_visible dynamic_occluded --workers 3
python -m channel_competition.continuation_experiment freeze --root channel_competition/results/continuation_reproduction
python -m channel_competition.continuation_experiment run --root channel_competition/results/continuation_reproduction --stage validate --workers 3
python -m channel_competition.continuation_experiment report --root channel_competition/results/continuation_reproduction
```

Windows 用 `.venv-go2/Scripts/python.exe`。原始观测、轨迹、各版控制代码与全部失败位于 `results/dynamic_continuation_01/`。三个视频直接重放固定验证的 qpos／mocap，不另运行物理；字幕显示模式、可行候选、路线更换和制动净空：

- [新 PFL 动态遮挡成功，47.96 s](results/dynamic_continuation_01/videos/new_pfl_dynamic_success.mp4)
- [新规划动态失败：第二个障碍运动后接触](results/dynamic_continuation_01/videos/new_planner_dynamic_failure.mp4)
- [同种子同条件旧版：首次横穿处接触](results/dynamic_continuation_01/videos/old_planner_same_case.mp4)

## 动态局部导航与目标转向读出

2026-11-13 按用户要求先升级生物启发算法，再接入动态任务。新增 **90 个物理回合：52 开发、36 固定验证、1 旧路线回归、1 验证案例录像复现**。实现了根据观测等待、减速、左右绕行、后退和继续前进；固定验证的动态安全到达仍只有普通方法 1/6、PFL 版 2/6。**当前结论是动态规划可靠性需要修正，尚未建立生物计算增量。** 原路线、普通记忆库和历史负结果保留。

### 算法、状态与生物依据

新增 [goal_steering.py](../transient_persistent/goal_steering.py) 的 `GoalSteering`（30 行），实现 [Westeinde 等，Nature 2024，Transforming a head direction signal into a goal-oriented steering command](https://pmc.ncbi.nlm.nih.gov/articles/PMC10881397/) 的抽象模型：PFL2／左右 PFL3 接收分别偏移 180°／±67.5° 的航向与共同目标输入，经归一化 ELU 后，PFL3 直接作用于 DNa02，PFL2／PFL3 经 DNa03 间接作用于 DNa02，左右差产生转向。采用论文抽象连接比例 1:4:12；每群 12 个均匀方向单元，统一小误差增益 2.0、转向上限 0.95 rad/s。归一化只用固定角度网格，不使用实验轨迹统计。论文正文、作者模型代码和 2025 更正已核查，来源保存在 [evidence/dynamic_navigation/sources.json](evidence/dynamic_navigation/sources.json)。

生理证据来自成年初期雌蝇；抽象权重参考 hemibrain 1.2.1，没有加载 MaleCNS 实测权重。12 单元均匀采样、机器人增益、世界坐标目标保持与动作表达门属于工程实现。等待时保留目标坐标、暂停转向表达，继续运动时再读出；PFL 群体活动由当前航向和目标计算，不将这些瞬时活动冒称额外的持久神经状态。`predict`（73 行）直接参与候选轨迹预测，`command`（78 行）驱动实际转向，所以该模块会改变动作选择与执行。

三方法共用已经修复的陀螺偏置、几何运输、运动航向约束和停车判断：`single_map` 为普通单映射；`memory_bank` 为普通双映射库；`bio_goal` 为已有可塑映射后端加 PFL 读出。航向、陀螺偏置、各映射参考方位与逆深度及联合协方差继续由 `RegisteredHeading` 维护；地图、感觉时间戳、动作权限、局部规划、PI 和预训练策略相同。生物版同时改变映射后端和转向读出，本轮没有将二者的物理贡献单独分离。

新增共享 [dynamic_sensing.py](../common/go2w/dynamic_sensing.py)：10 Hz、80 ms 延迟、0.025 m 噪声、5 m 范围的障碍检测只给出身份、机身相对位置、半径和采集步。`ObstacleTracks`（48 行）用采集时估计位姿注册，维护每个物体六维位置／速度／加速度及 6×6 协方差；不可见时继续传播。它保存的是障碍运动状态，与地标映射记忆分开。物体轨迹和未来位置仅存在于环境侧。

共享 [dynamic_navigation.py](../common/go2w/dynamic_navigation.py) 的 `LocalNavigator`（83 行）每 0.1 s 比较 25 个候选，用 1.2 s 预测、0.12 s 步长和共同一阶响应模型；0.2 m 网格距离提供绕障终端代价。候选包括不同前视距离、左右偏移、两档速度、三个后退方向及等待。预测实体净空过滤不可行动作，协方差扩展作为不确定性代价。无可行候选时选预测最小净空最大的动作，并记录此情况。每 0.02 s 输出机身命令，近终点接回原停车接口。地图输入只包含目标、边界和静态停车墙；控制器不持有环境事件对象。

### 场景、开发与固定验证

采用“静态／动态障碍 × 地标始终可见／实体几何遮挡”四条件。两个实体方块分别横穿并返回、暂时占据通路后离开；遮挡由物体及墙与地标视线相交产生。障碍由 mocap 逐物理步移动，碰撞只统计机器人与障碍的接触。任务没有额外的地标关系偏移或身体能力变化。参考 [DynaBARN，SSRR 2022](https://www.cs.utexas.edu/~pstone/Papers/bib2html/b2hd-ssrr22-nair.html) 分开改变运动条件，但本场景不是该基准。规划实现是候选轨迹滚动比较；[OA-MPC](https://arxiv.org/abs/2211.09156) 的可达集与终端停止设计作为下一阶段的相关方法依据。

先完成 721 个角度、完整 PFL／去 PFL2 后重匹配小误差增益／普通读出的机制扫描，随后使用种子 20201 开发。52 回合包括三个早期批次、四个单回合诊断及最终 12 回合；全部失败保留。修改集中在网格代价、障碍加速度预测、共同参考系下的测量协方差、无解动作选择及连续距离代价，生物参数与障碍运动规则没有随结果修改。最终开发普通两方法各 4/4 安全完成，生物版 3/4；后一例已到达但净空不足，仍记为安全失败。另有 751 帧离线轨迹诊断，不算物理回合或训练。

保存 `frozen.json` 和 `frozen_code/` 后使用新种子 **20301–20303**：路线长度分别为 7.6／8.4／8.0 m，同时改变镜像与障碍运动相位。三方法 × 四条件 × 三种子共 36 回合。四条件族已在开发中出现，验证新种子及预先规定的几何／时序变化；验证后只增加报告诊断和录像，没有调控制器。成功标准沿用真实位置误差 <0.05 m、航向误差 <0.1 rad、平面速度 <0.04 m/s、转速 <0.08 rad/s，连续停稳至少 0.6 s；分别报告物理到达和控制器宣布完成。安全到达另要求全程无接触、无低于 0.05 m 的保守足迹净空。时限 60 s。

| 固定方法 | 物理到达 | 宣布完成且真实停稳 | 安全到达 | 碰撞回合 | 安全违反回合 | 航向 RMSE rad |
| --- | --- | --- | --- | --- | --- | --- |
| 普通单映射 | 10/12 | 10/12 | 7/12 | 5/12 | 5/12 | 0.02746 |
| 普通记忆库 | 10/12 | 10/12 | 7/12 | 5/12 | 5/12 | 0.02746 |
| 可塑映射＋PFL | 11/12 | 10/12 | 8/12 | 2/12 | 4/12 | 0.02378 |

三方法静态条件均 **6/6 安全到达**；动态条件分别 **1/6、1/6、2/6**。普通两方法最差条件为动态遮挡 0/3；PFL 版两种动态条件均 1/3。三方法各有一次跌倒，没有错误完成声明。安全成功条件下时间为 31.354／31.354／31.375 s，路径效率为 0.7612／0.7612／0.7655。PFL 与普通记忆库均安全的 7 对中，时间差均值 −0.606 s，95% 种子块区间 **[−1.56, +1.23] s**；只有三个种子块，当前没有确立稳定加速收益。

普通单映射和双映射库在全部 12 对中航向、命令与轨迹逐值相同。本任务的映射关系没有改变，仅有间歇可见，额外映射记忆没有产生作用。PFL 实际运动阶段没有进入超过 135° 的反目标区间，故角度扫描中的 PFL2 大偏差作用尚未获得任务检验。不能把本轮结果归因于 PFL2、目标保持或某条连接的独立贡献。

### 失败定位与科研决策

事后诊断显示，所有动态安全失败的首次越界都发生在横穿障碍附近，之前约一秒持续没有可行候选；当时航向误差多数为 0.004–0.022 rad，另一次约 0.070 rad。首个验证种子的动态遮挡普通／生物两版分别在 9.96／9.92 s 首次违反净空，并发生碰撞。生物版第三种子的两个动态条件虽未接触，但保守足迹净空约 −0.036／−0.030 m，同样记为失败。第二种子的生物动态遮挡案例在 35.76 s 安全完成。

上述证据将下一步重点指向**进入横穿区之前的等待位置、停止后续轨迹和可行性保持**；目前的短时最优候选及无解回退不足以完成动态安全导航。保持本轮 PFL 参数，先修共同规划层。已有单路线回归 18.08 s 安全完成，可继续用作接口检查。当前不扩大神经结构，也不把较少碰撞或较小航向误差直接写成可重复的生物优势。

等待均值普通记忆库为 0.550 s、PFL 为 0.433 s，模式切换均值 19.75／14.42；较短失败轨迹也影响这些统计，不能解释为减少了“不必要等待”。尚未单独建立恢复代价、身体状态误写或主动辨识指标；此次实际报告的任务、估计、动作与成本指标见完整 JSON。

### 成本、复现和视频

完整结果：[dynamic_navigation_results.json](dynamic_navigation_results.json)。原始观测、控制记录、冻结配置、各开发版本和逐回合失败位于 `results/dynamic_navigation_01/`。90 回合共 **4046.58 模拟秒、186399 控制样本**，回合墙钟总和 **1142.18 s**（并行工作者之和）；零新增梯度训练、零新增身体标定。复用 195984 参数的低层策略，外部预训练及货币成本未记录。录像复现单独计一个物理回合，不加入独立验证样本。

本批普通估计器为 6 均值＋36 协方差标量＋2 个映射标量，数组 368 字节；可塑后端保存 64 个受限映射权重，估计器数组 2416 字节。PFL 另计算 36 个群体单元、12 个目标输入及 4 个下行单元，实际持久目标为两个坐标。共同障碍跟踪器最多 12 均值＋72 协方差标量。估计器字节数不包含共享规划网格、历史和 Python 对象；64 个权重也不等于 64 个独立自由度。估计／规划／PI 平均延迟普通单映射／记忆库／PFL 为 **0.997／0.991／1.273 ms**，p95 为 **6.399／6.379／7.869 ms**。当前无计算或容量优势。

研究入口 [dynamic_experiment.py](dynamic_experiment.py)：`protocol`（34 行）、`navigate`（54 行）、`mechanism`（178 行）、`physics`（196 行）、`freeze`（214 行）、`decision_diagnostics`（239 行）、`report`（271 行）。以下以新目录复现最终配置；这些已查看种子再次运行属于复现：

```bash
python -m channel_competition.dynamic_experiment mechanism --root channel_competition/results/dynamic_reproduction
python -m channel_competition.dynamic_experiment develop --root channel_competition/results/dynamic_reproduction --workers 3
python -m channel_competition.dynamic_experiment freeze --root channel_competition/results/dynamic_reproduction
python -m channel_competition.dynamic_experiment validate --root channel_competition/results/dynamic_reproduction --workers 3
python -m channel_competition.dynamic_experiment report --root channel_competition/results/dynamic_reproduction
```

Windows 使用 `.venv-go2/Scripts/python.exe`。当前保存批次只重新生成报告可执行 `python -m channel_competition.dynamic_experiment report`。本轮未新增单元测试文件；算法检查来自角度扫描、旧路线回归和实际闭环实验。

录像以保存的完整 qpos 和障碍 mocap 同步渲染，25 fps、双视角；橙线为当时预测轨迹，地标射线反映几何可见性。每个视频旁有源记录及渲染成本 JSON：

- [动态遮挡安全完成，35.76 s](results/dynamic_navigation_01/videos/dynamic_occluded_success_reproduced.mp4)：第二验证种子的明确录像复现；位姿、航向和命令与原记录逐值一致。
- [静态绕行固定验证，30.16 s](results/dynamic_navigation_01/videos/validation_static_detour.mp4)：第一验证种子的原始物理状态重放。
- [动态遮挡碰撞失败，12.28 s](results/dynamic_navigation_01/videos/validation_dynamic_failure.mp4)：第一验证种子的原始物理状态重放。

离线重渲染示例：`python -m common.go2w.simulation_video channel_competition/results/dynamic_navigation_01/validate/bio_goal_dynamic_occluded_s20301.npz --output channel_competition/results/dynamic_failure_replay.mp4`。

## 当前底座：轮足恢复

按用户后续决定，方向二恢复 [Go2-W](../common/README.md#go2-w方向二启用)，方向一保留腿式。`fusion_experiment.calibrate`（31 行）与 `navigate`（173 行）、`joint_experiment.run`（32 行）、`mapping_experiment.navigate`（166 行）、`state_experiment.run`（91 行）均使用 `Go2WBase`；执行器扰动只作用于四个轮电机，感觉恢复轮编码器／轮目标。`transient_persistent` 随本方向恢复轮足接口。轮专用控制和仲裁入口恢复可用，使用原轮足标定和响应库，腿式数据另行保留。

保留原轮足策略、响应标定、映射配置及成功标准，未重训或调参。本轮只复现已见的 `context_bank / stable / seed 19201`：**18.5 s 安全到达**，最终位置误差 **0.01846 m**、航向误差 **0.02251 rad**，零碰撞、零安全违反、零跌倒；上述主要指标与原存档逐项一致。新增 1 个物理回合、22.0 模拟秒（含准备），零新标定、零新训练，外部预训练与货币成本未知。这是恢复检查，不作为独立研究验证或新增算法收益。

[恢复结果](wheeled_restore_results.json)；[本次轮足映射导航视频](results/wheeled_restore_01/videos/wheeled_mapping_restored.mp4)。完整 qpos 记录及复现配置在 `results/wheeled_restore_01/`，视频只离线重放。108 项测试通过，验证了腿式保留及轮足恢复；随后按用户要求用 Git 回退非必要的接口扩展，未追加测试或视频。

方向二继续使用现有 `selective_recall`、`navigation_reliability` 等轮足流程，运行时显式提供所需批次 `--root`。`legged_experiment.run`（11 行）已作为腿式迁移历史入口停用；纯腿式代码与下面的成功／失败数据保留。

## 腿式底座迁移（历史诊断）

此前曾将方向二接到 `common/go2`，使用 12 路腿关节、腿式感觉和新响应标定。下列记录保留当时的平台身份和判断，不代表当前默认底座。

本次实际执行 **3 个物理回合**，另有 13.5 s 腿式动作检查和 5.5 s 初次资源探查。普通导航 **27.32 s 安全到达并停稳**，零碰撞、零安全违反。原映射配置在 **45 s 超时**，最终位置误差 **0.739 m**、航向 RMSE **0.221 rad**；没有跌倒或碰撞，失败完整保留，未据此调参。本轮是底座迁移检查，不是新算法比较或独立固定验证；旧轮足研究结论不继承为腿式结论。零新训练，外部预训练和货币成本未知。完整关节轨迹、普通成功和映射超时均已记录；原预训练策略零机身命令仍有残余运动，不能把动作检查当作精密停车验收。

[结构化结果](legged_results.json)；本地视频：[腿式前进／转向／后退](results/legged_migration_01/videos/legged_motion.mp4)、[腿式普通导航成功](results/legged_migration_01/videos/legged_navigation.mp4)、[映射直接迁移超时](results/legged_migration_01/videos/legged_mapping_timeout.mp4)。视频由实际 19 维 qpos 离线重放，不重新运行策略。107 项测试覆盖旧算法与新的无轮模型、12 关节感觉／动作、增益恢复和轮足冻结边界。

**以下原研究结果和冻结协议属于 Go2-W。** 方向二恢复该平台，已有参数和研究判断继续保留；腿式诊断单独计账，新运行不覆盖历史数据。

2026-11-12 按用户要求融合原方向二、三。研究机器人在不完整或冲突的感觉下，如何判断自身有效运动能力，并据此调整导航。保留目录名以复用代码；[transient_persistent](../transient_persistent/README.md) 作为状态算法组件；方向一保留底层物理与负结果。S/P 与 Go2-W 仍是两套独立身体。

本文机器人实验均为 MuJoCo 仿真；“真实到达”指用物理状态核验控制器的到达声明，不表示实机部署。项目范围内自主推进；大规模破坏性仓库操作、真实硬件动作及明显超出研究目标的事项须另行确认。当前没有执行真实硬件动作。

## 选择性映射调用与机制筛选

在修复后的共同估计、运动约束和停车接口上，新增线索变化／恢复／重现、跨线索差值选择、参考校正后再学习，以及实际记忆读出的记录。本轮完成 **48 个物理回合：16 开发＋32 固定验证**；另有 48 次同输入重放。完整结果为 [selective_recall_results.json](selective_recall_results.json)，输入轨迹、协议、冻结代码和视频位于 `results/selective_recall_01/`。旧结果保留。

当前可证伪的问题是：相同航向不确定性会同时影响两条线索，比较它们的差值是否有助于判断映射冲突；发生冲突时，熟悉经验是否提供超出普通创新似然的选择价值？**结果支持继续使用普通记忆库，但不支持继续扩大本次熟悉度先验候选。** 这不是对完整果蝇模型的否定，也没有建立新的神经计算贡献。

### 算法及证据边界

`transient_persistent/cross_cue_mapping.py` 的 `CrossCueHeading`（22 行）复用航向、陀螺偏置、每个映射的参考方位与逆深度，以及完整联合协方差。对两个线索构造创新差 `e_i-e_j`，方差使用 `(H_i-H_j) P (H_i-H_j)^T + R_i + R_j`，消去共同航向与相同时龄的陀螺运输项，保留交叉相关性。冲突时先采用支持参考的线索校正航向，再让被隔离的线索积累证据、形成新映射，避免由当前被拒绝线索直接改变其学习目标。信息不足时仍可能无法判断哪条线索错误，没有一般故障可辨识性保证。

普通选择用归一化创新及方差；候选另加由实际接受观测时长形成的熟悉度先验，`familiarity_seconds=2`。内容存储与当前使用分开：每条线索最多两个映射，按当前几何预测和创新量选择；不一致时隔离，持续一致 0.4 s 且航向不确定性足够小时才新建；不活动映射保留并随联合参考系运输。再次见到同一身份不自动恢复原映射。新增不可变记忆编号与实际读取步只用于诊断，不参与决策。

[Basnak 等，2025，Multimodal cue integration and learning in a neural representation of head direction](https://pmc.ncbi.nlm.nih.gov/articles/PMC12321575/) 支持熟悉／有信息线索对航向表示及其他线索重映射的影响。实验使用成年初期处女雌性果蝇、固定头部球形跑台和 EPG 成像；不是雄蝇 MaleCNS 连接测量。这里的差值似然、有限映射库、协方差和经验先验均为**工程计算假设**，没有复现该论文完整突触学习方程；使用相同先验的普通概率选择可以实现相同计算。此前完整可塑模型及其负结果仍保留，不能用这个简化候选代表所有生物可塑性。

四种开发方法为单映射覆盖 `single_map`、普通双映射库 `context_bank`、普通差值选择 `contrast_recall`、增加熟悉度先验的 `familiar_recall`。共同前端、低层策略、控制权限和导航接口不变。在线估计输出航向及偏置校正后的角速度，影响路线跟踪、转向和可确认停车；本轮没有新增路线规划器、身体记忆或主动辨识。

### 开发、冻结与退出依据

沿用原地图、可见性与驱动条件，四任务为稳定近地标、较晚出现的 tag42 关系变化、较早出现的 tag17 关系变化，以及 tag42 变化叠加已有驱动能力下降。变化是在环境侧对检测方位加 0.35 rad，进入路线归一化 x 区间 `[2.1,2.7)` 与 `[6.15,6.75)` 时发生，离开后恢复；模拟的是检测方位标定偏移，**不是移动实体地标或渲染相机**。时间戳按采集时刻施加，延迟包只包含身份和方位。事件表、真实位置、偏移及未来阶段不进入控制器。

开发重放使用前轮已查看的 3 条物理记录、种子 18201，构造四组相同输入序列；每方法仅比较三种映射过程噪声 `1e-7 / 2e-5 / 2e-4`，按最差任务航向 RMSE 选择，四方法均选 `2e-4`。48 次重放不是 48 个物理回合，也不是独立导航验证。额外用一条 904 帧输入比对修改前后默认估计器，状态逐值一致；两个估计器共处理 1808 帧，该兼容检查单独计费。

16 个开发物理回合全部安全完成。熟悉度版与普通差值版在全部参数／任务重放中航向逐值相同，在四个开发物理任务中命令与轨迹也逐值相同；先验没有改变一次参考选择。差值版与原普通记忆库重放最大航向差仅 0.00000437 rad，但闭环不完全相同：叠加驱动变化时完成时间为 22.90 与 21.40 s，没有稳定增量。于是**停止扩展熟悉度先验和差值候选**，仅冻结单映射与普通记忆库继续核验；没有依据负结果另换地图寻找优势。

保存 `frozen.json` 与 `frozen_code/` 后，在四任务上运行新种子 **19201–19204**，共 32 回合。所有参数、成功标准和控制器保持冻结。验证后只修正后处理的延迟事件对齐、增加真实停留诊断及视频文字，并补齐重放比较的自动生成；控制器未调参。新的到达时间和读取延迟属于事后解释，不能追认为预先选定主指标。

### 任务表现与失败解释

| 固定方法 | 实际达到真实停车条件 | 宣布完成且真实停稳 | 碰撞／安全违反／跌倒 | 宣布成功条件下时间 s | 航向 RMSE rad | 成功条件下路径效率 |
| --- | --- | --- | --- | --- | --- | --- |
| 单映射覆盖 | 16/16 | 13/16 | 0/0/0 | 19.242 | 0.02438 | 0.8617 |
| 普通记忆库 | 16/16 | 16/16 | 0/0/0 | 18.635 | 0.01724 | 0.8687 |

冻结主指标要求控制器宣布完成，且真实位姿／速度条件持续至少 0.6 s；“实际达到”另按整条物理记录中首次满足该停留条件回看。两组都实际到达，不能将 13/16 对 16/16 写成真实可达能力的差异。均无错误完成声明。单映射最差条件是 tag17 变化，只确认 1/4；记忆库各条件均确认 4/4。仅四个种子块、固定地图与事件族，不能外推为一般可靠性或安全保证。

三次单映射超时分别是 tag17 变化的 19201、19203、19204：终点位置误差为 4.6、6.7、0.4 mm，真实连续停稳 22.24、23.44、21.60 s。覆盖旧参考后估计不确定性约 0.063–0.064 rad，航向完成判据上界约 0.131 rad，超过原 0.1 rad 门限，故拒绝宣布。它们是**已到达但任务无法确认完成**，不是碰撞或未抵达。保留该失败，没有放宽停车门限。

双方均确认成功的 13 对中，记忆库时间差为 −0.494 s，95% 种子块区间 **[−1.524, +0.687] s**，不支持普遍加速。事后按首次真实停稳看，全部 16 对时间差 −1.516 s，区间 [−2.101, −0.777] s；这解释轨迹行为，不能替换冻结主指标。稳定条件两者相同；tag42 单独变化时记忆库航向误差反而较大（0.01931 对 0.01626 rad）、略慢（18.21 对 17.88 s）。收益集中在已学参考恢复及特定组合，不是全部条件最优。区间均按种子块重采样，条件于这四任务，不把连续帧视为独立样本。

事后读取诊断按**实际送达包的采集偏移**对齐：记忆库在 36 次已见关系回归时都读出原记忆；重新开始读取所需观测数中位数为 1，单映射为 12。全部 48 次变化中记忆库均重新读取，单映射 3 次在下一阶段前仍未读取；已恢复读取事件的平均等待分别为 0.110、0.932 s，包含不可见时间。读取编号和延迟仅证明如何使用记忆，不自动代表内容正确、正确故障归因或生物特异性。感觉—身体错误更新、独立身体能力误差、主动辨识信息收益在本轮未测，不能填零。

### 成本、入口与视频

48 个物理回合共 **1161.10 模拟秒、49559 控制记录**，回合墙钟总和 **251.89 s**（3 工作者之和，非整批耗时）；48 次开发重放处理 45828 帧、3.17 s，兼容比较另为 0.099 s。零新增梯度训练、零新增身体标定，复用 6 回合标定；外部 195984 参数策略的预训练与货币费用未知。融合累计 **1138 个物理回合**，保留的方向二／三总计 1578，不包含全部方向一历史实验。

状态／规划／PI 平均计算时间两者约 **0.276 ms**。稳定时两者都是 6 均值、36 协方差标量；变化后记忆库为 8 均值、64 协方差标量，估计器数组 624 字节，对照 368 字节，另有相同的最多 41 条／246 数值运动历史。Python 对象与诊断元数据不包含在数组字节数内。记忆库使用更多容量，因此没有同容量或内存效率优势声明。候选的经验计时状态及所有回合容量均保存在结果中。

实现入口：[selective_recall.py](selective_recall.py) 的 `configuration`（30 行）、`tasks`（40 行）、`replay`（64 行）、`physics`（108 行）、`freeze`（120 行）、`transitions`（136 行）及 `report`（174 行）；估计器见 [cross_cue_mapping.py](../transient_persistent/cross_cue_mapping.py)，公共调用见 `mapping_experiment.navigate`（166 行）。5 项新测试覆盖共同不确定性消去、共同创新非冲突、先校正再重映射、先验在有歧义的合成输入中可改变选择，以及偏移只在采集时施加。合成测试证明分支可用，不算导航优势证据。

复现时使用新目录；已有数据禁止覆盖。在仓库根执行，Windows 将 `python` 替换为 `.venv-go2/Scripts/python.exe`：

```bash
python -m channel_competition.selective_recall replay --root channel_competition/results/recall_reproduction
python -m channel_competition.selective_recall pilot --root channel_competition/results/recall_reproduction --workers 3
python -m channel_competition.selective_recall freeze --root channel_competition/results/recall_reproduction
python -m channel_competition.selective_recall validate --root channel_competition/results/recall_reproduction --workers 3
python -m channel_competition.selective_recall report --root channel_competition/results/recall_reproduction
python -m unittest tests.test_cross_cue_mapping tests.test_registered_mapping tests.test_navigation_reliability tests.test_sensory_mapping
```

重放依赖本地前轮轨迹。`freeze` 固定本研究已作出的候选退出决定，不是通用自动科研选择器；重跑这些已查看种子仅为复现。`report` 从保存轨迹计算方法差异，无需手工创建比较文件。

三个交付视频来自首个固定验证种子 19201 的完整 qpos 离线 MuJoCo 渲染，25 fps、双视角；包含偏移、实际读取记忆与真实停留的评价叠字，不重新执行物理，也不将文字输入控制器：

- [记忆保留与重新调用成功](results/selective_recall_01/videos/context_recall_success.mp4)
- [相同任务：覆盖后已经到达、仍未确认完成](results/selective_recall_01/videos/overwrite_unconfirmed.mp4)
- [记忆调用叠加驱动能力变化](results/selective_recall_01/videos/recall_with_drive_change.mp4)

重新渲染示例：`python -m common.go2w.simulation_video channel_competition/results/selective_recall_01/validate/context_bank_familiar_cue_cycle_s19201.npz --output channel_competition/results/recall_example.mp4`。旁车 JSON 记录源轨迹与渲染成本；保留的早期通用超时字幕版本不是额外实验回合。

**科研判断：普通映射保留与选择性调用具有当前任务价值，主要体现在恢复参考后更及时确认完成；熟悉度先验未贡献可测增量，停止扩大该候选。** 尚未证明神经结构、同容量效率或未见地图泛化优势。下一阶段沿用这个可追踪基线；如再投入具体生理机制，必须明确其增加的计算内容与等效普通对照，而不能把已由普通记忆库解释的收益重新归给它。

## 可靠性修复与固定验证

按最新要求，先修启动航向和错误停车声明，没有增加新的神经结构。新增 **72 个物理回合：12 开发、60 固定验证**，另有 45 次旧观测重放。结果保存在 [navigation_reliability_results.json](navigation_reliability_results.json)，原始数据、冻结协议和视频在 `results/navigation_reliability_01/`。此目录为本地实验产物；旧结果没有被覆盖。

### 修复的计算与信息边界

零航向原来只是算法先验，站立准备已使机身偏转约 0.04 rad。未知地标映射不能凭空提供世界方向，而过小的先验方差还掩盖误差。本轮保持零均值，将两种修复版初始标准差统一改为 0.08 rad；不读取逐回合真实航向，也没有重新放置机器人。

增加普通的运动方向约束：在非重叠 0.8 s 窗口中，要求测得位移至少 0.20 m、前进命令至少 0.15 m/s、测得角速度至多 0.22 rad/s、转向命令至多 0.25 rad/s。由 XY 位移方向和窗口内陀螺积分推算当前航向，使用 0.04 rad 侧滑标准差余量和位置噪声项；与预测相差超过 0.25 rad 时不注入。已有动作和 XY 历史成为有条件的参考约束，不是新增指南针。**持续侧滑仍可能使该假设错误；低速、倒车和急转时不提供这种约束。** 没有宣称完成一般不可辨识性问题。

状态继续是航向、陀螺偏置和地标映射，联合几何版另含每个地标的逆深度。约束通过联合协方差校正参考系，未使用的映射也随其交叉相关性运输；不把参考系变化算作新的局部关联学习。两种普通估计器获得完全相同的运动约束、启动先验与停车权限。几何、选择性更新和历史生物后端均保留，未在这一轮改写其学习规则。

完成声明改为：估计位置误差加 8 mm 余量小于 5 cm，航向误差加两倍局部标准差小于 0.1 rad，平面速度低于 0.025 m/s、角速度低于 0.05 rad/s，连续保持 1 s。平面速度采用 0.12 s 有符号向量滤波，避免将差分噪声的正值幅度当作持续运动；同时检查侧向速度。真实评价仍要求原位姿／速度条件连续满足 **0.6 s**，45 s 截止时间及安全边界不变。两倍标准差是工程余量，**不是已经校准的安全概率**。

### 开发与冻结

开发重放复用上一轮已查看的 9 条联合几何轨迹，每条运行 5 个配置，共 45 次，不能作为新的独立样本。原联合几何平均航向 RMSE 为 0.0588 rad，仅放宽先验后为 0.0563，加入运动约束后为 0.0169；修复普通映射 EKF 为 0.0290。没有做网格搜索，只有一个运动约束配置。

第一次 6 个物理开发回合均超时：机器人已真实停稳，但未滤波的速度噪声不断重置过严的观测停车计时。全部保留为失败，原停车实现保存为 `development_unfiltered_completion.py`。修正有符号速度滤波与观测保持时间后，第二次 6 回合全部安全完成，耗时 17.92–23.56 s。开发均用已知种子 17201；新增停车判定是两版开发修改，不称零标定选择成本。

随后保存 `frozen.json` 和 `frozen_code/`，固定全部参数、原地图、标定表和导航配置，再运行 **18201–18205** 五个新种子。三场景为原 `new_mirror`、`new_drive` 和 `near_cue_boundary`，四方法各 15 回合；既有场景的新种子验证，不是未见地图泛化。看到验证后没有调整控制参数或重跑筛选。后处理只分开估计误差与真实目标误差字段，并增加视频清单，没有改变实验结果。

### 实际结果

| 方法 | 安全真实到达 | 错误完成声明 | 成功条件下时间 s | 航向 RMSE rad | 成功条件下路径效率 | 状态＋规划＋PI 均值 ms |
| --- | --- | --- | --- | --- | --- | --- |
| 原映射 EKF | 14/15 | 1 | 21.551 | 0.05243 | 0.8371 | 0.197 |
| 修复映射 EKF | 15/15 | 0 | 20.823 | 0.03026 | 0.8501 | 0.213 |
| 原联合几何 | 12/15 | 3 | 24.280 | 0.06401 | 0.8084 | 0.241 |
| 修复联合几何 | 15/15 | 0 | 19.729 | 0.01878 | 0.8588 | 0.258 |

60 回合全部零碰撞、零安全约束违反、零跌倒。最差场景安全到达分别为 4/5、5/5、3/5、5/5。共同安全成功案例中，修复映射 EKF 比原版快 **0.859 s，95% 种子块区间 [0.579, 1.252]**（14 对）；修复联合几何快 **4.613 s，区间 [3.460, 5.683]**（12 对）。时间均值只在成功条件下计算，不能忽略失败；结构化结果另列失败、完整时长和全部配对。修复联合几何的速度估计 RMSE 为 0.0856 m/s，原版为 0.0809，没有所有内部指标均改善的结论。

每个场景只有 5 个独立种子；5/5 的任务级 Wilson 95% 区间约为 [0.566, 1]。方法差异按种子块重采样，避免把同种子的三个场景或连续帧当作完全独立样本。到达率差异区间仍包含零，不能由这批小样本宣布总体风险保证。原两种估计器的轨迹内两倍标准差覆盖率均值为 32.1%／25.8%，修复后为 87.7%／99.8%；后者可能偏保守，尚未完成概率校准，覆盖率的连续帧不是独立统计样本。

验证失败全部来自旧方法：原联合几何在近地标 18201、镜像 18202、近地标 18202 宣布停车时，真实连续停留为 0.52、0.12、0 s；原映射 EKF 在近地标 18203 为 0.06 s。均低于原 0.6 s 标准。不能因终点接近目标或没有碰撞就改判成功。修复组在本次验证中无失败，但侧滑、未知地图、关联视觉错误和真实硬件仍未验证。

### 成本、代码与视频

新增物理 **1942.48 模拟秒、84380 控制记录**，回合墙钟总和 408.51 s（3 进程，不是整批经过时间）。45 次重放使用 54920 记录、2.56 s。零新增梯度训练、零新增身体标定回合，复用 6 回合既有能力标定；195984 参数外部策略的预训练和货币费用未知。视频离线渲染另在旁车 JSON 计时，不新增物理回合。融合研究累计 **1090 回合**。

两种映射 EKF 仍为 4 个均值、16 个协方差标量；联合几何为 6 个均值、36 个协方差标量。运动约束额外保留最多 41 组时间／位置／陀螺／命令，共 246 个数值，另有停车速度滤波和计时状态。它增加计算及内存，没有容量或算力优势声明。估计器数组、窗口容量和排除的 Python 容器开销分别报告，不能将均值维数等同于总存储。

实现入口：`navigation_reliability.py` 的 `methods`（23 行）、`plan`（33 行）定义版本与协议，`replay`（51 行）重放，`physics`（88 行）执行批次，`freeze`（103 行）冻结，`report`（115 行）汇总；共用 `mapping_experiment.navigate`（166 行）。`transient_persistent/motion_heading.py` 的 `MotionHeading.update`（32 行）产生运动约束；两个估计器的 `correct_heading` 更新联合参考。`common/go2w/completion.py` 的 `ObservedCompletion.update`（26 行）判断停车，`simulation_video.render`（29 行）渲染记录。5 项新行为测试覆盖启动校正、不可用运动、闲置参考运输、停车余量及速度噪声；与原映射测试共 17 项。

在仓库根目录执行，Windows 使用 `.venv-go2/Scripts/python.exe` 替代 `python`：

```bash
python -m channel_competition.navigation_reliability replay --root channel_competition/results/reliability_reproduction
python -m channel_competition.navigation_reliability pilot_filtered --root channel_competition/results/reliability_reproduction --workers 3
python -m channel_competition.navigation_reliability freeze --root channel_competition/results/reliability_reproduction
python -m channel_competition.navigation_reliability validate --root channel_competition/results/reliability_reproduction --workers 3
python -m channel_competition.navigation_reliability report --root channel_competition/results/reliability_reproduction
python -m unittest tests.test_navigation_reliability tests.test_registered_mapping tests.test_sensory_mapping
```

重放依赖保存在本地的前轮轨迹；仅复现新物理验证可从 `freeze` 开始。已用种子重跑属于复现，不是再次独立验证。数据输出目录不能重复使用；重新生成历史失败第一版时还需使用保留的未滤波停车源码，不可用当前默认版冒充旧实现。

本轮视频均为真实记录状态的 MuJoCo 双视角渲染，25 fps，带时间、净空和真实停车计时：

- [镜像绕障与停车](results/navigation_reliability_01/videos/validated_mirror.mp4)
- [驱动响应下降与恢复](results/navigation_reliability_01/videos/validated_drive_change.mp4)
- [近地标条件：修复联合几何](results/navigation_reliability_01/videos/validated_near_cues.mp4)
- [相同近地标条件：原联合几何错误宣布完成](results/navigation_reliability_01/videos/original_false_completion.mp4)

例如重新渲染：`python -m common.go2w.simulation_video channel_competition/results/navigation_reliability_01/validate/repaired_registered_ordinary_near_cue_boundary_s18201.npz --output channel_competition/results/new_clip.mp4`。路线和文字属于离线评价显示，不是视觉导航输入。

**科研判断：继续使用修复后的普通联合几何作为工程基线；本轮收益已由普通运动约束、启动不确定性和停车判定充分解释。** 这解决了现有三个场景中的已知可靠性缺口，尚无新的生物机制贡献。不继续扩张已经存在精确普通替代的受限神经表示。完整果蝇模型仍保留；后续若投入感觉映射可塑性或旧经验调用，应在这个共享可靠前端上单独检验适应／复用收益，不能把本轮工程修复再次算给生物回路。身体能力记忆和主动辨识仍未在本轮实现。

## 科学问题与创新性审查

**宽泛的“感觉／执行异常分离＋状态保持＋适应规划”已经有明确先例，不能作为新方法贡献。** 当前聚焦移动导航中感觉映射的有效性、更新和调用。原论文模型与 63 回合负结果保留；前轮联合偏置／几何估计、记忆调用及参考系校准新增 35 个物理回合，固定验证旧 EKF／新普通／新可塑为 9/9、8/9、8/9，受限可塑表示有精确普通替代。后续普通可靠性修复见上节；不能把工程估计收益重新归因于神经结构。[映射算法修订](#映射算法修订联合几何估计与选择性调用)保留前轮完整判断。

2026-11-12 定向检索原始论文、作者页面和正式元数据，覆盖用户要求的九类工作。下表“边界”描述所读论文的明确假设或实验，不把检索未命中作为整个领域的空白证明。

| 已核实的标题、年份与发表状态 | 方法与实验证据 | 对本研究的约束 |
| --- | --- | --- |
| Kumar 等，**RMA: Rapid Motor Adaptation for Legged Robots**，RSS 2021；[作者页](https://ashish-kmr.github.io/rma-legged-robots/) | 基础策略与根据本体状态／动作历史推断环境嵌入的适应模块；A1 实机跨地面、载荷变化 | 动作历史适应不是新思想；有效潜变量不等于可解释地区分传感偏差与执行能力，也不等于障碍路线选择 |
| Margolis 等，**Rapid Locomotion via Reinforcement Learning**，RSS 2022；[作者页](https://agility.csail.mit.edu/) | 速度课程与在线系统辨识，Mini Cheetah 实机高速跑转、地面变化及扰动适应 | RMA 后续运动适应对照；共享底座本身可能吸收能力变化，必须量测剩余缺口 |
| Guttikonda 等，**Context-Conditional Navigation with a Learning-Based Terrain- and Robot-Aware Dynamics Model**，ECMR 2023；[论文记录](https://arxiv.org/abs/2307.09206) | TRADYN 用 Neural Processes 推断机器人上下文，结合地形特征预测动力学并规划；二维独轮车模拟 | 机器人／地形分离及规划价值已有先例；2024 更正不改变会议年份 |
| Achterhold 等，**Learning a Terrain- and Robot-Aware Dynamics Model for Autonomous Mobile Robot Navigation**，2024 扩展稿；[全文](https://arxiv.org/html/2409.11452v1) | 增加噪声分析与 MPC 评价；明确全状态可观测、地形图先验已知；高状态观测噪声下校准可能劣化 | arXiv 记录为投稿 Robotics and Autonomous Systems，本轮未确认正式卷期。系统性偏差和部分可观测是相关边界，不自动构成新颖性 |
| Fahmi 等，**STANCE: Locomotion Adaptation Over Soft Terrain**，IEEE T-RO 36(2)，2020；[机构全文入口](https://iris.unitn.it/handle/11572/336534) | 在线柔顺性估计＋接触一致全身控制；HyQ 模拟／实机跨软硬地面 | 接触参数适应已有实机支持；速度失配不能直接称为摩擦估计 |
| **Online estimation of friction constraints for multi-contact whole body control**，Humanoids 2017；[IEEE](https://ieeexplore.ieee.org/document/8246896/) | 增加切向力，结合力矩感觉／滑动检测估计摩擦；模型及 ESCHER 验证 | 辨识摩擦需要合适激励和观测，当前接口没有相同的实测接触力 |
| Himanshu 等，**Fault tolerant self-reconfigurable waypoint guidance for mobile robots under actuator faults**，Journal of the Franklin Institute 362(10)，2025；[原文](https://www.sciencedirect.com/science/article/pii/S0016003225002285) | 模型故障隔离、控制分配重构、轮式机器人航点跟踪；模拟及实机 | 故障诊断后改变控制并继续导航已有先例，需比较任务表现及重配置代价 |
| Hasan、Rossi，**Joint Sensor and Actuator Fault Diagnosis for Autonomous Ships**，IFAC-PapersOnLine 58-20，2024；[原文](https://salvoros.folk.ntnu.no/pub-pdf/conferences/2024%20ifac.pdf) | 状态扩增、带遗忘因子的自适应 EKF，同时估计传感／执行故障；数值模拟 | 联合状态—参数估计及遗忘属于普通替代，不能重新命名为神经创新 |
| Ragan 等，**Online tree-based planning for active spacecraft fault estimation and collision avoidance**，Science Robotics 9(93)，2024；[出版页](https://doi.org/10.1126/scirobotics.adn4722)、[作者数据](https://datadryad.org/dataset/doi%3A10.5061/dryad.xgxd254r1) | s-FEAST 结合边缘化滤波、信念树搜索及概率安全约束，主动区分同时存在的传感／执行故障；航天器地面模拟平台实验 | 最直接的重合。“相似误差、不同原因、安全辨别动作”不能主张首次；恢复残留和成本需另行比较，不能只换机器人 |
| Ni 等，**Safe, Real-Time Active Model Discrimination and Fault Diagnosis for Nonlinear Systems via Differentiable Reachability**，RA-L 作者接受稿，2026-10；[全文](https://mornik.web.illinois.edu/wp-content/uploads/NOCC26.pdf) | 有限故障模型、区间可达集、输出集合分离及安全输入优化；包括差速实机、四足导航；报告优化小于 50 ms | 50 ms 是计算耗时，不是总诊断延迟。保证依赖模型集合和扰动界；安全主动辨别无需生物结构即可实现 |
| Klenske、Hennig，**Dual Control for Approximate Bayesian Reinforcement Learning**，JMLR 17(127)，2016；[期刊](https://jmlr.org/beta/papers/v17/15-162.html) | 近似贝叶斯规划同时考虑动作对未来信念及任务代价的作用；数值系统 | 信息获取与任务执行的权衡属于双重控制，增加信息奖励不构成新原则 |
| Navsalkar、Hota，**Data-Driven Risk-sensitive Model Predictive Control for Safe Navigation in Multi-Robot Systems**，ICRA 2023；[IEEE](https://ieeexplore.ieee.org/document/10161002/) | 预测误差经验分布、Wasserstein 分布鲁棒 CVaR 碰撞约束；Gazebo 多无人机 | 风险规划已有强方法；本轮几何安全包络不等于概率安全保证 |
| Fan 等，**STEP: Stochastic Traversability Evaluation and Planning for Risk-Aware Off-road Navigation**，RSS 2021；[论文](https://roboticsproceedings.org/rss17/p021.pdf) | 不确定性通行性图、CVaR 和运动约束 MPC，轮式及足式野外平台 | 应评价真实任务与恢复，不仅是估计 RMSE |
| Puthumanaillam 等，**GUIDEd Agents: Enhancing Navigation Policies Through Task-Specific Uncertainty Abstraction in Localization-Limited Environments**，RA-L 11(3):2999–3006，2026；[正式元数据](https://experts.illinois.edu/en/publications/guided-agents-enhancing-navigation-policies-through-task-specific/)、[作者页](https://guided-agents.github.io/) | TSUM 表达任务各区域的定位精度需求；策略权衡高精度定位代价，含水面机器人任务 | 初稿 2024、正式期刊 2026。任务相关信息价值已有实现，应测能力信息的条件价值 |
| Choi 等，**BRACE: Belief-guided Residual Adaptive Control for Safe Navigation under Unknown Disturbances**，2026-11-07 预印本；[全文](https://arxiv.org/html/2611.10938v1) | 快／慢 IMM 从预测残差估计扰动，条件化高层残差参考策略，共用 LQR；仿真及 Crazyflie 风扰实验 | 高层适应及快慢信念已有实现；未核实会议／期刊录用 |
| **BRACE: Adapting Whole-Body References for Force and Terrain Aware Humanoid Motion Tracking**，2026-10 预印本；[记录](https://arxiv.org/abs/2610.07052) | 不同的同名工作：G1 全身参考对力／地形适配、教师蒸馏 | 必须与导航 BRACE 区分，不能根据缩写推断内容 |
| Zhang 等，**FlyCNS: Connectome-Grounded Information Organization for Communication-Constrained Embodied Control**，2026-09 预印本；[全文](https://arxiv.org/html/2609.28816v1) | BANC 方向结构统计作弱通信先验，局部肢体控制＋全局协调；Go1 仿真比较学习路由 ASYM、周期路由、全通信 | 不是 MaleCNS 逐细胞控制器；每次训练约 2.064 亿交互。控制／通信取舍不等于低样本故障适应，跟踪分数不是导航成功率 |
| Basnak 等，**Multimodal cue integration and learning in a neural representation of head direction**，Nature Neuroscience 28:1729–1740，2025；[原文](https://www.nature.com/articles/s41593-024-01823-z) | 航向群体记录、多模态冲突和重映射；有信息／熟悉的线索影响更大；可塑感觉突触的环吸引子模型解释 | 突触变化由模型及群体活动间接解释，不能说直接测得全部权重；现有逆创新方差不是原文 Hebbian 方程，也不是身体故障估计器 |
| Mussells Pires 等，**Converting an allocentric goal into an egocentric steering signal**，Nature 626:808–818，2024；[原文](https://www.nature.com/articles/s41586-023-07006-3) | 航向及目标方向经中央复合体转为身体坐标转向读出 | 支持状态与动作读出分离，不支持直接诊断轮电机故障 |
| Westeinde 等，**Transforming a head direction signal into a goal-oriented steering command**，Nature，2024；[原文](https://www.nature.com/articles/s41586-024-07039-2) | PFL3 左右群体驱动转向方向，PFL2 在大目标偏差时提高转向强度；记录及操纵 | PFL2 不能简单称前进速度通道；需与普通角误差控制及匹配非线性增益比较 |
| Dan 等，**A neural circuit architecture for rapid learning in goal-directed navigation**，Neuron 112(15)，2024；[原文](https://doi.org/10.1016/j.neuron.2024.04.036) | 操作性目标学习，航向／目标表征共同演化，结构化可塑回路模型 | 给出快速目标学习动机，与持续身体能力估计仍有计算距离 |
| Kathman 等，**Neural dynamics for working memory and evidence integration during olfactory navigation in Drosophila**，Nature Communications 17，2026；[原文](https://www.nature.com/articles/s41467-026-75945-2) | 气味证据累积、丢失后的持续目标活动及沉默干预；记忆时间与羽流任务关系 | 支持任务相关保持／释放，不证明长记忆总有益或能区分传感与身体异常 |
| Bates 等，**Distributed control circuits across a brain-and-cord connectome**，Nature，2026；[原文](https://www.nature.com/articles/s41586-026-10735-w) | BANC 解剖分析支持局部感觉运动环、选择性长程连接与分布控制 | 解剖影响路径不是机器人动力学因果模型；BANC 与 MaleCNS 不能混称。本地 MaleCNS 的独立核查见下文 |

由此否定三项贡献表述：首次联合感觉／执行诊断、首次通过状态改变高层导航、首次以快慢记忆处理变化。尚可研究的是**特定任务与预算内的可重复增量**，例如减少把暂时错误写入持续能力模型的代价。联合 EKF、RLS＋变化检测／IMM 及匹配遗忘时间的普通状态分离是必要对照。

## 分阶段推进与评价原则

当前只保留一个主假设：**在相同感觉、动作和开发预算下，限制缺乏独立运动证据的身体模型写入，并依据恢复证据释放补偿，能否减少感觉／身体状态间的错误更新及其导航代价？** 新颖性不能来自“采用神经网络”或“联合诊断”本身。它可由普通联合估计、状态分离或遗忘机制否定；是否需要生物连接组织由后续同预算增量决定。

| 阶段 | 已有证据与推进条件 |
| --- | --- |
| 1. 调研与问题选择 | 已审查机器人适应、联合故障辨别和具体果蝇机制；宽泛首次性主张已否定。按物理可辨识性、可证伪增量和成本选择上述主假设，不推进所有候选 |
| 2. 任务价值／可辨识性先导 | 650 回合信息价值研究支持身体信息在可靠感觉下的有限效率价值；不能据此认为已能在线辨认原因。原始标定显示响应不随轮增益单调变化，须检查动作激励和模型有效域 |
| 3. 普通闭环 | 新增 78 开发＋192 固定验证回合。普通五状态估计处理了本任务的相关漂移失败，但共同成功案例更慢；身体评分参与规划的时间增量区间跨零。联合偏置模型出现错误停车，不能把其失败当神经创新证据 |
| 4. 最小生物候选 | 已实现持续环形活动和局部 ER→EPG 塑性方程；不可见身份暂停改写为单独工程变体。生物证据足以支持试验，性能／效率增量仍须验证 |
| 5. 公平比较与独立验证 | 旧 480／192 回合分别验证信息价值／普通基线；新 45 回合固定参数比较映射 EKF、塑性环、保留版及两个无学习对照。容量与搜索预算不相同，已披露；后加 9 回合距离诊断不算独立验证 |
| 6. 机制归因与研究决策 | 对有效导航结果再区分普通估计、状态分离、选择性更新、时间尺度和具体连接组织。无效果、只有取舍或普通方法已解释时据实收窄／停止，不把所有消融都列成必跑清单 |

**安全、效率和成本分别报告，不强制加权合成。** 新比较先报告真实／安全到达、碰撞和安全违反的完整分母，再比较相同安全标准下的任务时间和路径效率；达到相同任务性能时再比较交互、标定及计算成本。双方均安全到达的配对耗时是有条件的比较，必须公布配对数量，不能删掉其他失败后宣称整体更优。旧协议的 45 秒失败／不安全惩罚时间保留为历史预定统计，不把它当作安全与效率的充分替代，也不追改冻结结果。

每回合重置状态；控制帧仅用于计算该回合的误差、恢复积分等指标，不提供独立样本量。报告逐回合数据、每个种子的结果，以及完整配对种子块重采样区间；固定条件内每种子一个独立回合时，可另报该条件的二项比例区间。不同条件复用同一种子会相关，不将所有回合机械视为同分布独立试验。只有两张地图或少量种子时，明确区间的条件范围；零次碰撞或全成功不证明总体风险为零。

有效结果还必须检查**是否存在同等效果但更简单的替代计算**。行为上的计算等效可以由依赖关系与针对性输出检查支持；统计上的性能等效则需要事前定义有意义的容忍范围及适当验证，不能用“区间跨零”冒充等效。没有有意义增量时结束当前候选，保存代码、失败、成本和数据，再调整科学问题，不通过持续加层、加状态或加门控延续候选。

## 架构与可观测性

已实现链路为：时间戳位置／航向／陀螺及历史动作 → 普通运动状态与感觉一致性估计 → 可选身体响应模型评分 → 已知路线及速度／制动规划 → 公共终点跟踪器、PI、预训练策略、PD → MuJoCo。真值仅用于评价、环境施加、明确命名的辅助组和离线标定；不重训低层。

| 状态 | 更新、保留、释放及决策用途 | 实现状态 |
| --- | --- | --- |
| 位置、航向、速度、角速度、陀螺偏置 | 延迟感觉与实际自运动估计；缺线索时传播航向，到达观测后校正；形成身体坐标 | 原二维航向 Kalman；新增五状态运动 EKF 及每模型八状态联合偏置 EKF／IMM |
| 两路感觉预测不一致性 | 按到达包更新，逆方差决定感觉影响；一致观测使影响恢复 | 已实现；不是校准的故障概率 |
| 前进、左／右转、制动响应、延迟 | 从动作—结果匹配更新三种标定响应模型的评分；加权查表影响速度／制动；无激励时不更新似然 | 新增有限模型的在线评分，不等于独立连续辨识五项真实能力；响应表仍来自六回合离线标定 |
| 短时残差及持续能力参数 | 候选以快残差吸收接触变化，以独立感觉一致性／辨识激励决定慢参数写入；解除由恢复证据支持 | 待验证工程假设；普通联合估计和 IMM 可实现相近计算 |
| 目标、路径进度、停车状态 | 保持目标，沿路改变速度／制动，终点滚动进退 | 已实现；双路线选择、全局重规划及主动探测未实现 |

动作后观测错误可能被写成能力变化；动力学模型错误也可能让创新加权拒绝正确感觉。简单串接不能保证正确归因。共同航向／陀螺漂移可使当前滤波器自洽但错误；本任务还有位置历史，运动时可能提供额外方向约束，因此这不是整个系统不可观测的证明。

例如局部模型 `v_next = a*v + b*u + d` 在恒速时可能缺乏回归激励，不能同时宣称估计了增益、偏置、阻力；未做右转也不能估计右转能力。没有实际力矩／接触力时，执行效率与牵引变化可能等效。下一步应先检查激励、感觉延迟和独立观测，再决定增加传感还是主动动作；不以异常持续时间泄露原因。

生物证据支持航向持续、感觉可塑性、目标读出；将这些组织映射成身体参数写入／释放门是工程外推。未来候选应依次检验普通估计、状态分离、选择性更新、快慢时间尺度、具体连接组织，并加入去先验／重排连接或等状态量循环模型和可比较优化预算。消融下降只表示功能依赖；普通方法复现时应归于普通计算。

## 生物机制与 MaleCNS 证据边界

2026-11-12 补充原始来源核查。出版商、Europe PMC 和 [Janelia 数据入口](https://www.janelia.org/project-team/flyem/male-cns-connectome)分别提供生理、书目信息和数据来源。不能将成年雌蝇的功能实验、hemibrain／FlyWire／FANC／BANC 解剖与成年雄蝇 MaleCNS 拼成一条已验证回路；同名细胞的跨数据集对应仍是注释对应。

| 文献与制备／数据集 | 可以支持什么 | 不能据此推出什么 |
| --- | --- | --- |
| Seelig、Jayaraman，**Neural dynamics for landmark orientation and angular path integration**，Nature，2015；[全文](https://europepmc.org/articles/PMC4704792)。8–11 日龄雌蝇，头部固定、球上行走 | 群体航向结合地标、自运动，缺少两者时仍有持续活动 | 维持航向不是维持身体故障模型，也不等于最优保留时间 |
| Fisher 等，**Sensorimotor experience remaps visual input to a heading-direction network**，Nature，2019；[原文](https://www.nature.com/articles/s41586-019-1772-4)。本次取到出版摘要；膜片钳与群体成像，性别／龄期未从可访问正文核实 | 视觉经 R／ER 环神经元产生抑制；改变感觉运动关系后，抑制图样与航向坐标发生持久重映射 | 联合活动驱动抑制突触长期减弱是机制解释，不能写成直接测得全部突触权重或机器人故障归因 |
| Kim 等，**Generation of stable heading representations in diverse visual scenes**，Nature，2019；[全文](https://europepmc.org/articles/PMC8115876)。6–10 日龄雌蝇，束缚飞行，成像、光遗传与模型 | 视觉场景和航向活动的关联塑造稳定映射；部分探索可建立更完整表示 | 飞行虚拟场景中的重映射不直接证明地面机器人耦合异常泛化 |
| Turner-Evans 等，**The Neuroanatomical Ultrastructure and Function of a Biological Ring Attractor**，Neuron，2020；[原文](https://doi.org/10.1016/j.neuron.2020.08.006)。本次核实书目及摘要，全文获取受限，制备细节未核实 | 电镜回路重建、细胞类型 RNA 分析与功能实验共同支持暗中维持、自运动更新和视觉锚定的回路组织 | 不把其解剖数量、性别或生理参数填入当前 MaleCNS 模型；2021 同名记录不能冒充另一项独立实验 |
| Hulse 等，**A connectome of the Drosophila central complex reveals network motifs suitable for flexible navigation and context-dependent action selection**，eLife，2021；[全文](https://elifesciences.org/articles/66039)。5 日龄雌蝇 hemibrain v1.1 | EPG、ER、PEN／PEG、Δ7、FC2／PFL 等的回路组织，以及可供导航计算的结构假设 | 解剖上适合保持／选择不等于功能已经全部确证，更不等于 MaleCNS 同一标本 |
| 上表 Mussells Pires、Westeinde 两篇 Nature 2024 工作。前者生理／行为为 1–4 日龄雌蝇；后者成像为出蛹后 20–72 h 雌蝇，电生理为 16–30 h，连接分析用 hemibrain 1.2.1 | FC2 目标表示与 EPG 航向会合于 PFL3；左右读出驱动转向；PFL2 随较大目标误差提高转向强度 | PFL2 不是直接的前进速度估计器；不能由这些实验推出执行能力估计、最优绕障或异常诊断 |
| 上表 Basnak 等，Nature Neuroscience，2025。1 日龄处女雌蝇，实际成像为出蛹后 14–36 h | 多模态线索影响和映射可随经验改变；ER→EPG 可塑模型解释群体结果 | 当前逆创新方差规则不是该文 Hebbian 方程，也未验证它具有同样的突触机制 |
| Sapkal 等，**Neural circuit mechanisms underlying context-specific halting in Drosophila**，Nature，2024；[原文](https://www.nature.com/articles/s41586-024-07854-7)。多数激活／沉默行为用 6–9 日龄雌蝇，采用 FlyWire 脑及 FANC 等神经索数据 | Bluebell、Foxglove、Brake 的情境相关停止、对不同运动路径的作用；BB／FG 的 GABA 性质有实验支持 | 停止通路不等于感觉可信度门；现有机器人分配、快慢记忆及释放规则仍是工程映射 |
| Berg 等，**Sexual dimorphism in the complete Drosophila male central nervous system connectome**，Cell，2026；[正式记录](https://doi.org/10.1016/j.cell.2026.08.015)。成年雄蝇脑与神经索；本地分析固定用官方 `male-cns:v1.0` | 可在同一雄蝇数据版本中核查类型和连接，不再仅沿用雌蝇连接组结论 | 正式论文总量不能替代本地版本计数；单标本解剖不能证明跨性别功能一致或动力学机制 |

本地读取官方注释、递质表和 `minconf 0.5` 连接表，流式扫描 **151,856,684 条连接记录**，按事先写在查询代码中的类型范围提取 **597 个细胞、52,903 条内部连接记录**。其中 EPG 46、EPGt 4（单列）、ER 284、PFL2 12、PFL3 24、FC2A/B/C 共 92。只按注释类型筛选，不按期望边强弱挑选。以下是该版本的突触计数合计，不是生理增益：

| 本地路径 | 突触计数 | 含义与限制 |
| --- | ---: | --- |
| ER→EPG | 123,998 | 282/284 个 ER 与全部 46 个 EPG 有此类连接；ER 亚型分开保存在数据中，不能把所有 ER 都当成同一种视觉输入 |
| EPG→EPG | 11,486 | 支持递归解剖组织；计数本身不证明吸引子动力学 |
| EPG→PEN_a/PEN_b/PEG/Δ7；反向 | 38,380；29,357 | 支持间接回返组织；不能仅凭汇总恢复角度偏移、递质符号或时间常数 |
| EPG→PFL2／PFL3 | 1,036／1,182 | 与航向进入转向读出的解剖假设一致 |
| Δ7→PFL2／PFL3 | 3,269／5,617 | Δ7 的递质注释为谷氨酸，不能自动设为兴奋性连接 |
| FC2A/B/C→PFL2／PFL3 | 4,333／7,690 | 与目标、航向会合的组织一致；此查询没有赋予每个细胞目标调谐 |
| PFL2→DNa03／DNa02 | 1,571／5 | 保留弱边，不能把它写成绝对无直接连接；与 PFL3 读出组织有差异 |
| PFL3→DNa02／DNa03；DNa03→DNa02 | 736／468；552 | 雄蝇数据也有这些直接路径，但尚未复现左右空间映射或动作功能 |
| Bluebell/DNg60→DNg97/100；后者→IN09A012（旧称 chief） | 179；400 | 同版本中可追踪旧运动／停止路径；旧 Bluebell 摘录的 17 条边全部逐条匹配 |
| Bluebell/DNg60→DNa02 | 69 | 两条边为 41、28；这是与转向读出汇合的解剖线索，不能据此声称实现了选择性故障适应 |

保留每个细胞的 `statusLabel`：460 个 Roughly traced、131 个 Prelim Roughly traced、6 个 Reviewed，不把它们改写为全部 Reviewed。递质表的预测、置信度、`ground_truth` 注释与共识分开保存；`ground_truth` 是发布者的标签，不是我们新做的逐细胞生理测量。平面连接表没有脑区和突触位置，不能定位会合发生在哪个细胞区室；未保留的中间细胞也可能形成其他路径。连接比例使用这些细胞的全部入／出连接作为分母，并非只对所选子图归一化。

旧 `transient_persistent/evidence/motif.json` 仅保留池级连接计数和工程方程，缺少足以重新核查的逐细胞标识及版本元数据；它不能作为这次新增连接结论的依据。本次逐边证据也没有追认旧快慢状态方程的生物真实性。

**对算法的直接约束：** 持续航向、感觉影响可塑性、目标到转向的分层读出有具体生物依据；“独立身体能力状态”“禁止错误感觉写入慢参数”“异常解除后按证据释放补偿”仍是我们的工程假设。前轮 32 单元余弦环没有使用上述实际边，五组信息价值导航也没有新神经方法。下文的新塑性环采用论文计算方程，仍不是 MaleCNS 实际边矩阵。若后续采用 PFL 式读出，先与相同角误差输入、非线性增益和动作权限的普通控制比较；选择性写入则与普通联合估计、变化检测及匹配遗忘时间比较，不能把实现了神经机制本身当作增量证据。

## 最小物理信息价值实验

[fusion_experiment.py](fusion_experiment.py) 复用共享底座，[obstacle_navigation.py](../common/go2w/obstacle_navigation.py) 提供已知地图中的实体岛状障碍绕行和精确停车，目标前有实体墙。所有方法共用几何路线，能力信息只改变沿路速度、入弯速度、制动时机，尚未测试双路线。安全包络沿用半长 0.47 m／半宽 0.32 m；参考净空检查与真实轨迹评价分开。

16 秒标定序列包含直行、制动、左右转与停车。轮电机力增益 1、0.4、0.15 各两种子，量测实际稳态响应／停车距离；查表不是精确模型或最大能力证书。第一批促使追加 0.06、0.03 的四个开发标定回合，全部跌倒；它们是低层稳定性边界，不纳入导航能力表。

五组为 `ordinary`（已匹配时间尺度的自适应 Kalman＋名义能力）、`sense_truth`（去掉感觉偏差，保留噪声与时间戳）、`body_truth`（当前真实轮增益查共享标定表）、`both_truth`、`conservative`（普通感觉估计、固定 0.30 m/s 巡航）。辅助组无未来信息；受查表和规划器限制，**不是数学最优上界或部署方法**。其小收益不能否定所有导航任务的信息价值。

感觉接口为位置 25 Hz／40 ms／0.002 m 噪声、两路抽象航向 25 Hz／40 ms／0.03 rad、陀螺 50 Hz／0.008 rad/s；未实现视觉提取。Kalman 过程方差 1e-6、可靠性时间 0.3 s，来自前轮普通时间尺度匹配；无新估计器搜索。公共预训练策略内部仍用理想仿真 IMU／关节输入。

开发为干净、单源偏移、执行下降、两者叠加，感觉／执行采用相同事件窗口。先执行五组×四条件，继而测试一组较快的公共速度参数，仅按普通方法安全完成及失败惩罚时间选择。首次新条件批次暴露停车接口不一致：旧跟踪器 0.4 秒观测保持即结束，而真实评价要求 0.6 秒；这些回合完整保留为开发／诊断，不能支持成功率信息价值结论。修复为所有方法统一 0.8 秒观测保持，真实标准不变；固定速度／估计参数，在新种子、几何、时机和幅度上再次验证，保存 `confirmation_plan.json`。

真实成功要求控制器宣布完成且真实位置误差 <0.05 m、航向误差 <0.10 rad、平面速度 <0.04 m/s、角速度 <0.08 rad/s 连续 0.6 秒。另报无碰撞／无安全违反成功。碰撞是 1000 Hz 物理步的障碍接触；安全违反是 50 Hz 真实包络净空 <0.05 m 或倾角 >0.35 rad。全部失败进入分母。时间同时报成功条件均值和失败赋 45 秒的指标；路径效率为成功加权的直线距离／实际路程，不是最短可行路径比。状态误差在动作前对齐，完成／安全在动作后评价。

恢复用事件标签离线评价：解除后 3 秒航向 RMSE、相对事件前基准的源权重缺口、PI 残差积分；航向恢复需误差 <0.02 rad 连续 0.5 秒，未恢复记删失。PI 残差可能是必要修正，不能直接称“多余动作”。有同地图／种子无异常对照时另报额外任务时间和路程。身体估计误差、错误补偿残留、正确归因延迟、主动辨识收益均未实现，输出为 `null`，不是零。

用户追加机制指标：**感觉状态与身体状态之间的错误更新**。后续分别评价两个方向：感觉异常被误写入持续身体能力模型；身体能力变化导致健康感觉源被多余降权，或传感偏置被错误校正。实际运动变化引起的航向、位置、速度正常更新不算错误；状态估计 RMSE 也不能替代这项指标。

拟采用的评价口径是：先在单独感觉／单独身体变化中，以未变化的一侧作参照；当身体参数有明确定义且具备真值或独立标定时，报告误写幅度及时间积分，再评价解除后的残留和导航代价。感觉权重相对配对健康参考的额外下降仅作为代理，不能自动当成已证明的错误归因。若报告误写发生率，阈值、事件窗口及可评价事件分母须在开发阶段确定、独立验证前固定；混合异常中不能分离的部分标记不可判定，不靠异常时长指定原因。真值和事件标签仅用于评价。

**五组信息价值对照中未测。** 它们没有独立在线身体能力估计器，不能把没有身体更新记成零错误。下文普通闭环阶段新增单一异常与配对健康参考的连续误差／降权积分，但只是误写代理；尚无校准的错误归因发生率、真实连续能力误差或正确归因延迟。没有追改旧 480 回合主评价协议。

结构化结果：[fusion_results.json](fusion_results.json)；图：[fusion_comparison.png](fusion_comparison.png)。原始轨迹与逐回合 JSON 位于 `results/fusion_01`，所有开发失败保留。

## 信息价值先导结果与科研决定

有效确认是五组 × 六种条件 × 两个新种子，共 **60 回合**。六条件为无异常、单源偏移、驱动下降、叠加、异常交叉／来源互换、相关航向与陀螺漂移边界；改变路线镜像／尺度、异常幅度和时机。以下为每组 12 回合，不是足够样本的显著性结论。

| 方法 | 真实到达 | 安全到达 | 碰撞回合 | 安全违反回合 | 安全惩罚时间均值（s） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 普通自适应 Kalman＋名义能力 | 10/12 | 10/12 | 0/12 | 0/12 | 23.96 |
| 仅感觉真值辅助 | 12/12 | 12/12 | 0/12 | 0/12 | 19.94 |
| 仅身体真值辅助 | 10/12 | 10/12 | 0/12 | 0/12 | 23.89 |
| 联合辅助 | 12/12 | 12/12 | 0/12 | 0/12 | 19.45 |
| 固定慢行 | 12/12 | 10/12 | 2/12 | 2/12 | 34.82 |

安全惩罚时间把未到达、碰撞或安全违反统一计为 45 秒。仅按真实到达筛选的时间均值依次为 19.76、19.94、19.67、19.45、33.55 秒；由于筛选分母不同，不据此宣称普通方法更快。固定慢行的碰撞率和安全违反率均为 16.7%，每回合安全违反时间比例的均值为 1.61%。所有导航回合无跌倒。

| 方法 | 航向 RMSE（rad） | 前进速度 RMSE（m/s） | 成功加权路径效率 | 最差条件安全到达 |
| --- | ---: | ---: | ---: | ---: |
| 普通 | 0.03464 | 0.10847 | 0.706 | 0/2 |
| 仅感觉辅助 | 0.00522 | 0.11698 | 0.845 | 2/2 |
| 仅身体辅助 | 0.03452 | 0.10435 | 0.701 | 0/2 |
| 联合辅助 | 0.00530 | 0.11242 | 0.838 | 2/2 |
| 固定慢行 | 0.03606 | 0.07210 | 0.824 | 0/2 |

路径效率按真实到达加权，未额外因碰撞归零，所以必须与安全指标一起读。速度 RMSE 未随感觉辅助一致降低，速度、轨迹和任务表现存在取舍。没有把单个机制指标代替导航结论。

**已有证据支持什么：** 正确感觉在这套任务有决策价值；相关漂移下，普通和仅身体辅助各两回合超时，感觉辅助两组均到达。普通方法在其余十个案例全部安全到达，已处理本轮独立偏移、驱动下降及异常交叉。固定慢行不能代替可靠感觉，两个相关漂移案例虽然最终到达，却均与障碍碰撞。联合辅助比仅感觉辅助平均快 **0.49 秒（约 2.4%）**，没有成功率增量，时间差主要来自相关漂移条件；尚不足以建立稳定的感知—能力联合增量。

**失败与恢复：** 普通方法在相关漂移解除后 3 秒的航向 RMSE 为 0.388／0.424 rad；误差重新进入 0.02 rad 的连续 0.5 秒区间，其起点延迟为 8.72／9.50 秒。感觉辅助对应约 0.0042／0.0064 rad，恢复延迟为零。部分较早到达的辅助回合不足完整 3 秒窗口，结果逐项保存实际观察时长。普通方法到 45 秒仍距目标约 0.803／0.815 m；轨迹确认已进入终点模式，不能把失败解释为只差一个停车保持阈值。航向恢复并未带来及时的任务恢复，但尚未通过控制器干预分离终点读出、轨迹历史和低层响应的因果贡献。

八个单源偏移事件的解除后权重缺口积分，普通组均值 1.174、感觉辅助 0.246（权重·秒，事件前自身权重为基准）。这表示该诊断量存在恢复差异，不是错误概率或已证明的错误适应量；无异常辅助组也有噪声引起的变化。PI 残差含必要跟踪修正，不能把它小等同于多余动作少。身体参数误差／错误补偿残留、正确更新延迟和主动辨识收益尚无实验值。

**身体信息的限制：** 轮增益从 1 降到 0.15 后，标定的前进响应反而由约 0.63 升到 0.74 m/s，右转响应从约 0.68 降到 0.58 rad/s，制动响应从约 3.10 降到 2.19 m/s²。共享策略与 PI 的闭环作用使轮增益不等于整机能力比例。进一步降到 0.06／0.03 的四个标定回合全部跌倒，不能把这些条件包装成高层估计可挽救的导航问题。本轮查表仅限制沿路速度和制动，终点控制未按能力重构，身体辅助也不是最优策略；其收益小不能推出身体信息普遍无价值。

本轮决定是 **需要修改假设，保留有条件的继续价值**，尚未建立新计算贡献。宽泛联合诊断／快慢状态已有普通方法；本轮独立异常导航也已被普通方法处理。将下一问题收窄到“相关或错误感觉解除后，怎样避免估计和导航状态留下持续任务代价”，先利用已有位置历史检验普通联合估计与终点恢复逻辑。若要继续主张感知—身体选择性更新贡献，须另行建立可恢复的转向／制动变化和不同机动需求路线，先证明身体信息确实改变合理决策。不能仅加重故障或缩短时限制造缺口。

本先导之后推进普通联合估计与 IMM，结果见下文；RLS 连续辨识、风险约束规划、双路线和安全主动辨识仍未实现，没有它们的性能或样本效率结论。随后新增的感觉映射候选见专节，不能追计为本先导成果。果蝇依据支持持续航向、感觉可塑性及目标转向读出；身体故障归因与写入门仍是可证伪的工程假设。

## 信息价值先导成本与复现

本轮共 **170 回合、4401.16 模拟秒、189988 个 50 Hz 控制样本**；回合墙钟耗时之和 857.46 秒，使用 4 进程，不等于批次经过时间。10 回合标定中含 4 次跌倒；20 回合初始先导＋20 回合公共速度修订＋60 回合首次新条件批次，共 100 回合因停车接口不一致保留为开发／诊断，未混入最终成功率。修复只统一观测停车保持，不改变真实标准或重新搜索速度／估计参数，随后另用新条件和种子执行 60 回合确认。

只有两组公共速度设置（0.6 m/s、系数 0.85；0.7 m/s、系数 1.0），选择后者；未根据辅助组优势选参。航向方法沿用前轮参数，没有新神经梯度训练。外部预训练策略的既有成本未知。控制链中估计＋规划＋PI 的回合均值约 0.22–0.23 ms，各回合 p95 的均值约 0.29–0.30 ms；不含物理、预训练策略推理及日志，也不是整机实时性保证。

活动航向估计包含航向／陀螺偏置两个均值、两路不一致性状态、2×2 协方差及 10 项陀螺积分时间戳历史；两个本轮显式关注的估计参数为过程方差与可靠性时间常数。身体表为三种轮增益各五个响应值，在线身体估计状态数为零。共享定位、PI、终点跟踪及预训练策略另有状态；复用的 `HeadingState` 还分配了未使用的环数组。上述不是总内存对比，不能声称神经方案容量更省。

新增 [test_fusion.py](../tests/test_fusion.py) 检查参考路线净空、能力对速度的作用、异常解除、观测完成与物理成功／碰撞的分离。全库 75 项测试通过，停车修复后 4 项相关测试通过。保留原方向一、前轮 146／294 回合证据，没有重新包装其负结果。

| 入口 | 职责 |
| --- | --- |
| [fusion_experiment.py](fusion_experiment.py) | `calibrate`（31 行）、`calibration_table`（76 行）：物理响应与低层失效；`protocol`（83 行）、`confirmation_protocol`（122 行）：开发／确认条件；`navigate`（172 行）：五组共享物理闭环；`summarize`（244 行）、`recovery_diagnostics`（271 行）、`report`（302 行）：任务、恢复和成本 |
| [obstacle_navigation.py](../common/go2w/obstacle_navigation.py) | 已知地图、实体绕障、能力约束速度、公共终点跟踪 |
| [fusion_results.json](fusion_results.json) | 各阶段逐回合指标、参数、有效确认协议、恢复诊断与成本；不依赖另写实验报告 |

在仓库根目录、已安装依赖的 Python 环境执行：

```bash
python -m channel_competition.fusion_experiment --root channel_competition/results/my_fusion_replay --stage reproduce --workers 4
```

该入口复用结果文件中六个有效标定回合的共享表及已选参数，重跑 **60 个确认案例**，把轨迹、结果和图写入新目录，记录复用成本，不覆盖本轮证据。它是已看过条件的复现，不是新的独立验证；本轮没有为验证入口再次执行相同的 60 回合。完整原始数据保留在本机 `results/fusion_01`，该目录默认不入库；版本化结果保留全部 170 回合的汇总及逐回合指标。

需要重新标定并开发时，可按 `calibrate → pilot → refine → confirm` 在另一未占用根目录执行；当前代码统一使用修复后的停车保持，不能重现旧接口错误。`calibrate_deep` 是可选的已知跌倒边界诊断，不作为常规必跑项。已有本机原始数据可用 `--root channel_competition/results/fusion_01 --stage report` 重新聚合图表，不增加仿真回合。

## 固定参数的独立验证

用户追加要求后，另建 `results/fusion_fixed_01`；在第一回合前保存 `plan.json`，计划 **12 条件 × 8 个新种子 × 5 组，共 480 回合**，不按中途结果改变样本量。冻结前轮选定的巡航 0.7 m/s、系数 1.0、保守组 0.3 m/s、航向 Q=1e-6／可靠性时间 0.3 秒、共享 PI／跟踪／停车参数、噪声／延迟和六个有效标定回合形成的身体表。无重标定、训练或参数搜索；各回合内部状态仍按原规则更新，并在新回合重新初始化。

两种新地图为正向尺度 0.97、镜像尺度 1.03；参考路线最小净空分别为 0.266、0.280 m。每张图包含干净、单源感觉偏移、驱动下降、同时叠加、两次执行变化与来源交叉、相关感觉／陀螺漂移。前四类构成配对因素对照，交叉组交换感觉／身体异常的先后及恢复顺序，漂移组保留失败边界。种子为 14201–14208，未用于前轮任何阶段；具体时机、时长和幅度均在计划中先行固定。

主比较为“仅身体辅助－普通”和“联合辅助－仅感觉辅助”，主指标为安全到达与不安全／失败赋 45 秒的任务时间。感觉辅助和固定慢行为辅助比较；另报各条件、最差条件、碰撞／安全违反、路径／状态误差、恢复与计算成本。方法按相同地图、事件、种子配对。95% 百分位区间重采样整个种子块，保留块内全部条件和方法的关联，不把 96 个异质案例假定成独立同分布试验。

这是**已知任务族中的新数据、固定参数前瞻验证**，并非第三方盲测。任务族选择受前轮发现影响；只有两种几何和八个随机种子块，区间只反映这套固定条件内的初始化／噪声变异，不能外推成未知任务总体或实机保证。验证发现若需要改实现，本批次保留为诊断，修复后须另设新验证，不回写当前成绩。

[fusion_validation.py](fusion_validation.py) 只新增协议与统计入口，直接调用既有 `batch`／`navigate`；没有修改控制、状态更新或物理成功判据。新增配对统计测试保证失败不被删除，几何测试覆盖两张新地图，本次 5 项相关测试通过。`holdout_tasks`（27 行）定义案例，`fixed_parameters`（57 行）记录固定参数，`prepare`（70 行）保存计划，`paired_effects`（107 行）按种子块计算配对差异，`report`（135 行）聚合已有轨迹，`main`（192 行）核对参数并运行全部案例。

**480 回合全部执行，运行前后参数核对一致，无新增标定、搜索或训练，未剔除失败。** 以下每组 96 回合：

| 方法 | 真实／安全到达 | 碰撞回合 | 安全违反回合 | 安全惩罚时间（s） | 最差条件安全到达 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 普通 | 83／83 | 0 | 0 | 23.120 | 0/8 |
| 仅感觉辅助 | 96／96 | 0 | 0 | 19.690 | 8/8 |
| 仅身体辅助 | 81／81 | 0 | 0 | 22.752 | 0/8 |
| 联合辅助 | 96／96 | 0 | 0 | 19.072 | 8/8 |
| 固定慢行 | 96／80 | 8 | 16 | 35.483 | 0/8 |

慢行碰撞率 8.33%、安全违反率 16.67%，安全违反时间比例的回合均值 1.84%。正向漂移八回合均碰撞；镜像漂移八回合无实际接触，但违反声明的保守包络净空约束，两者没有混称。所有回合无跌倒，未出现控制器宣布完成而真实停车保持不达标的情况。

两项预定主要配对结果如下，时间差为前者减后者，负值表示更快；区间为条件于这套固定任务的 95% 种子块重采样区间：

| 主比较 | 安全到达变化 | 安全惩罚时间变化 | 对结果的解释 |
| --- | --- | --- | --- |
| 仅身体辅助－普通 | −2/96；1 个新增成功、3 个新增失败；比例差区间 [−6.25, +2.08] 个百分点 | −0.368 s；区间 [−1.100, +0.276] s | 未确认稳定的独立收益；成功率与时间有取舍 |
| 联合辅助－仅感觉辅助 | 0/96；两组全部成功 | **−0.618 s；区间 [−1.043, −0.179] s** | 在可靠感觉条件下支持约 3.1% 的小幅效率增量，没有成功率增量 |

全成功样本的成功率差重采样区间为零，不能据此声称总体成功率确定为 100%。辅助比较中，感觉辅助相对普通增加 13/96 个安全成功，安全惩罚时间减少 3.430 秒；区间为 [−3.843, −2.958] 秒。慢行相对普通没有新增安全成功，少 3 个，并平均多用 12.364 秒。

分层结果说明收益发生在哪里：因素迁移组五组均安全完成 **64/64**，两次变化／交叉恢复组均为 **16/16**；相关漂移组分别为 **3/16、16/16、1/16、16/16、0/16**。交叉恢复组中，联合辅助相对感觉辅助的平均时间从 20.603 降至 18.508 秒；仅身体辅助相对普通从 20.433 降至 18.673 秒。但镜像漂移中，仅身体辅助由普通的 3/8 降至 1/8，联合辅助的平均时间也略慢于感觉辅助（22.270 对 22.115 秒）。因此，小幅总体增量不能表述为每个任务都受益。

| 方法 | 航向 RMSE（rad） | 前进速度 RMSE（m/s） | 成功加权路径效率 |
| --- | ---: | ---: | ---: |
| 普通 | 0.02878 | 0.10766 | 0.734 |
| 仅感觉辅助 | 0.00546 | 0.11459 | 0.849 |
| 仅身体辅助 | 0.02849 | 0.10818 | 0.717 |
| 联合辅助 | 0.00547 | 0.11452 | 0.846 |
| 固定慢行 | 0.02993 | 0.07746 | 0.845 |

路径效率仍按真实到达加权，不能替代安全指标。16 个漂移案例均有完整的解除后 3 秒观察窗口：普通／身体辅助的航向 RMSE 均约 0.328 rad，感觉／联合辅助约 0.00573／0.00521 rad。普通航向恢复起点延迟中位数 4.45 秒、最大 8.48 秒；16 个案例均曾重新满足连续 0.5 秒的精度要求，但其中 13 个仍超时，终点距离约 0.732–0.757 m。仅身体辅助 15 个超时，终点距离约 0.731–0.774 m。故障解除后的估计恢复仍不足以保证任务恢复；尚未通过额外干预辨认终点读出和轨迹历史各自的因果作用。

感觉权重恢复的可观察事件数依次为 62、62、57、57、64，部分方法提前完成而没有后续窗口；不把缺失当成零，不以这些不同分母的权重均值主张优越性。逐事件窗口、删失状态与 PI 残差保存在结果中。身体估计误差／补偿残留、正确归因延迟及主动辨识收益仍未实现。

**更新后的科研判断：固定参数迁移在一般异常及交叉恢复中得到支持，相关感觉漂移仍是稳定失败域。身体信息具有依赖感觉条件的有限效率价值，尚无独立安全增益；不能把这次诊断辅助的增量当成在线适应或生物连接优势。** 先导实验的“身体信息尚未显示稳定独立收益”仍成立，但应补充“在可靠感觉及部分变化顺序下，有可重复的小幅效率增量”。值得继续用普通联合估计／在线辨识检验这一有条件价值，同时处理任务恢复；没有理由因这次验证立即扩大神经模型。

本批次新增 **13083.70 模拟秒、569225 个控制样本**；四进程实际批次耗时 636.47 秒，回合耗时之和 2528.03 秒，二者分开报告。状态估计＋规划＋PI 的回合平均延迟约 0.218–0.224 ms，各回合 p95 的均值约 0.285–0.300 ms；范围仍不包括底层策略和物理。六回合标定仅复用，不重复计入新成本。融合研究累计 650 回合；原 170 回合结果没有覆盖。结构化数据：[fusion_fixed_results.json](fusion_fixed_results.json)；图：[fusion_fixed_comparison.png](fusion_fixed_comparison.png)；本机逐回合轨迹及预先保存的协议：`results/fusion_fixed_01`。

```bash
python -m channel_competition.fusion_validation --root channel_competition/results/my_fixed_replay --stage prepare
python -m channel_competition.fusion_validation --root channel_competition/results/my_fixed_replay --stage run --workers 4
```

复现写入指定新目录；重跑这些已公开案例只算复现。图表和结果默认也在该目录，`--output channel_competition` 可显式发布为仓库中的 `fusion_fixed_results.json`／`fusion_fixed_comparison.png`，不覆盖前轮 170 回合文件。

## 普通闭环：开发与固定验证

[joint_state.py](../transient_persistent/joint_state.py) 和 [joint_experiment.py](joint_experiment.py) 新增普通延迟观测 EKF／IMM 与分离式估计，未加入神经结构。沿用实体绕障、停车墙、公共策略、PI、路线和真实到达／安全标准。三种新增估计器读取相同的时间戳位置、两路航向、陀螺与已执行命令；不读取定位接口中额外的理想航向、故障类别、当前轮增益或事件时刻。两拍延迟采用回到观测时刻校正再重放，避免把延迟误差当故障。

| 普通实现 | 状态为什么存在、如何更新／保留 | 导航读出 |
| --- | --- | --- |
| 八状态 EKF／三模型 IMM | 每模型为 x、y、航向、前进速度、角速度、陀螺偏置、两路航向偏置；传播运动，观测同时校正运动与偏置。IMM 混合三个标定响应及其协方差，模型转换时间 2 s | 观察组只用运动估计和名义能力；适应组加权响应表限制速度／制动。偏置随机游走没有显式恢复释放门 |
| 五状态分离式 EKF | x、y、航向、前进速度、陀螺偏置；位置历史在运动中约束方向，陀螺传播航向。两路创新平方更新观测方差，熟悉的一致观测使权重恢复；不设置独立航向偏置状态 | 形成同一导航器所需位姿／速度，目标与停车状态仍由公共跟踪器保持 |
| 分离式身体模型评分 | 同一三模型库预测动作结果，以估计速度／角速度残差更新评分；命令幅度不超过 0.15 时仅做模型转换，提高不确定性。身体评分不反向修改运动 EKF | 观察组仍计算评分但不用；适应组用相同评分加权前进、左／右转、制动、延迟五个离线响应值，改变沿路速度和制动 |

IMM 是普通多模型估计，混合状态、协方差及模式转移有标准实现可对照，例如 [FilterPy 作者文档](https://filterpy.readthedocs.io/en/latest/_modules/filterpy/kalman/IMM.html)。这里不是 s-FEAST 的完整实现，也未覆盖所有联合贝叶斯方法。分离式评分的似然使用近似状态误差，**不是校准故障概率或牵引／电机原因识别**。

三种轮增益各两回合的既有标定拟合 `v_next=a_v*v+b_v*u_v`、`w_next=a_w*w+b_w*u_w`：12 个最小二乘系数、5 个共同过程方差，4794 对相邻转移样本。离线拟合读取真实运动，权限与此前能力表一致；4794 个相邻样本并不是 4794 次独立试验。在线不再读取真值。三个离散响应不能保证描述未见状态、复杂接触或左右最大转向能力，也不能仅凭评分恢复真实电机增益。

**开发共 78 回合，全部保留。** 首批 7 配置×6 条件×1 种子为 42 回合：旧普通组、单模型 EKF、IMM 观察／适应，各新方法两种偏置变化率。随后见到失败才追加 12 回合八状态运动学版本，检验是否仅由 ARX 动力学造成；它仍有错误停车。再追加 24 回合五状态分离式观察／适应×0.3／1.5 s 两种感觉更新时间。后两批属于事后开发，不能称预注册确认。旧普通为 5/6；八状态变体为 3–5/6；四个分离配置均为 6/6。这不是同搜索预算、同容量的结构优越性检验。

在 192 回合首回合前保存 `validation_plan.json`。先要求六个开发条件全安全到达，再按安全到达时间选分离式观察配置 1.5 s；适应组继承同一估计参数，便于隔离身体信息读出的增量。另保留开发 5/6 的慢 IMM 为明确不满足开发要求的失败边界对照，不把它冒充最优联合估计。验证为 **12 条件×4 新种子×4 方法**：镜像／尺度 1.08 与 0.92 两地图参数组合，单感觉、单驱动、叠加、交叉恢复、相关漂移及健康条件，未见轮增益 0.31／0.17／0.23，种子 15201–15204。地图拓扑仍相同。全部执行、无排除；参数前后核对一致，验证中无新搜索、重标定或训练。保存的 `fixed_controls` 是共享控制及旧航向接口元数据，其中旧的“无在线身体估计”说明仅适用于原信息价值接口；新增方法配置在 `items`／`frozen.library` 中另行冻结。

| 冻结方法 | 真实／安全到达 | 碰撞 | 安全违反 | 最差固定条件安全到达 | 错误宣布完成 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 旧普通自适应航向＋名义能力 | 40/48 | 0/48 | 0/48 | 0/4 | 0 |
| 耦合 IMM 观察组 | 36/48 | 0/48 | 0/48 | 1/4 | 7 |
| 分离式普通估计，名义能力规划 | 48/48 | 0/48 | 0/48 | 4/4 | 0 |
| 相同分离式估计，身体评分参与规划 | 48/48 | 0/48 | 0/48 | 4/4 | 0 |

**安全和效率不合成为总分。** 分离式观察组相对旧普通多完成 8/48；在双方均安全到达的 **40 对**案例中慢 **2.475 s，95% 配对种子块区间 [2.056, 2.894] s**。身体读出相对分离观察组在 **48 对**安全案例中快 **0.581 s，区间 [−1.291, 0.330] s**，尚无稳定效率增量。IMM 的成功子集耗时虽短，失败更多，不能据其条件时间称更优。四组的成功加权直线／路程效率分别为 0.718、0.647、0.850、0.848；包含成功率差异，不是共同成功案例的纯路径比较。

四个种子的安全到达数（各 12 条件）依次为：旧普通 **10/10/10/10**、IMM **8/9/10/9**、分离观察及适应均 **12/12/12/12**。区间按完整配对种子块重采样，不使用控制帧作独立样本。只有四个种子，成功率差的块区间可退化为一个点，**不表示总体无不确定性**。结果文件另给每个固定任务的 Wilson 区间：4/4 成功的 95% 区间约 [0.510, 1]，0/4 碰撞约 [0, 0.490]；不把不同任务合并为同分布二项样本。所有判断均限于该任务族。

旧普通的八次失败均为相关漂移；分离式全部完成。IMM 除相关漂移外，在健康、叠加或交叉条件也失败；7 次宣布停车未满足真实连续稳定标准，其余 5 次超时。部分错误宣布时最终位置／航向已接近目标，问题还包括速度与保持时间，不能全部归咎于航向。八状态运动学开发对照也失败，否定“仅去掉 ARX 即可解决”的解释；五状态版本同时改变状态参数化、权重更新及动力学耦合，尚未单独证明哪一项必要。

| 机制与计算诊断（每回合先计算，再取均值） | 旧普通 | 耦合 IMM | 分离观察 | 分离适应 |
| --- | ---: | ---: | ---: | ---: |
| 航向 RMSE（rad） | 0.0285 | 0.0531 | 0.0262 | 0.0253 |
| 前进速度 RMSE（m/s） | 0.1014 | 0.0656 | 0.0884 | 0.0894 |
| 轮增益期望代理 RMSE | 未估计 | 0.279 | 0.390 | 0.390 |
| 状态＋导航＋PI 平均延迟（ms） | 0.218 | 0.680 | 0.273 | 0.272 |
| 每回合 p95 延迟的均值（ms） | 0.289 | 1.039 | 0.397 | 0.392 |

代理 RMSE 不是真实瞬时机动能力误差；运行延迟不含策略、物理和日志，也不构成硬实时保证。没有仅因 IMM 速度估计更准就认定其导航更好。

双向错误更新的诊断只用每个新方法的八个单感觉、八个单驱动事件，与同地图／种子的健康轨迹比较；不足完整窗口时标记删失。感觉异常期间额外轮增益代理误差积分均值，IMM／分离观察／分离适应分别为 **0.00077／0.00311／0.00662 增益·秒**，没有显示强烈的感觉→身体误写。单驱动时 IMM 两路感觉偏置 RMSE 约 **0.0642／0.0645 rad**，但可能吸收模型失配；分离式不估计这两项，记录 `null`，不能填零宣称更准。分离观察的健康源额外降权积分约 **0.365／0.368 权重·秒**，也是与配对轨迹差异有关的代理，不是因果错误发生率。解除后窗口与事件级原值同样保存；错误补偿、多余动作、正确归因延迟仍未获得可独立验证的定义与真值。没有按验证结果选择阈值来制造误写率。

**科研决定：相关漂移到达率的这部分收益已可由普通状态估计实现；主假设需要收窄，尚无新计算贡献。** 值得保留的下一问题是在相同安全到达要求下，受运动证据约束的身体模型写入／恢复释放能否减少恢复后的时间及多余补偿，且不增加标定成本。当前身体评分参与规划的增量不稳定、真实能力可辨识性仍不足，因此不进入复杂神经结构开发，也不把“不继续加网络”归因于资源限制。继续之前应先证明该残留的任务价值和可辨识性；若普通分离估计与恢复逻辑已经解释收益，就停止相应生物独有性主张。果蝇持续航向、感觉可塑性与目标读出仍提供候选计算原则，**没有证据把当前五状态 EKF、模型评分或其收益归于 MaleCNS 连接组织**。

**简化检查与候选退出：** 原分离观察组的身体评分不参与状态估计，也不进入名义能力导航。因此将五状态部分提取为独立 `MotionStateFilter`，原评分版本继承它；精简组件无需三模型评分、上一拍身体速度或 12 个响应系数。针对延迟观测、航向偏移及陀螺变化的合成测试确认位姿、速度、权重、导航及 PI 命令逐值一致。此等效性仅针对原**观察组的无反馈诊断评分**，不适用于评分已经参与规划的适应组，也不表示分离式与 IMM 等效。精简组件仍使用既有过程方差和名义能力，没有证明标定回合或整机延迟降低；不把合成检查重记为 48 个物理成功回合。

据此结束本轮“三模型身体评分带来导航增益”候选的继续扩展，保留代码和全部 270 回合结果作为普通对照／负结果。这里的退出理由是尚未建立值得继续扩展的任务增量，不是统计证明适应组绝对无效。后续从五状态普通估计与名义能力规划出发，只有新任务证据显示身体信息或恢复残留具有实质决策价值时，再重新评估身体适应。此次简化新增物理、训练、标定回合均为 0，9 项相关测试通过，融合研究仍为 920 回合。

新增成本 **270 回合＝78 开发＋192 验证，7082.66 模拟秒、306,343 控制样本，零跌倒**；回合墙钟之和 1446.55 s，验证批次实际经过 261.19 s。零新增物理标定、零梯度训练；复用六回合标定进行普通最小二乘拟合，不能写成零辨识样本成本。四项新测试与五项融合行为测试均通过，覆盖延迟／状态分离、真实停车、安全分母及回合级区间；合成测试不算机器人研究回合。

结构化结果 [joint_results.json](joint_results.json) 包含全部开发／验证逐回合指标、冻结计划、种子级统计、更新诊断和成本；图为 [joint_comparison.png](joint_comparison.png)。原始 `.npz`、事件及配置在本机 `results/joint_01`，默认不入库。复现读取已发布的模型库／能力表，不依赖本机标定轨迹：

```bash
python -X utf8 -m channel_competition.joint_experiment --stage reproduce --root channel_competition/results/joint_replay --workers 4
python -X utf8 -m unittest tests.test_joint_state tests.test_fusion -v
```

第一条重跑 192 个已公开案例，写入新目录，属于复现而非再次独立验证；本轮没有为入口再重复跑 192 回合。重新拟合／开发依次使用 `develop`、`refine`、`separate`、`freeze`、`validate`、`report` 阶段，其中 `develop` 需要保留的六个原始标定 `.npz`。验证参数先保存后执行；`report` 只读取数据。

## 可塑感觉映射：机制实现与导航验证

按最新讨论，优先实现**持续航向与可塑感觉映射**，研究条件改变、消失及重现时的存储和表达。此处不再把普通方法失败作为试验前提。可证伪的最小假设是：持续方向活动与局部感觉关联能学会未知线索的方向解释；将不可见线索的存储与当前活动分开，可能降低再次遇到它时的恢复代价。第二项的机器人增量不能从第一项的生物证据推出，也不是没有先例的新原则。

### 生物模型和工程实现的边界

已核查 [Basnak 等，Nature Neuroscience 2025](https://www.nature.com/articles/s41593-024-01823-z) 的全文及[作者模型代码](https://zenodo.org/records/13270653)。该文实验用成年早期雌蝇，观察多模态线索、熟悉程度与航向活动的关系；抑制性 ER→EPG 矩阵和具体局部学习方程是用于解释现象的计算模型，逐条权重轨迹并非直接实测。[Kim 等，Nature 2019](https://www.nature.com/articles/s41586-019-1767-1) 为感觉映射可塑性提供相关实验依据。它们支持认真实现和测试，不证明优于机器人算法。

[2022 年 Scientific Reports 论文](https://www.nature.com/articles/s41598-022-05798-4) 已研究连接类型约束的在线视觉映射、平移时的方向估计及模拟／物理平台验证。因此“用果蝇模型学习地标”和“用于机器人平移”都不能单独作为本项目创新。[COIN，Nature 2021](https://www.nature.com/articles/s41586-021-04129-3) 是人类运动学习中的记忆创建、更新和表达先例，不是果蝇或 MaleCNS 证据。

本实现没有采用 MaleCNS 的实际航向连接矩阵。近邻循环作用和全局抑制来自简化模型；每个可观测身份分配一个矩阵、不可见时暂停改写、零内部 ER 基线噪声和机器人时间标定均是明确的工程选择。完整来源、作者离散方程换算及各项偏离保存在 [provenance.json](evidence/sensory_mapping/provenance.json)，原文保存在同目录，未另建研究报告。

### 代码和状态如何工作

| 文件／接口 | 计算与作用 |
| --- | --- |
| [landmark_sensing.py](../common/go2w/landmark_sensing.py)，`LandmarkBearings`（13 行） | 只输出地标身份、机身相对方位和采集时间；算法看不到世界地标坐标、真实航向、故障标签或未来事件 |
| 同文件 `BearingHistory`（40 行） | 以过去陀螺运输延迟 40 ms 的负相对方位，区分未到帧与空帧；所有估计器共用 |
| [sensory_mapping.py](../transient_persistent/sensory_mapping.py)，`PlasticHeadingRing`（36 行） | 32 个 EPG 式活动率保持方向；每个身份的 32×32 抑制性矩阵学习“感觉相位→方向”活动关系 |
| 同文件 `LandmarkMappingEKF`（132 行） | 普通联合状态为航向、陀螺偏置和每个身份的未知世界方位；新增状态保留交叉协方差，不能把新地标当额外绝对航向真值 |
| 同文件 `make_mapper`（214 行） | 同接口生成普通、塑性、保留、关闭学习及纯陀螺五组；输出航向／角速度，不改变动作权限 |
| [mapping_experiment.py](mapping_experiment.py) | `mechanism`（126 行）与 `physics`（249 行）分开模型和物理批次；`report`（302 行）、`trace_diagnostics`（347 行）与 `replay`（378 行）汇总结果、事后诊断及原始输入重放 |

令 `r` 为持续航向活动，`g_j` 为身份 `j` 的方位群体编码，`W_j≥0` 为抑制权重。`g_j` 直接编码负相对方位，不添加未知的世界方向。核心方程为：

```text
τ dr/dt = -r + ReLU(αr + D(r左+r右) + v(r左-r右)/(2v_rel)
                   - βΣr - Σ_j W_j g_j + 1)
dW_j/dt = η |v| r[:,None] ((1-g_j[None,:])/17 - W_j)
W_j ← max(W_j, 0)
```

它包含活动相关增强及共激活时的抑制权重减小，实际改变如何解释感觉，而非给现成角度调权。`plastic_ring` 在不可见时令该路感觉为零，仍执行原形式的活动相关更新；`retained_ring` 暂停该身份写入，但继续保持航向。当前表达只来自可见身份，过去矩阵保存在库中；重现时立即再次参与抑制。这个“立即调用”也是本轮需要检验的假设，不能因保存成功便认为调用正确。

普通 EKF 的观测是 `负相对方位＝航向−未知地标方位`。方位均值保留，协方差传播，随机游走允许缓慢变化；它也能复用旧经验。两种方法都以共同已知的发车方向 0 开始，不用后续真值校正。没有初始方向或其他独立参照时，共同转动所有方向和映射存在规范自由度，绝对世界航向不可辨识。

估计航向与外部 XY 位置组成导航位姿；由 XY 历史差分的速度投影得到机身前进速度。随后进入同一 `CapabilityNavigator → PI → 冻结策略 → MuJoCo`。保留原 0.7 m/s／系数 1.0 导航配置和六回合既有能力标定；没有重新训练低层策略。该轮只使用名义能力表，不读取当前真实增益，也没有新增身体记忆。

### 开发、任务和独立验证

先执行 15 条模型数值诊断：6 条无感觉角速度检查及 9 条初次映射学习检查。源参数 `v_rel=3.64` 在本读出下有累积偏差，改为 3.84；感觉幅度取 1.0。再做 10 条各 90 秒的带噪声、延迟、线索重现／关系改变序列，以事先写入协议的跨任务平均航向 RMSE 选择两个环形变体共用的学习率；从 0.034／0.34 选中 0.034。普通 EKF 使用显式噪声模型，没有为它做新网格搜索。因此搜索预算不同，不能声称相同标定成本优势。此处没有梯度训练；突触和 EKF 均在线更新。

物理先导为种子 16201 的 3 任务×3 方法＝9 回合，全安全完成。冻结后使用新种子 16301–16303，每种方法 3 条件，共 **45 回合**：镜像缩放路线、带空间驱动变化的路线、近地标边界。新组合未用于本候选选参，但沿用既有绕障拓扑，不声称全新场景类别。所有条件和参数先保存，整批完成后分析，没有按验证结果重选参数。

任务要求未知线索随行驶出现、消失和再出现：A→A+B→B→A+B，按空间区域而非固定异常时长产生可见性；世界真值只供观测生成及评价。地标距发车点分别为 110／70／15 m。它是解析全向检测，没有相机、真实遮挡渲染、SLAM 或完整返回巡检。世界位置仍可观测，已知发车方向使初次关联可启动。有限距离地标在平移中改变世界方位，首版环形映射没有范围／视差模型，这项边界主动保留在验证中。

执行变化是轮电机力增益在空间区段变为 0.4，先导为 0.3；它不是打滑或地形标签。共享 PI 仍可适应一部分变化。这批数据不支持身体记忆、感觉／身体错误归因或故障种类判定的贡献，也没有通过异常持续时间向算法提供原因。

| 固定验证方法 | 真实且安全到达 | 成功回合平均用时 s | 航向 RMSE rad，回合均值 | 估计＋规划＋PI 均值 ms |
| --- | ---: | ---: | ---: | ---: |
| 仅陀螺 | 0/9 | — | 0.125 | 0.128 |
| 普通映射 EKF | 9/9 | 21.77 | 0.053 | 0.179 |
| 同环形动力学、关闭突触学习 | 0/9 | — | 0.141 | 0.433 |
| 抑制性可塑映射 | 6/9 | 24.43 | 0.113 | 0.587 |
| 不可见时保留映射 | 5/9 | 28.59 | 0.134 | 0.565 |

全部 **45 回合零碰撞、零安全违反、零跌倒**；其余先导／诊断 18 回合也没有这些事件。真正完成沿用 0.05 m、0.10 rad、速度和连续 0.6 s 稳定要求；失败留在分母。仅陀螺的 9 次、关闭学习的 7 次及保留版的 1 次属于控制器宣布完成但物理判定未完成，不能当作到达。塑性环的 3 次失败全部发生于近地标，均超时；保留版另有一次镜像条件错误停车。

各行成功条件不同，不能直接拿成功均值做效率结论。双方都安全的 6 对中，塑性环比 EKF 慢 **2.987 s**，固定任务下种子块 bootstrap 95% 区间 **[2.280, 3.560] s**；保留版 5 对慢 **6.448 s**，区间 **[0.880, 9.220] s**。只有三个种子块，区间仅反映这些固定任务；部分成功率 bootstrap 区间退化不表示确定性。逐任务 Wilson 区间保存在数据中，3/3 成功的下界约 0.438，零观测风险也不等于风险为零。路径、速度误差、净空、逐回合失败及计算 p95 均保留，不压成一个总分。

### 失败定位与科研决定

验证后保持参数、地图、地标方位和种子不变，只把近地标距离从 15 改为 110 m，新增 **9 个配对开发诊断回合**。普通 EKF 为 3/3→3/3，塑性环为 **0/3→3/3**，保留版为 **0/3→0/3**。距离改变支持视差是塑性环当前失败的一个实际因素；它不是全部解释。保留版在远地标时仍错误宣布停车，保持经验本身不足以保证正确调用。诊断复用已看过的种子，不包装成额外独立验证，也没有据此调参。

纯旋转开发序列中，保留版确实不改写不可见矩阵：重现后 5 秒航向 RMSE 在两序列分别为 0.234／0.103 rad，对应普通塑性环 0.328／0.130 rad；但这项开发代理的改善没有转成导航优势。矩阵 Frobenius 变化和 EKF 方位变化的单位不同，不能直接比较“遗忘多少”；EKF 的交叉协方差也可能合理修正不可见地标。没有把它们当作已证实的错误更新率。

**判断：主线值得继续；本轮“不可见时保留旧矩阵即可改善导航”的候选需要修改，不能主张新计算优势。** 关闭学习后的下降说明这份实现用到了塑性；普通映射 EKF 的 9/9 同时说明收益不依赖当前神经组织。后续应针对“平移后旧线索的几何关系是否仍有效、何时可重新表达”提出新假设，先复核 2022 年平移学习模型，并设计有几何对应的映射更新／读出，与普通几何地图或联合估计比较。不能只提高保留强度或扩大网络。感觉与身体记忆的联合贡献、完整巡检回访、PFL 读出和 MaleCNS 权重仍未验证。

恢复后额外 PI 修正已记录，但含必要跟踪，不能称为错误补偿。身体估计误差、双向错误归因、主动辨识信息收益等仍为未测；新的三秒重现窗口分析明确标作事后解释，不追改冻结的主要评价。

### 成本、数据与复现

新增 **63 个物理回合、1915.14 模拟秒、84,606 条控制记录**，回合墙钟时间之和 391.38 s；含 9 开发、45 固定验证、9 事后诊断，不能把三者合并成独立测试。控制记录不含站立准备和前两拍定位等待。另有 25 条已保存模型序列、1350 模型秒、67,500 样本，约 17.60 s 墙钟；最初 4 条控制台数值检查另计 200 模型秒、10,000 样本，未伪称有原始轨迹。数值初始化的 2 秒黑暗收敛不算机器人交互，其运算包含在实例化墙钟时间内。

没有新增物理标定或梯度训练；复用原六回合标定和 **195,984 参数**的公共预训练策略，外部训练成本未知，货币费用未测。两个身份下，塑性方法为 **32 活动率＋2048 在线突触权重**，核心数值数组 17,408 字节；EKF 为 **4 均值＋16 协方差元素**，其中两均值是学习的地标方位，数组 160 字节。共同历史缓存、Python 容器、导航和策略不计入这些数组数；不能据此声称全进程内存。普通方法不仅性能更好，当前容量和测得延迟也更小。

[mapping_results.json](mapping_results.json) 保存逐阶段参数、所有回合指标、种子区间、失败、容量及成本；原始轨迹和最终映射在 `results/mapping_01`。最初先导／验证没有保存全部原始观测流，仍可按种子重跑物理；后加距离诊断保存完整时间戳、陀螺、地标观测及 XY 接口，三个代表回合仅重放观测就逐值复现原航向输出，不读评价真值。重放不是新交互或独立验证。

```bash
python -m unittest tests.test_sensory_mapping -v
python -m channel_competition.mapping_experiment report
```

Windows 可用 `.venv-go2/Scripts/python.exe`。完整重跑写入新目录，以下是公开条件的复现，不是新的独立验证：

```bash
python -m channel_competition.mapping_experiment numerics --root channel_competition/results/mapping_reproduce
python -m channel_competition.mapping_experiment mechanism --root channel_competition/results/mapping_reproduce
python -m channel_competition.mapping_experiment pilot --root channel_competition/results/mapping_reproduce
python -m channel_competition.mapping_experiment validate --root channel_competition/results/mapping_reproduce
python -m channel_competition.mapping_experiment parallax --root channel_competition/results/mapping_reproduce
python -m channel_competition.mapping_experiment replay --root channel_competition/results/mapping_reproduce
python -m channel_competition.mapping_experiment report --root channel_competition/results/mapping_reproduce
```

阶段入口拒绝覆盖已有批次。6 项机制／信息边界测试通过；3 个观测重放检查航向差为零。没有重跑旧 480／192 回合，也没有覆盖它们的有效结果。

## 映射算法修订：联合几何估计与选择性调用

本轮沿用原地标、路线、动作接口和成功标准，研究**平移、偏置校准和线索重现后，如何保持映射有效并控制旧关联的使用**。联合估计、变化检测和情境记忆已有先例；候选贡献必须是精度、适应或调用成本的可重复增量。

### 算法与生物证据

核心是 [registered_mapping.py](../transient_persistent/registered_mapping.py) 的 `RegisteredParameters`（22 行）、`CircularAssociation`（42 行）和 `RegisteredHeading`（88 行）：联合维护航向 θ、陀螺偏置 b，以及每个线索情境的参考方位 α 和逆深度 ρ；`update`（205 行）接收因果位置、速度、陀螺及身份方位包，`make_registered`（336 行）生成共享联合前端的普通、可塑和圆形向量后端。参考位置 p₀ 来自已收到的位置观测。两身份各一情境为 6 个均值、36 个协方差元素，每身份最多两情境。没有输入地标世界坐标、距离、真实航向、原因标签或未来事件。

采集位置 p 的预测方位为 `atan2(sin α − ρ·(p−p₀)y, cos α − ρ·(p−p₀)x)`。负相对方位按实测陀螺运输到当前时刻，与“航向减预测方位”比较。延迟偏置项、地图／航向交叉协方差和位置噪声进入联合更新；新地标不会凭空增加绝对航向锚点。纯旋转不提供深度信息。零逆深度表示无限远近似，未确定的高斯潜变量可跨零，不等于测得物理距离。

| 后端 | 实际区别 | 边界 |
| --- | --- | --- |
| `registered_ordinary` | 普通圆周均值、联合协方差和变化调用 | 强普通对照，享有相同的先验标定、记忆和动作权限 |
| `registered_plastic` | 每情境 32 个抑制权重，约束为循环平移的一阶谐波；共活动更新，群体向量读出 α | 生物启发的工程约化，**不是原论文完整环吸引子动力学** |
| `registered_vector` | 每情境一个复数的普通圆形向量更新 | 上述受限可塑后端的解析同效实现 |

所有创新量及关联目标都在当前帧校正前计算。共用协方差决定学习幅度；可塑读出的实际角度增益用于 Joseph 更新。其他线索导致的参考系校准也会运输旧映射，避免锁在旧的内部坐标中。当前观测先与已存情境及不确定性比较；显著冲突时暂不采用旧读出，持续一致的新证据才建立另一情境。0.4 s 确认只依赖当前创新，不接收异常持续时间或标签；信息不足时不保证能辨别原因。

映射输出实际进入公共 `CapabilityNavigator`、PI 和冻结策略，没有在完整滤波输出后附加一个不影响决策的网络，也没有新增动作权限或身体记忆。后端间只比较关联表示与更新；几何、选择及参考系校准共享。

[Basnak 等 2025](https://www.nature.com/articles/s41593-024-01823-z) 支持感觉关联可塑性，同时明确其模型未持续保存航向确定性，不能直接完成最优贝叶斯推断。[2022 年移动机器人研究](https://www.nature.com/articles/s41598-022-05798-4) 已讨论平移下的学习困难及误差优化，全文补入[来源记录](evidence/sensory_mapping/provenance.json)。本轮协方差、逆深度、情境选择、参数绑定、直流抑制归一化与学习增益均属工程设计；没有实际 MaleCNS 边矩阵。约化不保留原完整活动动力学及绝对权重上界，不能叫原模型的等价生理复现。旧实现和负结果保留。

### 开发与固定验证

先重放原纯旋转序列及已保存的远地标输入。短窗差分辨识、整段拟合、参考敏感度运输均出现平移精度问题，负结果保留，最终采用联合估计。8 个物理开发回合仅使用原近地标场景，包含无几何消融。公共先验只做一次 2×2 标定，在三个既有远地标输入及一个近地标输入上按最大单回合 RMSE 选择：航向先验标准差 0.01 rad、逆深度标准差 0.03 m⁻¹，没有可塑后端独享搜索。

另查明旧“已知零启动方向”描述过强：站立准备留下约 −0.04 rad 的真实航向。控制器仍只收到零均值先验；没有补入逐回合真值或旋转仿真状态。增大先验不确定性未在上述开发选择中胜出，**先验与协方差校准仍是缺口**。

随后先写入 `results/mapping_revision_01/frozen.json`，再执行机制种子 17101–17103、物理种子 17201–17203。冻结后未调参、放宽成功条件或删除失败。物理场景仍是远地标镜像、驱动下降、15 m 近地标；这是**已知场景族的新种子验证**，不声称未见地图迁移。同观测机制验证每项为三种子的整段航向 RMSE 均值：

| 方法 | 稳定关系／旧线索重现（rad） | 关系变化及恢复（rad） |
| --- | ---: | ---: |
| 原映射 EKF | 0.00353 | 0.22187 |
| 原可塑环 | 0.18824 | 0.17886 |
| 原保留环 | 0.15564 | 0.16420 |
| 新普通联合映射 | 0.00283 | 0.00425 |
| 新可塑联合映射 | 0.00283 | 0.00425 |

新可塑三种子范围分别为 **[0.00260, 0.00299]、[0.00290, 0.00658] rad**。普通向量替代在六条固定序列上的最大航向差为 **4.76×10⁻¹⁴ rad**，与解析一阶矩等效一致。此结论只针对当前约化，不推广到原完整回路。

开发种子消融：关闭选择性调用使变化条件 RMSE 从 0.0056 升到 0.2220 rad；关偏置估计为 0.0165；关闭首次关联后的本地更新为 0.0164；禁止感觉校正航向为 0.4950。无几何消融在纯旋转中不改变结果。只保留一个情境为 0.0054，**未建立两情境保留优势**。这些是单一开发种子的功能干预；“关闭本地更新”仍保留首次初始化及参考系校准，不等于旧 `ring_static` 从未学过映射。

物理固定验证每方法 9 回合：

| 方法 | 真实安全到达 | 成功回合到达时间（s） | 航向 RMSE（rad） | 成功条件下路径效率 | 状态／导航／PI 均值（ms） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原映射 EKF | 9/9 | 21.42 | 0.0516 | 0.838 | 0.316 |
| 新普通联合映射 | 8/9 | 24.34 | 0.0588 | 0.809 | 0.386 |
| 新可塑联合映射 | 8/9 | 24.03 | 0.0573 | 0.814 | 0.446 |

全部 27 回合零碰撞、零安全违反、零跌倒，不代表风险为零。新可塑与原 EKF 共同安全完成的 8 对任务平均慢 **2.135 s，95% 种子块区间 [0.760, 3.533]**；只有三个种子块，不把连续帧当独立样本。最差条件是远地标镜像，新两法各 2/3。每条件 3/3 的 Wilson 区间下界也仅 0.438。近地标误差降至 0.0625 rad（原 EKF 0.0792），但到达更慢，没有整体任务优势。

失败均发生在远地标种子 17201，两法都错误宣布完成。最终位置及角度进入阈值，但真实连续停车只有 **0.26 s／0.56 s**，未满足固定的 0.6 s。不能将“只差两拍”改记成功，也不能说最终角度仍在阈值外。[失败轨迹图](mapping_revision_failure.png)保留估计偏差和停车过程。事后逐轨迹诊断还发现，新两法的航向 ±2 标准差经验覆盖率均值仅约 **35.6%**；当前局部协方差不能直接作为安全概率，未据此回调验证参数。

### 成本、复现与科研判断

新增 **35 物理回合＝8 开发＋27 固定验证，985.86 模拟秒、43,098 控制记录**，回合墙钟之和 308.25 s。另有 70 次合成估计器运行（34 开发＋36 固定），6300 模型秒、315,000 帧、100.00 s 墙钟；只复用 8 条不同生成序列，不是 70 份独立交互。133 次离线重放复用 10 份已有物理输入，147,266 帧、13.97 s，不新增交互。单元测试不计研究回合。没有新增梯度训练或物理能力标定，复用六回合能力表；外部 195,984 参数策略的预训练和货币费用仍未知。

两身份一情境时，新普通／可塑同为 6 均值＋36 协方差元素，映射存储为 2／64 标量，已分配数值数组为 368／2416 字节；不含共同历史、Python 容器及标量对象，不能当总内存。可塑 32 权重受限于两个实数自由度，普通向量只需这两个自由度。机制固定验证延迟普通向量约 0.130 ms、可塑约 0.162 ms；与物理进程并行测量，有调度影响，不声称硬实时或神经效率优势。

完整结果：[mapping_revision_results.json](mapping_revision_results.json)；[mapping_revision.py](mapping_revision.py) 的 `freeze`（154 行）保存配置，`validate`（215 行）执行固定模型／物理批次，`report`（237 行）汇总结果，`failure_plot`（324 行）生成失败轨迹图。本地协议、输入／轨迹、失败开发版本和冻结源码在 `results/mapping_revision_01`。前轮 `mapping_results.json` 未覆盖。最终配置无需重做搜索：

```bash
python -m channel_competition.mapping_revision freeze --root channel_competition/results/my_mapping_revision
python -m channel_competition.mapping_revision validate_model --root channel_competition/results/my_mapping_revision
python -m channel_competition.mapping_revision validate_physics --root channel_competition/results/my_mapping_revision --workers 3
python -m channel_competition.mapping_revision report --root channel_competition/results/my_mapping_revision
python -m unittest tests.test_registered_mapping tests.test_sensory_mapping
```

以上种子已查看，重跑只算复现。开发入口还有 `develop`、`ablate`、`replay`、`pilot`、`calibrate`，每阶段拒绝覆盖目录，`--name` 可指定新开发批次。失败开发版本不是当前默认算法，不能拿最终代码重跑后声称复现其逐帧输出。12 项相关测试通过，覆盖时间戳几何、偏置／深度可观测性、交叉协方差、调用、情境淘汰及普通替代。

**科研判断：主线继续，本次混合实现的估计收益已由普通计算解释；不继续扩大这个受限神经表示以追求独有性。** 当前修正了原稳定旋转／重现中的显著误差，建立共同联合估计接口，但没有物理导航或成本优势。下一步聚焦启动参考、弱几何激励与停车置信度，先确认错误到达声明可被可靠处理；不换场景、放宽停车标准或只选恢复窗口。更丰富的生理机制是否有增量仍未验证，不能由本次低维同效结果否定。身体记忆、感知／身体误写率、主动辨识、实机及未见地图迁移均未测，不填零。

## 成本与方法容量账本

[research_audit.py](research_audit.py) 的 `cost_capacity` 从现存逐阶段结果和实际 TorchScript 文件读取成本／参数；`anatomy` 对本地连接缓存执行上述查询。结构化入口为 [audit.json](evidence/fusion_audit/audit.json)，同时保存[细胞注释](evidence/fusion_audit/malecns_neurons.csv)、[逐边记录](evidence/fusion_audit/malecns_edges.csv)及[类型汇总](evidence/fusion_audit/malecns_type_edges.csv)。这是一次证据审计，**新增导航、标定、训练回合均为 0**，未修改控制器或冻结验证结果。

| 成本层次 | 回合与交互 | 处理方式 |
| --- | --- | --- |
| 外部预训练 Go2-W 策略 | 回合、训练样本和 GPU 小时均未知 | 来自现存 rl_sar/robot_lab 检查点；所有方法共享、冻结使用。不能写成从零训练成本为零 |
| 前置普通动作协调筛选 | 146 回合、4744.14 模拟秒 | 2 试运行＋72 标定＋72 验证，计入既有研发成本 |
| 前置航向研究 | 294 回合、11030.66 模拟秒 | 132 开发／标定＋108 验证＋36 干预＋18 事后时间尺度诊断；当前航向参数继承自此，不能隐藏这部分选择成本 |
| 融合先导与开发 | 170 回合、4401.16 模拟秒、189,988 控制样本 | 6 有效身体标定＋4 低增益失效标定＋40 开发＋60 旧接口诊断＋60 新条件确认；4 次跌倒保留 |
| 固定参数独立验证 | 480 回合、13083.70 模拟秒、569,225 控制样本 | 新标定／参数搜索／梯度训练均为 0；复用的 6 次标定不再累计 |
| 普通联合／分离闭环 | 270 回合、7082.66 模拟秒、306,343 控制样本 | 78 开发＋192 冻结验证；复用六次标定，4794 转移对拟合 12 个系数，没有新增标定回合或梯度训练 |
| 可塑感觉映射 | 63 回合、1915.14 模拟秒、84,606 控制记录 | 9 先导＋45 固定验证＋9 验证后距离诊断；模型数值检查和观测重放单列，不当作物理回合 |
| 映射算法修订 | 35 回合、985.86 模拟秒、43,098 控制记录 | 8 开发＋27 固定验证；70 次模型运行与 133 次离线重放单列 |

融合研究合计 **1018 回合、27468.52 模拟秒、1,193,260 控制记录**。加上所保留的两项前置研究是 1458 回合、43243.32 模拟秒，**不是含方向一和已删除历史批次的项目总成本**。控制记录包括标定与评价交互，不等于梯度训练样本；上述批次没有新增梯度训练，但有最小二乘拟合、在线估计、可靠性更新和新突触可塑性。并行回合墙钟之和不等于用户等待时间；模型序列、重放和外部预训练成本分别计账。

货币费用未取得账单或能耗费用测量，账本 `monetary_cost` 标记为未知；没有把本地运行、零新增梯度训练或未知外部训练费用记为零支出。实际可核查的成本是回合、交互、运行时间及参数搜索记录；后续获得费用依据时再补录，不用假定单价反推“实际费用”。

| 模块／比较 | 实际容量 | 对结论的影响 |
| --- | --- | --- |
| 共用预训练策略 | 57→512→256→128→16，**195,984 个参数**，文件 796,120 字节 | 所有组相同；新模块零梯度训练不代表整机无学习参数 |
| 信息价值五组航向估计 | 航向＋陀螺偏置 2 个状态、2×2 协方差（4 个存储数、3 个独立元素）、2 个源不一致性量 | 估计器容量相同；感觉辅助改变可用信息，身体辅助额外取得当前执行器增益，是真值诊断权限差异 |
| 前轮 32 单元环 | 32 个归一化活动值（31 个独立自由度）＋2 个源不一致性量；1024 个余弦递归系数是固定生成值；不估计陀螺偏置 | 与普通二维 Kalman 的有效状态数、归纳偏置不同；不能把前轮 16/18 对 15/18 解释为同容量优势 |
| 前轮航向时间对齐 | 陀螺累计值 1 个、至多 10 个历史值及时间戳 | 两类估计器均有记忆；新映射接口改为共用 20 拍缓存，不能只给环网络记“持续状态” |
| 新可塑映射／映射 EKF | 32 活动率＋2048 可塑权重／4 均值＋16 协方差元素 | 两身份的实际容量不同，环形模型做了更多参数开发；当前也没有延迟或数据成本优势 |
| 身体响应表 | 3 个增益节点，每个 5 个实测响应，共 15 个标定值 | 信息价值组无在线能力状态；后续估计组可用三模型评分加权该表，不等于在线重新辨识五项能力 |
| 新耦合 IMM | 3×8＝24 个连续状态、3×64＝192 个协方差存储数、3 个评分（2 个自由度）；共享 12 个拟合响应系数和 5 个过程方差 | 同时更改状态参数化等，不能把与五状态方法的差距全部归于耦合与分离 |
| 新分离式普通估计 | 5 个连续状态、25 个协方差存储数、2 个源不一致性量、3 个评分（2 个自由度）、上一拍速度 2 个数；共享上述拟合库 | 观察／规划两组状态、估计参数及拟合预算相同，适合检验身体读出增量；不是与 IMM 同容量比较 |
| 精简运动组件 | 5 个连续状态、25 个协方差存储数、2 个源不一致性量；无身体评分、上一拍身体速度及 ARX 系数 | 与名义能力观察组的控制计算等效；保留既有过程方差及名义能力标定，没有新增物理性能或耗时测量 |

这只统计估计模块的状态及部分存储，未冒称整机总状态数；新估计器还保留三拍快照和输入供延迟重放，公共 PI、任务进度、传感队列和策略上一拍 16 维动作仍有共同状态。统一 `HeadingState` 类给旧两种方法都分配了 9296 字节 NumPy 缓冲，其中包含各自未使用的数组，不能把相同分配内存当成相同有效容量，也不能当成整个进程内存。当前测得的导航运行延迟不包括策略推理，不能据此比较整个系统或环网络与 Kalman 的计算成本。

前轮环网络有 4 个候选配置，自适应 Kalman 有 8 个、固定 Kalman 有 7 个，每个候选最终覆盖相同五类开发条件，**总搜索预算不相同**；后来匹配可靠性时间的 18 回合还使用了已经见过的验证条件。该结果足以说明主要来源互换收益能由普通时间尺度解释，尚不足以比较同预算学习效率或证明环结构无价值。未来候选必须报告活动状态、可训练／固定系数、配置搜索回合及在线成本，单独评估其增量。

复现审计只读既有结果与约 1.1 GB 的本地缓存，不运行机器人。默认缓存位置为仓库上级的 `data_cache/male_cns_v1_0`；缓存不入库，官方地址保存在 `audit.json`，也可从[官方下载页](https://janelia-flyem.github.io/male-cns/download/)获取指定版本。

```bash
python -m pip install pandas pyarrow
python -m channel_competition.research_audit --cache ../data_cache/male_cns_v1_0
python -m channel_competition.research_audit --cost-only
```

`pandas`／`pyarrow` 仅用于可选的解剖审计，基础仿真依赖不变。`--cost-only` 只刷新结果成本／容量、保留已有解剖查询，不扫描连接表；本轮采用此方式更新 920 回合账本。审计默认更新 `evidence/fusion_audit`，可用 `--output` 写到另一目录；原始实验结果保持不变。

## 前轮：航向记忆与线索冲突

研究问题是：相互矛盾或暂时缺失的感觉出现时，持续身体状态应如何保持和更新？物理能力下降时，能否继续根据实际运动更新航向，而不是把未执行的命令当成身体运动？本轮先检验航向表示，不声称已经解决任务价值选择、全部运动通道抑制或长期身体能力辨识。

旧轨迹中，种子 911 的两种干地转向条件，失配阈值状态分别在 92.3% 和 91.9% 控制拍激活；对应短暂低附着条件为 91.6% 和 92.4%。真实接触滑动在转向中也非零。旧日志缺少完整轮速失配，不能直接计算其故障识别准确率；这些结果只说明该阈值不等于低附着置信度。新轨迹保存完整失配、轮目标跟踪误差与各路估计状态，便于继续判断。

使用原来的连续前进、转弯、制动、停车、反向启动和 S 弯任务，名义参考 17.6 秒、45 秒总时限。任务目标和停车状态仍由共同跟踪器保持，所有方法共用 PI、预训练策略、PD 和执行权限；本轮没有附加轮目标反馈。

两路抽象地标航向各有 0.03 rad 标准差、25 Hz 采样、40 ms 延迟，陀螺为 50 Hz、0.008 rad/s 噪声；它们不是实际图像处理。位置定位继续可用，仅航向和角速度换成各方法估计。开发条件为干净、一路短暂偏移、另一路持续偏移、双线索遮挡叠加轮电机增益下降，并在验证前补充独立陀螺偏置。验证交叉镜像、速度、偏移源/方向/时长、遮挡、单独及混合驱动下降、感觉源互换，以及两地标和陀螺共同漂移边界。事件只在物理/传感器采集侧发生；控制器看不到时刻、原因或真实增益。驱动下降通过 MuJoCo 轮电机增益实现，可能同时削弱推进与制动。

方法为仅地标圆均值/保持、纯陀螺积分、固定互补滤波、航向/陀螺偏置 Kalman、自适应 Kalman，以及 32 单元环形状态网络。自适应 Kalman 和网络共享源特异的预测一致性学习规则；网络持续活动与自运动更新承载航向，而非修改局部反射增益。其生物动机、工程假设和状态接口见[方向三](../transient_persistent/README.md)。

先进行 12 回合试运行及 64 回合初始标定。因为初始 Kalman 过程噪声范围高于声明的陀螺噪声量级，验证前补充普通方法的低噪声配置、纯积分对照和陀螺偏置开发条件；新增 56 回合。最终互补/网络各 4 配置，Kalman 7 配置，自适应 Kalman 8 配置，每个候选都覆盖同样五种开发条件。按真实目标完成次数优先、再按航向 RMSE 选每类一组参数；纯积分和仅地标作为诊断对照。这个补充受试运行启发，全部计入开发成本，不能写成预注册或等总标定预算。

九个新条件 × 两个新种子用于固定参数验证。`ring_fixed` 固定感觉权重，`ring_no_memory` 每拍清除航向/群体记忆而保留可靠性状态；两种干预继承所选网络参数，在同一新条件上执行。断开计算环节造成下降不自动证明结构独有优势，需要结合普通方法和重优化替代解释。

同时记录估计器航向误差、真实移动路径 RMSE、真实终点位置/航向、停车移动、倾角和接触滑动。`reported_complete` 只是估计状态下的跟踪器宣布完成；`completed` 额外要求真实终点误差小于 0.05 m / 0.10 rad。停车移动仍包含重新定位。内部一致性、群体集中程度不替代真实任务结果。

实现：[state_experiment.py](state_experiment.py) 的 `protocol`（26 行）、`designs`（56 行）、`ordinary_refinement`（67 行）定义协议和标定；`world_inputs`（77 行）仅给环境；`run`（91 行）执行；`summarize`（160 行）、`select`（180 行）汇总与开发选择；`report`（190 行）、`main`（241 行）输出和阶段入口。算法归[heading.py](../transient_persistent/heading.py)，传感器归 [common](../common/README.md)。

### 物理结果与机制判断

2026-11-12 完成 **294 回合、11030.66 模拟秒，无跌倒，71 项测试通过**。包含 132 个开发/试运行回合、108 个首次新条件验证、36 个继承参数干预，以及看到验证后追加的 18 个普通方法时间尺度匹配对照。后者复用相同案例，只是诊断，不是新确认。主批次 6 进程，干预以 2 进程并行；回合墙钟之和 2494.72 秒，不等于整批经过时间。没有新梯度训练，但有在线一致性/偏置适应；外部策略的既有训练成本未知。

每行 18 案例。误差与停车移动为回合均值，倾角为跨回合最大值；未完成回合仍纳入汇总，轨迹/停车统计不单独表示成功。航向 RMSE 在实际运行时段计算，任务时长不同，不是等长窗口误差。

| 方法 | 真实完成 | 航向 RMSE（rad） | 移动路径 RMSE（m） | 停车移动（m） | 最大倾角（rad） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 仅地标 | 9/18 | 0.08708 | 0.07540 | 1.50220 | 0.07565 |
| 纯陀螺积分 | 14/18 | 0.07759 | 0.08219 | 1.42736 | 0.07061 |
| 固定互补滤波 | 14/18 | 0.05140 | 0.06335 | 1.45741 | 0.09310 |
| 固定噪声 Kalman | 11/18 | 0.05888 | 0.06834 | 1.34847 | 0.09147 |
| 自适应 Kalman | 15/18 | 0.01868 | 0.06787 | 1.60225 | 0.08282 |
| 环形状态网络 | 16/18 | 0.01988 | 0.06755 | 1.56648 | 0.07250 |
| 网络固定感觉权重 | 12/18 | 0.06045 | 0.06382 | 1.26851 | 0.08445 |
| 每拍清除航向记忆 | 0/18 | 1.66411 | 0.46143 | 8.88404 | 0.10507 |
| 自适应 Kalman，追加匹配时间尺度 | 15/18 | 0.01773 | 0.06716 | 1.58393 | 0.07556 |

结果支持在这套任务中把持续状态与感觉影响分别处理。纯积分能绕过错误地标，却不能处理陀螺偏置；固定融合易被持续错误线索带偏。固定网络感觉权重后，持续偏移和混合条件的完成次数下降。每拍重置航向会破坏本来需要的连续表示，其失败只是功能依赖检查，不证明神经记忆优于普通状态估计。

网络在两类错误源互换案例中的航向 RMSE 为 0.00634 rad，自适应 Kalman 初选配置为 0.02168 rad；但前者的一致性更新时间为 0.3 秒，后者为 1.5 秒。将普通方法改为同样的 0.3 秒、保持其余参数后，误差降至 **0.00695 rad**。源偏移窗口内，错误源权重更低的比例也接近：网络约 99.61%，匹配普通方法约 99.68%（逐事件窗口平均，不是全任务故障分类准确率）。因此，不能把来源互换的主要差异归为环形结构独有能力。

网络完成 16/18、普通自适应完成 15/18；差的一例是混合感觉偏移/驱动下降，普通方法航向估计仍准确，但 45 秒时真实位置误差约 0.069 m。总体误差、停车和姿态仍有取舍；两种方法对两个相关漂移案例均未完成。网络在这些相关错误下的航向误差甚至更大，不能只报告去掉边界后的成绩。没有统计显著性或神经结构独有优势结论。

目前的进展是可在物理闭环中检验“持续状态＋源一致性更新”的计算作用，并把信息条件、时间尺度和群体表示的贡献分开；不是发现新的状态估计原理。学习效率、有限容量收益、真实 MaleCNS 连接增量、身体能力长期估计及任务目标选择尚未验证。普通方法能实现相近计算不否定生物机制的研究意义，但需要另有证据才能主张机器人创新贡献。

结果：[state_results.json](state_results.json)；总体图：[state_comparison.png](state_comparison.png)；状态/来源互换图：[state_memory.png](state_memory.png)，后者展示种子 1211 的前 18 秒，不代表额外确认。原始轨迹和开发选择位于 `results/state_01`。历史结果图和参数保留，未覆盖前轮普通仲裁实验。

```bash
python -m channel_competition.state_experiment --root channel_competition/results/my_state --stage pilot
python -m channel_competition.state_experiment --root channel_competition/results/my_state --stage calibrate
python -m channel_competition.state_experiment --root channel_competition/results/my_state --stage refine
python -m channel_competition.state_experiment --root channel_competition/results/my_state --stage validate
python -m channel_competition.state_experiment --root channel_competition/results/my_state --stage ablate
python -m channel_competition.state_experiment --root channel_competition/results/my_state --stage matched
python -m channel_competition.state_experiment --root channel_competition/results/my_state --stage report
```

`refine` 在新验证开始前完成；输出根目录须未占用，可设置 `--workers`。已看过的验证条件只能用于复现或后续开发，不再称为新确认。

## 前轮：连续任务与普通仲裁基线

任务连续执行前进、左转、转弯中制动、停车、反向转弯再启动、S 弯和最终停车。名义参考长 17.6 秒；停车段末端等待公共终点跟踪器达到稳定条件，总时限 45 秒。使用开放平地，没有障碍物或操作任务。发展条件包含干地与制动附近的短暂低附着；验证改变转向镜像、速度、扰动时机/时长和噪声种子。

公共 PI 和预训练策略先产生名义动作；新增模块在策略之后、PD 之前分配四个轮子的目标增量。三个请求为共同前进速度修正、差动转向修正、轮速与估计机身运动失配的修正。失配只是工程代理量，不能直接当作打滑真值。比较：

- `none`：公共底座，无附加轮目标修正。
- `sum`：三个请求直接相加。
- `priority`：只抑制会加重检测到的过度空转的运动修正，保留制动和不冲突分量。
- `hysteresis`：同样的选择性优先规则，加上下阈值记忆。
- `allocate`：有界二次分配，同时权衡机身运动修正与失配修正。

全部使用相同轮目标范围 ±3 rad/s、变化率 15 rad/s²，腿目标保持公共策略输出。新增仲裁器只接收当前任务参考、延迟定位估计和本体感觉：定位假设为外部系统，25 Hz、40 ms 延迟；本体感觉延迟 20 ms。摩擦、事件时间/标签及评价真值不进入仲裁器。公共预训练策略和 PD 仍保留既有仿真状态接口，因此不声称整个底层执行链都已通过延迟传感器验证。

每类普通方法使用 3 个运动增益 × 3 个失配反馈增益，共 9 个配置；允许失配增益为零，阈值按同一方案覆盖。两种开发条件、一个种子产生 72 个标定回合。仅按开发完成率及跟踪/停车移动/倾角的帕累托极值选择，每类留下两个配置；加上底座，在 4 个新条件 × 2 个新种子上执行 72 回合验证。另有 2 回合底座试运行。这是小规模筛选，尚非充分优化或统计确认。

## 新条件结果与判断

下表每行均完成 8/8。跟踪、停车移动和时间为回合均值，倾角为八回合的最大值。停车移动包含重新定位，不能等同于纯制动超调。所有数字保留真实物理评价，不以仲裁内部误差代替。

| 方法 / 开发配置 | 路径 RMSE（m） | 停车移动（m） | 最大倾角（rad） | 时间（s） |
| --- | ---: | ---: | ---: | ---: |
| 公共底座 | 0.06726 | 1.64776 | 0.06885 | 29.65 |
| 相加 g10 | 0.06713 | 1.64789 | 0.07071 | 29.06 |
| 相加 g12 | 0.07365 | 1.85650 | 0.07699 | 31.14 |
| 优先级 g00 | 0.06720 | 1.65659 | 0.06967 | 29.62 |
| 优先级 g12 | 0.07411 | 1.70313 | 0.07997 | 29.52 |
| 迟滞 g00 | 0.06783 | 1.65280 | 0.07134 | 29.55 |
| 迟滞 g12 | 0.07330 | 1.71082 | 0.07514 | 29.71 |
| 分配 g11 | 0.06813 | 1.64882 | 0.06882 | 29.57 |
| 分配 g20 | 0.06798 | 1.65856 | 0.07321 | 29.38 |

公共底座已完成任务，弱附加反馈与其接近。较强失配反馈并非完全无效：迟滞 g12 的单回合倾角在 7/8 案例下降，但其平均路径误差和停车移动变差，跨回合最大倾角也上升。相加 g12 平均接触滑动下降，同时跟踪和停车代价上升。**这些是取舍，目前没有“普通仲裁无法完成、神经结构可以解决”的证据。** 低附着案例也不总是比对应干地更困难，不能仅用事件标签定义任务难度。

开启失配通道的几个配置中，约 70%–78% 控制拍存在超过阈值的相反请求，但相反请求本身不证明缺少竞争计算。关闭失配增益的配置也能完成任务，下一步应先检查该请求的实际必要性及代理量在正常转向时的偏差。日志中的 `latch_changes` 是阈值状态变化，仅迟滞方法用它控制动作；它不是所有方法的真实动作切换次数。`none` 的失配/竞争统计是未施加的假想请求诊断。

成本：**146 回合、4744.14 模拟秒**，包含站立初始化和全部标定配置；回合墙钟时间之和 899.68 秒，6 进程执行，不等于批次经过时间。没有新神经梯度训练，外部 rl_sar 策略的既有训练成本未知。当前全库 66 项测试通过。结果：[screening_results.json](screening_results.json)；图：[screening_comparison.png](screening_comparison.png)；原始轨迹与开发选择：`results/screening_01`。

## 实现与运行

| 文件 | 入口与职责 |
| --- | --- |
| [arbitration.py](arbitration.py) | `ArbitrationParameters`（12 行）、`ArbitrationAdapter`（18 行）：三个请求、普通仲裁与统一权限 |
| [experiment.py](experiment.py) | `route`（22 行）、`protocol`（44 行）：任务与信息约束；`designs`（70 行）：共享标定；`run`（75 行）：因果控制与独立评价；`summarize`（139 行）、`select`（163 行）：开发选择；`report`（176 行）、`main`（208 行）：分条件结果、成本、图与阶段运行 |
| [common](../common/README.md) | Go2-W、感觉、目标接口；共用有界求解器与结果/帕累托工具 |
| [test_arbitration.py](../tests/test_arbitration.py) | 制动保留、加剧失配的请求抑制、统一限幅/变化率、逐拍输入、路线镜像及 S/P 探针边界 |

输出根目录须未占用；Windows 可将 `python` 替换为 `.venv-go2/Scripts/python.exe`，并设置 `--workers 6`。重跑已经看过的验证条件只算复现。

```bash
python -m channel_competition.experiment --root channel_competition/results/my_screening --stage pilot
python -m channel_competition.experiment --root channel_competition/results/my_screening --stage calibrate
python -m channel_competition.experiment --root channel_competition/results/my_screening --stage validate
python -m channel_competition.experiment --root channel_competition/results/my_screening --stage report
```

## 既有机制线索

[control.py](control.py) 的 `HandoffAdapter` 在策略之后、PD 之前有界修改同拍名义轮速目标，包含固定反馈、动作取消、感觉恢复、独立/联动门、静态调度、迟滞与约束分配。`HandoffParameters` 定义可标定参数，不保留旧搜索网格或冻结参数文件。

[evidence](evidence) 保留 Bluebell 至有明确行走注释的下行细胞连接及 Bluebell → DNg97/100 → chief 两跳路径；上游线索来自 [Sapkal 等的情境相关停止研究](https://doi.org/10.1038/s41586-024-07854-7)。选择性抑制不等于已知最优分配；同向/差动轮池、触发量、方程和读出均为工程映射。

旧批次新条件：共同 PI 6/6 完成，平均 36.87 s、两次停车总移动 1.0782 m；联动候选 6/6，37.47 s、1.2002 m；普通分配 6/6，36.14 s、0.9743 m。停车移动包含重新定位；局部断联影响部分任务且代价有取舍，尚无联动优势。这是清理前结论，原始批次已移除。

## 后续研究约束

当前科研决定见上文“普通闭环：开发与固定验证”。轮速失配仍须结合正常动作与真实接触解释，不能直接当故障置信度。不能仅为制造失败缩短时限或削弱底座。

后续 MaleCNS 连接分析应围绕已经明确的状态更新、信息整合或动作选择需求；普通方法也能实现该计算，并不使生物机制失去研究价值。特定连接是否改善迁移、学习效率或鲁棒性仍需独立证据。

评价动作完成、停止/恢复和连续任务代价。继承参数切断与同预算重优化替代分开解释；局部干预核对前缀及假干预。当前负结果不外推为所有 MaleCNS 结构无效。
