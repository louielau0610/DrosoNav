# 时序招募研究：一手文献、证据等级与创新边界

> 历史归档：本文保留本阶段的结果、协议与当时计划；当前任务以[当前主线](../../current_mainline.md)为准。模型、原始数据与命令工作目录保持原位。

检索日期2026-11-03。重点检索DNa02/DNg13、局部前运动回路、本体感觉门控、负荷与跨腿协调，并与动态分配、预测/逆模型、机器人在线适应比较。这里列出实际核对过的原研究；论文摘要足以支持的结论限于其摘要，不把未读取的细节补成事实。不是系统综述或优先权认证。

## 生物学证据

| 文献与一手链接 | 核对位置/证据 | 可支持的计算原则；不能推出的内容 |
|---|---|---|
| Yang HH等，2024，*Fine-grained descending control of steering in walking Drosophila*，Cell 187:6290–6308.e27，[正式版](https://pmc.ncbi.nlm.nih.gov/articles/PMC12778575/)、[PubMed](https://pubmed.ncbi.nlm.nih.gov/39293446/) | 扰动、单细胞记录、Fig.4–7及正式版速度控制讨论；预印本全文辅助定位，正式版结论优先 | 运动语义随阶段变化。回路门控的具体动态仍含推断；非固定身体加速/制动DN |
| Dallmann CJ等，2025，*Selective presynaptic inhibition of leg proprioception in behaving Drosophila*，Nature 647:445–453，[作者稿](https://pmc.ncbi.nlm.nih.gov/articles/PMC13070307/) | 生理、连接、Fig.5–6及DNg100干预；9A、DNg74相关结果 | 选择性反馈门控；不等于测得预测误差神经元或效能学习规则 |
| Lee SJ等，2025，*Divergent neural circuits for proprioceptive and exteroceptive sensing of the Drosophila leg*，Nature Communications 16:4105，[全文](https://www.nature.com/articles/s41467-025-59302-3) | FeCO下游连接，Fig.2–3；部分功能解释为连接推断 | 感觉通路分工与局部反馈；振动通路不能泛化成全部负荷/补偿回路 |
| Chen等，2021，*Functional architecture of neural circuits for leg proprioception in Drosophila*，Cell，[全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC8665017/) | 光遗传与钙成像的功能连接 | 位置/运动整合与抑制；不证明具体机器人算法 |
| Agrawal等，2020，*Central processing of leg proprioception in Drosophila*，[PubMed](https://pubmed.ncbi.nlm.nih.gov/33263281/) | 摘要：13Bα、9Aα、10Bα生理及激活行为 | 姿态/运动/振动处理不同；不要把所有9A细胞都等同2025年chief 9A |
| Lesser E等，2024，*Synaptic architecture of leg and wing premotor control networks in Drosophila*，Nature，[全文](https://www.nature.com/articles/s41586-024-07600-z) | 前运动连接模块与比例输入 | 模块化招募；不是跨腿瞬时最优分配的直接证据 |
| Azevedo AW等，2020，*A size principle for recruitment of Drosophila leg motor neurons*，eLife 9:e56754，[原文](https://elifesciences.org/articles/56754)、[全文镜像](https://pmc.ncbi.nlm.nih.gov/articles/PMC7347388/) | 电生理、力与招募顺序，亦有不同感觉反馈 | 招募受能力/反馈限制；不能推出S先P后 |
| Dallmann CJ等，2017，*A load-based mechanism for inter-leg coordination in insects*，Proceedings B 284:20171755，[全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC5740276/) | 自由行走竹节虫，运动/地反力/肌肉记录及机械模型 | 负荷转移参与协调；物种与神经回路定位须区分 |
| Pratt BG等，2024，*Miniature linear and split-belt treadmills reveal mechanisms of adaptive motor control in walking Drosophila*，Current Biology 34:4368–4381.e5，[全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11461123/)、[PubMed](https://pubmed.ncbi.nlm.nih.gov/39216486/) | 跑台行为、机械感觉干预，中腿步距调整 | 腿职责有条件性；非已定位长期记忆或特定效能学习回路 |
| Wosnitza等，2013，*Inter-leg coordination in the control of walking speed in Drosophila*，Journal of Experimental Biology 216:480–491，[摘要](https://pubmed.ncbi.nlm.nih.gov/23038731/) | 步速/协调与截腿行为 | 即时身体调整可行；行为适应不能直接归因某学习模块 |

最重要的证据分界：形态连接证明“存在可能路径”，电生理/干预证明特定状态下的作用，尚没有这些论文直接证明本文的K矩阵、资格矩阵E、快参数η或神经投影更新。本文不使用真实MaleCNS突触权重，不宣称连接组拓扑优势。

## 计算与机器人先例

| 文献与一手链接 | 已核对的核心内容 | 对本研究创新主张的约束 |
|---|---|---|
| Haruno M、Wolpert DM、Kawato M，2001，*MOSAIC Model for Sensorimotor Learning and Control*，Neural Computation 13:2201–2220，[作者PDF](https://wolpertlab.neuroscience.columbia.edu/sites/wolpertlab.neuroscience.columbia.edu/files/content/papers/HarWolKaw01.pdf) | 前向/逆模型成对学习与职责选择 | 预测结果驱动控制职责分配并非新概念 |
| Härkegård O，2004，*Dynamic Control Allocation Using Constrained Quadratic Programming*，[作者PDF](https://www.research.harkegard.se/papers/dynamic_control_allocation.pdf) | 分配随历史/带宽变化，位置与速率约束 | 时序、饱和与自动再分配不能单独算创新 |
| Härkegård O、Glad ST，2005，*Resolving actuator redundancy—optimal control vs. control allocation*，Automatica 41:137–144，[出版页](https://doi.org/10.1016/j.automatica.2004.09.007) | 二次代价下最优控制与分配的关系 | 需要明确神经实现与优化实现的等价范围 |
| Bellec G等，2020，*A solution to the learning dilemma for recurrent networks of spiking neurons*，Nature Communications 11:3625，[原文](https://doi.org/10.1038/s41467-020-17236-y) | 资格迹与学习信号的e-prop框架 | 延迟资格分配已有先例；TER不是已验证的e-prop生理实例 |
| Kumar A等，2021，*RMA: Rapid Motor Adaptation for Legged Robots*，RSS，[论文](https://www.roboticsproceedings.org/rss17/p011.pdf) | 基础策略与从历史推断的适应模块 | 快适应、未知动力学和本体历史本身不新 |
| Nahrendra IMA等，2023，*DreamWaQ: Learning Robust Quadrupedal Locomotion With Implicit Terrain Imagination via Deep Reinforcement Learning*，ICRA，[作者稿](https://arxiv.org/abs/2301.10602) | 有限传感下的鲁棒四足学习，实际室外验证 | 同样状态历史的强latent基线不可缺 |
| Da X等，CoRL 2020 / PMLR 2021，*Learning a Contact-Adaptive Controller for Robust, Efficient Legged Locomotion*，[会议论文页](https://proceedings.mlr.press/v155/da21a.html) | 结合模型控制与RL的接触适应 | 接触自适应/层次控制不是空白领域 |
| *NeuroMechFly v2: simulating embodied sensorimotor control in adult Drosophila*，2024，Nature Methods，[论文记录](https://pubmed.ncbi.nlm.nih.gov/39533006/)、[作者PDF](https://gizemozd.github.io/assets/pdf/2024_neuromechflyv2.pdf) | 节律与机械反馈的混合控制、复杂地形及多感觉任务 | 生物节律加反射不能作为唯一创新 |
| Lyu S等，2024，*RL2AC: Reinforcement Learning-based Rapid Online Adaptive Control for Legged Robot Robust Locomotion*，RSS，[正式论文页](https://www.roboticsproceedings.org/rss20/p060.html) | RL结合快速自适应扭矩补偿，单腿等扰动验证 | “网络+在线效能补偿”需要比此更明确的增量 |
| Peizhuo Li等，2025，*SATA: Safe and Adaptive Torque-Based Locomotion Policies Inspired by Animal Learning*，RSS，[会议页面](https://roboticsconference.org/2025/program/papers/124/)、[作者稿](https://arxiv.org/abs/2502.12674) | 动物学习启发的自适应力矩策略 | 生物启发与鲁棒运动的组合本身不能建立新颖性 |
| Zhou H、Zhang X、Tzoumas V，*Adaptive Legged Locomotion via Online Learning for Model Predictive Control*，[作者稿2025及更新](https://arxiv.org/abs/2510.15626) | 随机Fourier残差、在线最小二乘、MPC及仿真；页面标注RA-L | 在线学模型再做MPC已有明确先例；其理论不能直接移用于TER |
| Allard M等，2026，*Getting robots back on track by reconstituting control in unexpected situations with online learning*，Nature Communications 17:3715，[论文](https://www.nature.com/articles/s41467-026-70256-y)、[作者实现](https://github.com/adaptive-intelligent-robotics/FLAIR) | 分层命令—行为建模与在线适应 | “按实际执行效果重建控制”不是独占主张；须区分动作级别和动力学假设 |

## 检索所得的负面约束

未找到足够一手证据支持：DNa02/DNg13各自编码固定身体加速度；果蝇用逐腿标量表示可用摩擦；9A实现有符号身体预测残差；某条确定回路实现饱和约束QP；Go2式S/P大小关系反映DN招募顺序。以上均不能写进生理结论。

有研究价值但仍待证明的部分，是**保留时间与因果可辨识方向的作用表示，作为神经招募群体的共享协调变量**。它必须在同观测、同动作域、同数据与合理计算预算下，优于或补充上述强方法；新命名和更好的单个控制误差都不足以单独支持该结论。
