# MaleCNS · v37 神经避障

v37 根据目标方向、机身运动和逐对象障碍观测，直接输出纵向速度与偏航角速度。足式 Go2 用于 MuJoCo 训练验证。Go2-W 通过 MID-360 和里程计运行导航，单障碍配置负责绕行后回线，四静态障碍区域配置另加载一份训练过的动作读出。[导航权重](channel_competition/models/v37.pt) · [区域读出权重](channel_competition/models/region_readout.pt) · [足式机身策略](common/go2/sources.json)

## 从干净检出开始

Round 3 的 FlyNavCore、同预算 GRU 与论文基准入口见[模块说明](channel_competition/README.md)。可在仓库根目录使用 `.venv-go2\Scripts\python.exe -m channel_competition.train_e2e --output runs/paper_v3` 运行五阶段课程。

使用 Python 3.12。在仓库根目录运行以下命令，核对单障碍采集中的 209 次 v37 决策和四障碍采集片段中的 9 次区域决策。

```sh
python -m pip install -e .
python -m channel_competition.go2w_field_verify deployment/first_trial
python -m unittest discover -s tests
```

## 运行入口

第 11 轮在四个新布局及镜像中检验了让行何时有用。左侧斜向折返中，发布版没有写入有效让行信号。增强写入后还需撤回上游重新产生的一拍前进，才能避开前足接触；右侧镜像仍失败。后方追近时，统一压掉两拍前进反而让两个原本通过的镜像发生后腿接触。共 36 条主批足式分支和 8 条追加分支，冻结发布权重。[因果分支、预测错误与适用条件](channel_competition/README.md#折返与追近时该撤回哪一股前进驱动)

第 10 轮逐毫秒追踪第二次相遇的足端净空。原失败左例中，保留转向并短时加强后退可以通过，同时把转向置零却转为机身前端接触。更早的两拍里，同一对象的通行增量虽已撤回，上游仍在驱动前进。以已有让行强度调节这部分正向驱动后，左例通过，右例整条轨迹相同。[足端净空与前进驱动来源](channel_competition/README.md#足端净空与前进驱动来源)

第 09 轮冻结实验追到第二次相遇时的感觉证据写入。原斜向折返的两个镜像中，停车余量扣分和弱时序增益共同压低了让行活动。分别干预两项仍接触，合用后均通过；只将增强后的证据送入有效纵向通路也均通过。四个新条件均如预测降速，两个获救。提前 0.30 秒写入又救回一个时序镜像，另一例在缓慢后退时仍有前腿接触。[停车余量、写入时机与动作通路](channel_competition/README.md#停车余量与折返时的让行写入)

冻结 v37 的第二次相遇实验中，按同一对象的额外前进活动，提前判对了六个共同状态对让行干预的强弱。斜向折返左例的有效历史主要在看到折返后的前三拍写入。两个斜向镜像的原版和普通滤波器都发生接触；从相同状态增强该对象三拍的让行活动后，两例均安全通过。[第二次相遇的动作与接触](channel_competition/README.md#第二次相遇时的逐对象历史) · [此前的解除让行实验](channel_competition/README.md#解除让行与再次减速)

冻结 v37 的机制研究发现，局部方向竞争会削弱纠偏驱动，纵向响应还取决于平均方向。有界合向量在两个镜像竞争通道中改变了转向和车体运动。普通函数近似了局部读出；解除其强度衰减后，两个既有静止障碍超时仍然出现。[方向群体、动作通路与配对结果](channel_competition/README.md#局部方向群体怎样影响转向与纵向运动) · [此前的释放门实验](channel_competition/README.md#冻结回路的机制实验)

| 用途 | 命令 |
| --- | --- |
| 足式四墙避障 | `python -m channel_competition.simulate --output runs/four-walls` |
| 足式静动交错 | `python -m channel_competition.simulate --case channel_competition/data/crossing.json --output runs/crossing` |
| 复现 v37 最后一轮读出训练 | `python -m channel_competition.train --output runs/readout-fit` |
| 生成 Go2-W 安装包 | `python deployment/build.py --output dist/go2w-v37` |

实验命令使用新的输出目录。上述两例属于已见开发条件，选定权重分别在 27.56 秒和 44.84 秒无实际接触通过。Go2-W 回线结果来自实机检测驱动的运动学重放，首次实车运动使用的是 v21。[网络与训练数据](channel_competition/README.md) · [现场接入与部署](common/README.md) · [回线重放结果](channel_competition/evidence/go2w_v37_route_01.json)

Go2-W 四静态障碍修复版 `go2w_v37_region_02` 已归档。同一次实机采集重建的 11 个有效起点，原增益标定版通过 6 个，修复版通过 11 个。另一个起点已与估计轮廓重叠。实车复测仍待进行。[逐条件结果](channel_competition/evidence/go2w_v37_region_02.json) · [复跑与续训材料](channel_competition/README.md#四静态障碍区域读出) · [现场配置](common/README.md#四障碍区域配置)

## FlyNavCore 论文实验

Round 3.5 使用相同权重补齐推理比较与轮足因果闭环。种子 101 在完整可容车的四障碍穿越通过 11/11，阴影预热接管通过 7/8，原冷启动诊断为 4/11。新增去意图消融通过 92/100，完整模型与去意图模型在竞争墙均为 20/20。主表同时报告 300 个种子与场景配对、50 个基础布局的簇区间和 Pilot24 的串行延迟检验。[审计报告](runs/paper_v3/audit.md) · [逐条件轮足结果](channel_competition/evidence/paper_v1/table3_go2w_pure_neural.json)

Round 3 在相同的 100 个未见场景上评测三个从零训练的 FlyNavCore，分别安全通过 91、89 和 91 场。五个家族包含 50 个基础布局及各自的镜像。相同训练预算下，matched GRU 通过 73、78、79 场，large GRU 通过 72、72、71 场。MPPI 384 安全通过 81 场。种子 101 在六个紧迫追近场景全部逃逸，全局降速消融发生六次追尾。竞争墙上的完整回路与单位方向消融均通过 20/20。四次轮足 PPO 适配中，四障碍最高通过 5/11，遮挡噪声最高通过 4/8，各权重保持单障碍回线 1/1。[主表](channel_competition/evidence/paper_v1/table1_main.json) · [消融](channel_competition/evidence/paper_v1/table2_ablations.json) · [轮足迁移](channel_competition/evidence/paper_v1/table3_go2w_pure_neural.json) · [实验审计](runs/paper_v3/audit.md)

FlyNavCore 由五段可微回路组成。Round 2 使用双尺度方向感受野、共享障碍感知 critic 和长视野 recurrent PPO，与两种容量的 GRU 同预算比较。种子 101 的主预算权重在足式 `pilot24` 通过 23/24，Go2-W 离线四障碍通过 5/11，单障碍回线通过 1/1。增加到 314.6 万步后，固定代理验证通过 19/40，低于 34/40 的正式测试启动门槛。开发实验与逐例轨迹保存在 `runs/paper_v2/`。[实验协议和运行入口](channel_competition/README.md#flynavcore-论文实验)
