# v37 网络与训练

## 一次决策怎样产生

1. `BioNavigator` 将最多八个检测框转到机身坐标，每个槽编码十二项观测和一个跟踪身份。身份随对象移动，按距离重排槽位时也能接续运动历史。[感知编码与递归状态](bio_navigation.py#L95)
2. 方向群体结合目标方向、可见表面和机身尺度估计局部行进方向。快速与持续活动共同驱动前进和转向。[方向感觉场](spatial_navigation.py) · [方向群体与动作读出](fly_navigation.py)
3. 运动背景和接近活动按跟踪身份更新；横穿、让行及墙端感觉调节相应对象的响应。v37 的早期意图收缩随当前观测重算，最后一层保留已学到的横穿前进读出。[逐对象历史](object_motion.py) · [横穿响应](crossing_choice.py) · [墙端意图](passage_intent.py) · [v37 最终通路](passage_recovery.py#L11)

## 复现训练

`data/readout_training.npz` 保存最后一轮拟合用过的决策状态、意图、刷新事件和动作目标。训练从发布权重复用冻结主干，将早期意图的两个标量和横穿前进的两组参数恢复为原始初值，再分别做 90 次 Adam 更新。输出目录包含 `v37.pt` 和 `fit.json`。这能重现发布版的最后一轮局部训练；训练前的历史探索可从 Git 历史查阅。[训练实现](train.py#L41) · [训练数据](data/readout_training.npz)

## 仿真与实机回放

足式实验用车身完整离开障碍区作为通过条件，分别记录实际接触、越界、过度倾斜和完成时间。5 cm 保守包络只用于预警。场景文件包含布局、感知种子和意图种子。添加 `--record-video-states` 可保存关节与场景状态；安装 `python -m pip install -e ".[video]"` 后，可用 `python -m common.go2.simulation_video EPISODE.npz --output replay.mp4` 渲染该次运行。[仿真循环](bio_simulation.py#L53) · [完成判据](../common/go2/completion.py)

Go2-W 单障碍回放使用首次实机采集的 240 帧感知输入和固定意图种子，核对全部 209 个决策时刻的速度、转向和路线阶段。四障碍回放另核对两段采集片段的 9 次决策。[逐帧核对](go2w_field_verify.py#L25) · [参考记录](../deployment/first_trial)

## 四静态障碍区域读出

`field-v37-region` 加载 v37 并沿用目标、危险和受阻侧向意图三个增益 2.5、10.0、7.5。新增读出在 20 个重建及扰动布局上用离线规划动作监督训练，另用带噪检测训练短出口读出。运行时把当前跟踪框编码为路线坐标下的局部表面距离，结合原网络的纵向和转向输出、车体投影、车尾距出口的距离及剩余场地求出两个动作。车体中心已越线时，直行方向的扫掠净空和转身能腾出的车尾距离分别调节纵向和转向。在线输入不含训练地图或规划动作。[区域读出](region_readout.py) · [现场配置](go2w_shadow.py) · [动作与递归反馈](bio_navigation.py)

开发记录 `four_obstacles_jWXKJ1` 用于拟合身体响应和重建障碍轮廓。逐帧实测跟踪框下，从起点、21.01 秒、31.11 秒分支的整车通过时间分别为 9.40、3.30、3.55 秒。额外意图种子的通过数从 5/8 提高到 8/8，带遮挡和测量噪声的闭环通过 8/8。21 秒宽框分支的模拟停车后，车尾仅越线 3.8 毫米。第三、第四障碍的轮廓、实际接触和停车净空仍需实测。[逐条件结果及初始重叠记录](evidence/go2w_v37_region_02.json)

复跑包包含该次采集所用的 472 帧感知输入、414 条策略输出和 394 条已下发指令的时间及动作。安装仓库后，在仓库根目录解到新的实验目录，再运行主比较。输出的 12 行与证据文件中的 `final_checks.egress_main.runs` 对应。[复跑与续训包](data/go2w_region_02.zip)

```sh
python -m zipfile -e channel_competition/data/go2w_region_02.zip runs/region-02-archive
python runs/region-02-archive/region_repair/verify_deployed.py runs/region-02-archive/four_obstacles_jWXKJ1 runs/region-02-archive/main.json --candidate-only
```

续训从解压后的 `region_repair/` 开始。`general_final.pt` 和 `terminal2.pt` 分别是发布读出的常规与短出口分支，目录内含当时的监督样本、训练源程序和已有布局参数。`learn.py fit` 使用 CUDA，可通过 `--init` 载入对应分支。新候选请使用新的输出文件。
