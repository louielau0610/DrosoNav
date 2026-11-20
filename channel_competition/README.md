# v37 网络与训练

## 一次决策怎样产生

1. `BioNavigator` 将最多八个检测框转到机身坐标，每个槽编码十二项观测和一个跟踪身份。身份随对象移动，按距离重排槽位时也能接续运动历史。[感知编码与递归状态](bio_navigation.py#L95)
2. 方向群体结合目标方向、可见表面和机身尺度估计局部行进方向。快速与持续活动共同驱动前进和转向。[方向感觉场](spatial_navigation.py) · [方向群体与动作读出](fly_navigation.py)
3. 运动背景和接近活动按跟踪身份更新；横穿、让行及墙端感觉调节相应对象的响应。v37 的早期意图收缩随当前观测重算，最后一层保留已学到的横穿前进读出。[逐对象历史](object_motion.py) · [横穿响应](crossing_choice.py) · [墙端意图](passage_intent.py) · [v37 最终通路](passage_recovery.py#L11)

## 复现训练

`data/readout_training.npz` 保存最后一轮拟合用过的决策状态、意图、刷新事件和动作目标。训练从发布权重复用冻结主干，将早期意图的两个标量和横穿前进的两组参数恢复为原始初值，再分别做 90 次 Adam 更新。输出目录包含 `v37.pt` 和 `fit.json`。这能重现发布版的最后一轮局部训练；训练前的历史探索可从 Git 历史查阅。[训练实现](train.py#L41) · [训练数据](data/readout_training.npz)

## 仿真与实机回放

足式实验用车身完整离开障碍区作为通过条件，分别记录实际接触、越界、过度倾斜和完成时间。5 cm 保守包络只用于预警。场景文件包含布局、感知种子和意图种子。添加 `--record-video-states` 可保存关节与场景状态；安装 `python -m pip install -e ".[video]"` 后，可用 `python -m common.go2.simulation_video EPISODE.npz --output replay.mp4` 渲染该次运行。[仿真循环](bio_simulation.py#L53) · [完成判据](../common/go2/completion.py)

Go2-W 回放使用首次实机采集的 240 帧感知输入和固定意图种子，核对全部 209 个决策时刻的速度、转向和路线阶段。参考输出来自整理前的 v37 安装包。[逐帧核对](go2w_field_verify.py#L13) · [参考记录](../deployment/first_trial)
