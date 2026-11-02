# 实际字段映射

| 用途 | 真实字段/来源 | 本批处理 |
|---|---|---|
| DAgger身份 | trajectories/da_*.json: identity.episode_id/scene_group_id/seed/round/policy_version/rollout_source | 全部保存到state_index_<seed>.csv，不用新序号替代 |
| 监督位置 | data/da_*.npz: loss_valid/action/startup；JSON trajectory.ready/expert_action/observation_time | 按有效块/帧与ready记录逐一对齐；不使用padding |
| 视觉输入 | 历史FEATURE_KEYS与context | KEYS原样，元数据键均以下划线分开，训练tensors白名单 |
| 决策状态 | trajectory.before.position/heading/motion/pending/obstacles/time/steps/path | 几何只计算采样标签和诊断 |
| 延迟命令 | queued_action/executed_action，before.pending | 标签监督本拍入队，执行上一拍；不把实测速度当指令 |
| 半径/目标/动态速度 | scene.radii/goal/velocity，World固定robot_radius | 分类/物理恢复使用，学生不读 |
| 完整过去 | 逐episode trajectory.before列表 | 11个连续物理时刻形成1秒窗口，短历史不伪造 |
| 原专家数据 | policy_features.npz: split/episode/action/context/loss_valid；policy_scenes.json | 仅train；未存完整物理历史，固定warmup教师动作后按已存标签重放，核对所有context及原终点 |
| 快照视觉状态 | Frontend.encoder.previous/previous_mask、local.states；块内过去KEYS | 原相机计算所需完整历史；不重置、无未来帧 |
| 快照物理状态 | World全部动态数组、队列、时钟、路径、RNG与previous_image | 原剩余时限继续；静态相机ray和池化矩阵由原配置重建 |

旧专家重建只调用120次未存warmup命令，另列诊断，不新增训练标签。A不调用新教师生成监督；训练可用old=11905帧，各种子DA新增57054/58311/59438帧。恢复类不是原phase列的重命名，near/stalled/post_turn按本批协议由真实历史重新标记。

## 派生标识与重复计数字段

原专家NPZ只有真实整数episode，没有episode_id字符串、policy_version、DAgger轮或逐步入队/执行列。本批`legacy_policy_<原episode整数>`是可追溯的规范标识；policy_version=-1表示不适用、collection_round=0表示原始专家源，均不是声称原文件存在这些列。入队/执行是按既存标签和重建warmup得到的物理派生记录。新DA的episode_id/policy_version/round则直接来自保存的identity。

`plans/state_repeats_*.csv`的max_epoch_draws沿用内部短窗口计数名，指16更新多样性窗口；完整池曝光epoch的恢复上限见sampling_summary.maximum_recovery_full_pool_epoch_repeat与batch_statistics.maximum_recovery_state_in_full_pool_epoch。两者不混淆。全程draws为真实抽样次数；episode_repeats.csv和segment_repeats.csv给出对应聚合。帧ID去重不是物理状态或统计独立性的证明，世界才是推断单位。
