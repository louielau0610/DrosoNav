# Recovery-Aware Replay A执行记录

R0：用户正文为执行要求，附件为参考设计。读实际AGENTS/mainline/overview、原协议/报告/解释/执行、原池/探针/训练与评估。真实174803为3种子合计。冻结120新主测试、24新验证、240独立快照候选世界；测试未揭盲。

R1：11905原专家状态按既存动作重建，所有context/原终点一致；120次warmup重建诊断不产生新监督。三个DA池均640个真实学生episode、120基础训练世界；未使用BC-extra或历史测试世界。恢复标签及全部源身份/连续段/可挽回性探针保存。各类型62–532个episode，不能当独立世界。

开发批_01在揭盲前发现短窗口虽限4次，稀有恢复帧全程仍重复112次，停止保留。正式_02从原相同BC重新开始，复用已经完成的索引/诊断；恢复帧新增完整池曝光epoch≤4、全程≤8约束。没有依据验证/测试成绩修改参数。

抽样：Standard实际恢复18.9–20.9%；Recovery14.999%，不是提高总恢复比例，而是等额目标三类和重复限制。恢复稀缺B预设条件不成立，b_eligibility.json在揭盲前给出B no-go。

R2已完成：Bio/Small/Scrambled各Standard/Recovery×3种子，同数据、相同BC热启动、各2048更新。完整池从第一步起冻结可用，不冒充上轮逐轮在线DAgger。

5项针对性检查覆盖标签优先级/历史、采样配额与重复、特征白名单/前缀、快照噪声光流/队列恢复、与原学生执行路径一致性。受代码更改影响的快照/执行两项独立重验，不重跑历史实验。R3已冻结180个独立世界快照、每类60；来源Bio88/Small23/固定合法前缀69，未用教师结果筛选。正式120世界/同起点/OOD评测已完成，R4统计和R5完整报告/解释/图/文档同步均完成。

正式18次重训全部完成，36864个优化更新；每种子训练墙钟在training_complete.json。预先指定的B覆盖触发为false，未启动B。训练状态的教师探针共270个：near58/90到达、stalled30/90、post-turn82/90，合计13798次诊断调用；这些不是独立世界或全池可恢复支持的穷举，不能从探针成功数推定全池可恢复episode数量。

## R4/R5/R6最终状态与成本

6840条实际评估episode，学生在线教师调用/接管均0，未复用测试轨迹；120主世界与180快照世界分别聚类。5类OOD各12同源世界，不增加独立样本量。18个逐步训练日志逐一核实各2048行，总36864更新/2359296抽样事件；原始记录、未选末轮和所选权重均保留。

正式评估463462步，独立快照候选捕获27914步；评估墙钟3922.5秒（约65.4分钟），含写盘与离线诊断。单进程时延随后独立运行，不计新结果样本。原始监督查询0，重建warmup120、训练教师探针13798、最终离线动作注释29036、Oracle参考28100均单列为诊断。索引/探针由开发批已完成结果复用，没有二次调用冒充独立数据。完整机器可读成本见costs.json。

5项针对性检查通过：分类/完整过去、受限配额/稀有帧实际上限、特征白名单与因果前缀、噪声/光流/队列快照恢复、与原学生执行通路一致。仅因真实代码更改对受影响项做专项重验；没有重跑历史实验。三类实际快照工程冒烟只用训练世界，不产生监督或使用封存世界。四张实际图已查看、布局可读。

主门槛NO-GO；到达区间排除+10百分点量级，碰撞区间未满足+5上界；同起点和可恢复子集也无收益。B按预先登记条件为false，R6不进入B。不在A负结果后修改标签/配比/择模或追加采集。本轮结束于报告，后续建议见recovery_next_steps.md。

## 完整复现命令

在工程根目录用新的输出名；这是复现同一冻结基准，不能将复用世界称为新的确认研究。需要原始只读数据及桌面设计文件，来源见config.json/field_mapping.md。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:PYTHONIOENCODING='utf-8'
py -3 -B -m unittest research.flynav_v03.recovery_tests -v
py -3 -B -m research.flynav_v03.recovery_data --stage init --out results/flynav_v03_recovery_A_new
py -3 -B -m research.flynav_v03.recovery_data --stage index --out results/flynav_v03_recovery_A_new
py -3 -B -m research.flynav_v03.recovery_train --stage plans --out results/flynav_v03_recovery_A_new
py -3 -B -m research.flynav_v03.recovery_train --stage train --out results/flynav_v03_recovery_A_new
py -3 -B -m research.flynav_v03.recovery_evaluate --stage bank --out results/flynav_v03_recovery_A_new
py -3 -B -m research.flynav_v03.recovery_evaluate --stage evaluate --out results/flynav_v03_recovery_A_new
py -3 -B -m research.flynav_v03.recovery_evaluate --stage timing --out results/flynav_v03_recovery_A_new
py -3 -B -m research.flynav_v03.recovery_report --out results/flynav_v03_recovery_A_new
```

报告解释为研究判断，完整数据/统计由上述入口产生；interpretation.md记录本次实际发现。代码快照包括新模块、同版本v0.3共用模块与25个v0.1前端/配置依赖，结构原始输入仍在配置记录的只读历史路径，无新增连接组下载。
