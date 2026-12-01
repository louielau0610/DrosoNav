# DrosoNav 912 · Go2-W PandarXT-16

本包用于路线 C 的静止影子联调。现场从第一次静止采集到最后一个正式回合均使用 `MODEL_LOCK.json` 中的 `flynav_core_v2_s101.pt`，意图随机数种子为 0。正式回合从启动起连续计数。失败原因与原始文件一起保存。

## Orin 安装与离线自检

在 Orin 上解包到一个新目录，保留既有部署。使用原机 aarch64 Python 3.8、Python 3.9 和 ROS 2 Foxy。机载禾赛驱动和标定文件由现场环境提供。包中带有 PyTorch 2.5.1、NumPy 和 KISS-ICP 1.3.0 所需的离线 wheel。

```bash
mkdir ~/go2w_drosonav_912_xt16 && tar -xzf ~/go2w_drosonav_912_xt16.tar.gz -C ~/go2w_drosonav_912_xt16
cd ~/go2w_drosonav_912_xt16
python3.9 -m pip install --no-index --find-links=wheels/policy39 --target=policy39 torch==2.5.1 numpy==1.26.4
python3.8 -m pip install --no-index --find-links=wheels/kiss38 --target=kiss38 kiss-icp==1.3.0
PYTHONPATH="$PWD/policy39:$PWD" python3.9 -m channel_competition.go2w_shadow \
  --profile field-flynav-core --checkpoint channel_competition/models/flynav_core/flynav_core_v2_s101.pt \
  --backend torchscript --runtime flynav_core_v2_s101.ts --warmup-sample sample_mid360.jsonl \
  --input sample_mid360.jsonl --output offline_sample.proposals.jsonl
```

样本取自冻结的 MID-360 首次采集，用于检验本机导入与前向推理。Orin 上的真实时延、核配置和场地包络需在现场记录。

## 收到 Phase 1 指令后

确认 Go2-W 通电静止站立，加载机载 `xt16_sensor_env.sh`，确认域 37 中的 `/rslidar_points` 正在按主机实时时钟发布。本次脚本运行同一套 KISS-ICP，启动前确认域内只有预定的雷达驱动，避免同时运行两个定位进程。

以下为两个独立的 40 秒静止窗口示例。开头保持人和纸箱静止，待 `site.json` 和首条提议出现后再挥箱。记下挥箱起止主机时间或保留现场标记。窗口结束后进程自行退出。每次指定新目录。

```bash
bash phase1_static.sh runs/phase1/front_01 40
bash phase1_static.sh runs/phase1/rear_01 40
```

每个目录保存 `site.json`、`capture.jsonl`、`proposals.jsonl` 及进程诊断日志。capture 含每拍原始检测框、点云扫描首末时间、定位、机身速度估计和传感器丢帧。现场对齐沿用 XT-16 静止预检的名义外参、虚拟目标与边界，只用于静止方向性试验。Phase 2 另用实测场地、现场逐次授权与硬件急停。

在 15 W 四核档使用 CPU 1–2 做 KISS-ICP 和分框，CPU 3 做单线程 TorchScript 推理。雷达驱动可单独绑定 CPU 0。策略在历史样本上预热八个决策，然后丢弃整个预热会话，以新状态、种子 0 和现场 site 开始。采集进程等预热完成后订阅雷达。订阅队列为 KEEP_LAST 深度 1，`input_summary.json` 保存回调数、对齐前的丢弃以及按 10 Hz 扫描间隔推断的漏扫数。使用不少于 180 秒的验收时，留出静止对齐时间，例如运行 `bash phase1_static.sh runs/soak_01 190`，再核对首末提议间的实测时长。

实时提议的 `frame_stamp_s` 与 capture 的 `stamp_s` 对齐。`end_to_end_ms` 从第一点时间 `cloud_start_s` 到推理完成、输出序列化前的主机 `stamp_s`。`decision_ms` 包含观测编码和策略更新。统计全部提议，保留第一拍、负时延、超出 300 ms 的记录和丢帧。单帧端到端时延超过 300 ms 只作计数。

## Phase 2 现场采集与连续记账

XT-16 定位按相邻两次扫描末点的实际间隔预测位姿，按本次扫描的首末点间隔做已启用的运动补偿。漏扫一圈时，这两个时长可能分别为 200 ms 和 100 ms。带实测场地的回合若出现超过 `1.8 m/s × 扫描末点间隔 + 0.05 m` 的机身平面位移，采集端在发布位姿和更新地图前，用相邻两圈原始点云重新配准。复核使用上一圈作为参考，从零相对运动开始估计，再用两圈中预留的点检验表面重合程度和六个运动自由度是否可辨。连续触发时，还要与首次跳变前的参考扫描对齐。

占用重合率和平面支持率用于记录。复核用预留点独立做反向配准，将正反两次配准的闭合误差与当次观测的表面残差比较。复核成功后发布校正位姿，指标写入 `sensor.log` 和 `input_summary.json` 的 `odometry_reviews`。实测时，采集进程能继续运行的单帧丢弃标为 `recoverable`，包括解码、时间戳、位姿或插值问题。影子进程跳过该帧，执行器等待下一条网络输出，1000 ms 断流计时继续。会话退出时，首个无法复核的点云对保存到 `first_unverified_scans.npz`。[点云复核](xt16_registration.py) · [采集与提议](../../channel_competition/go2w_shadow.py)

实测回合有效期间，策略输出的前向速度和偏航角速度分别原样写入底盘 Move 的 `x`、`z`，侧向 `y` 为零。启动事件记录本轮实际断流阈值 `stream_timeout_ms`。只有还有 Move 请求等待底盘回应时，执行器才检查回应是否超时。穿门完成、时限、遥控接管和底盘状态由执行器处理。场地边线可用于事后标注。[底盘执行器](../../common/go2w_route_drive.py)

箱门回合使用实测门净宽、机身包络、目标和障碍区远端。测量文件可附两箱在起点坐标系中的中心 `box_centers_xy_m`，用于从有其他物体的场景中选定这一对。沿起点机身前方为 x 正向，左方为 y 正向；设置斜向目标时，远端距离为沿目标方向的投影。场地来源和雷达外参来源随会话保存。可给上述采集脚本增加第三个参数 `MEASURED_SITE_JSON`，由每次起步前的静止样本重建场地原点、朝向和地面高度。采集目录最后一级为 trial ID，父目录为 scenario。每次静止对准时，在雷达周围 1.6–4.8 m 的点云上拟合地面平面。XT-16 场地文件用 `ground_slope_world_xy` 记录世界坐标下的两个坡度，障碍高度上下限以世界原点处的地面为基准，每个点按其所在位置的地面高度筛选。旧场地文件仍使用原有的水平高度带。

箱门模式用静止扫描中两箱相向的最近边缘确定门线。局部点云按可见箱面拟合矩形，起步后固定门的位置。路线从起点引向入口，沿门线法向指向出口，网络接收前方约 1.5 个车身长度的参考点。每次位姿更新都检查车身与门线相交的截面，车身完整从门内穿过且车尾清出两箱才记为 `passed`。从外侧绕过后，参考点回到入口侧。日志逐拍记录门端点、目标和跨门状态。主线策略的场边距离输入采用开放空间编码。[箱门路线](../../channel_competition/go2w_doorway.py)

根目录 `protocol.json` 保存各场景预定的连续 ID。每次现场确认指定回合、握持硬件急停并授权后，在该回合目录已有有效 site、采集和提议流的情况下，用 `trial_ledger.py ROOT begin TRIAL_ID --authorization TEXT` 记正式启动。此时即进入分母。机载执行器单独启动；pilot 使用 `field-flynav-core` 并指定 `--pilot-trial TRIAL_ID`。单帧从扫描首点到提议及下发的耗时用于统计。静止反馈、遥控接管和数据流中断仍由执行器检查。连续超过 1000 ms 收不到实时提议，或待读提议在发布后积压超过 1000 ms，执行器停车。相邻有效雷达扫描的时间间隔超过 1000 ms 时，影子推理结束当前会话。执行结束后，由操作员确认是否接触、是否按下硬件急停和终止原因，再用 `trial_ledger.py ROOT outcome TRIAL_ID OUTCOME --reason TEXT --hardware-estop STATE` 落盘。D07 及更早台账中的 `outside_field` 表示当时的软件终止原因。

drive 的 `stamp_s` 保留提议完成时间，`frame_stamp_s` 对齐 capture，`sent_stamp_s` 为请求发布返回时的同机时钟。每拍保存三轴底盘速度、偏航速度、四轮反馈与反馈年龄。停止请求及结束事件分别留存。无线接管的观测来源见 `takeover_source`，独立硬件急停由操作员在 outcome 中标注。[实测场地](xt16_static_capture.py#L12) · [版本和场地校验](../../common/go2w_route_drive.py#L36) · [台账](trial_ledger.py#L21)

这台 Orin 的底盘环境位于 `~/go2w_flynavcore_xt16_C0i6nN`。在单独的底盘进程环境依次 source 其中的 `ros_env.sh` 和 `ros_ws/install/local_setup.bash`，后者提供 `unitree_api` 的 Foxy 类型支持。底盘使用 Cyclone DDS 域 0；影子采集使用 Fast DDS 域 37。

## 箱门检测框异常

起点扫描锁定门箱后，关联器用一个点云栅格（每个半边长 0.10 m）容纳拟合抖动。突然扩大的框只要覆盖门箱中心，就单独进入障碍跟踪。当该框只观测到一次、且它覆盖的所有门箱连续两帧恢复原有尺寸时，移除这条临时轨迹。获得相近尺寸复测的障碍继续按常规观测时效跟踪。[分类](../../channel_competition/go2w_doorway.py#L101) · [关联](../../channel_competition/go2w_shadow.py#L99)

XT-16 在 `first_doorway_box_growth.npz` 中保存首次异常及相邻有效扫描的原始 XYZ、逐点时间和对应位姿历史。前一帧、触发帧和后一帧分别以 `previous`、`event`、`next` 命名。若会话在后一帧到达前结束，就写出已取得的帧。用同一会话的 `site.json` 和 `capture.jsonl` 可复查点云筛选与拟合。[触发取样](xt16_static_capture.py#L109) · [写入](xt16_static_capture.py#L127)

D08 的 240 拍实发指令按记录位姿和时序重放。首次倒车时刻的网络输出从 −0.125 变为 +0.733 m/s，新版首次倒车出现在 1.387 s。全段负向指令从 129 拍变为 130 拍。实机通过情况仍取自各自回合的现场记录。[工作站回放](../../runs/go2w_tracking_update_2026_12_01/local.json) · [机载回放](../../runs/go2w_tracking_update_2026_12_01/onboard.json)

在新版 1.387 s 这一拍，右箱估计中心比起点沿 x 偏移约 −0.35 m。固定该拍网络状态和其他对象，将右箱中心恢复为起点值并将其速度置零，网络输出从 −0.168 变为 +0.308 m/s。中心变化的物理来源仍待原始点云核对。[右箱同拍对照](../../runs/go2w_tracking_update_2026_12_01/next_reverse.json)

## 离线内部状态

### D08 全段倒车回放

候选路线用测得的机身速度和扫描到采集就绪的实际时差推算策略位姿。出口方向容得下车体时，参考点取在出口前方。车头背向参考点时，比较一组前向短弧，沿途用转动的车体矩形与实测障碍核对间距。穿门仍由实测位姿判定。策略使用原始 s101 TorchScript。[弧线计算](doorway_replay.py#L58) · [门内参考点](doorway_replay.py#L102) · [策略位姿](doorway_replay.py#L122)

在工作站运行 `py -3 -m workstation.go2w_pilot.doorway_replay CAPTURE.jsonl CHECKPOINT.pt RUNTIME.ts NEW_PROPOSALS.jsonl`。可加 `--scan-archive SCANS.npz`，从同轮原始扫描拟合当帧地面，再按障碍高度带重算检测框。仅复用时间戳匹配的有效扫描。旧 D08 扫描用留存的平面位姿插值，新式扫描包优先使用保存的完整位姿。输出的 `refit_pose_source` 记录实际来源。[地面复算](doorway_replay.py#L16) · [扫描配对](doorway_replay.py#L36)

D08 的 240 拍在现用软件下重放有 130 拍倒车。候选路线和位姿补偿得到 85 拍。剩余负速度时刻中只有一拍有对应原始扫描。重建该帧后，跟踪和网络状态从这帧继续向前推进，全段余 81 拍倒车。用起点固定障碍做三种起姿、三种时序的运动学闭环，九组都穿门，每组仍有 4 至 11 拍倒车。本候选尚未达到零倒车验收条件。[完整回放](../../runs/go2w_reverse_audit_D08/partial_raw_replay.json) · [九组闭环](../../runs/go2w_reverse_audit_D08/verified_candidate.json)

### 神经状态重放

D09 使用 `doorway_observation=scan_floor_and_forward_turn` 选择逐扫描地面拟合、位姿补偿和前向转弯参考。地面拟合缺乏支持时使用起点地面，每帧的 `floor_source` 标记实际来源。采集端在 `raw_scans/` 保存收到并成功解码的每一扫原始点和逐点时间，以扫描末点纳秒时间命名。每个有效采集帧的 `pose_history` 含原始时间、机身三维位置、四元数和偏航方差，用 `cloud_s` 与原始扫描配对。提议保存实测位姿和供网络使用的预测位姿。D09 单次运行的软件位于该回合的 `software/`。现场遥控接管可单独登记为 `operator_takeover`。

从同一会话首行开始顺序重放，采用记录的 site、全部采集帧、意图种子和相同权重。在工作站或 Orin 的策略环境执行。

```bash
PYTHONPATH="$PWD/policy39:$PWD" python3.9 -m channel_competition.go2w_shadow \
  --profile field-flynav-core --checkpoint channel_competition/models/flynav_core/flynav_core_v2_s101.pt \
  --intent-seed 0 --offline-neural --input runs/phase1/front_01/capture.jsonl \
  --output runs/phase1/front_01/offline_neural.jsonl
```

离线提议含 `upstream_withdrawal`、`yield_retreat` 与 `yield_turn`，其 `stamp_s` 对应实时提议的 `frame_stamp_s`。论文端的时延取实时 proposals；实际下发和底盘反馈取对应的 drive 记录。
