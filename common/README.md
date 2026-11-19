# 足式 Go2 的感知、仿真与评价底座

两墙连续绕行实验同时记录整身安全清过前两墙和整程通过四墙。前者取前两墙的尾部净空同时为正的第一步，并检查此前的实际接触、边界与倾斜。动作移植按机身中心越过首墙横线后的首次决策或首次后退对齐，逐个 20 毫秒物理步验证执行的前进与转向分量。几何对照保存每一场的实际起点、墙、目标和地图边界。[两墙实验与重放](../channel_competition/README.md#v37-在两墙之间怎样从后退恢复前进)

冻结 v37 的失败复查沿用同一足式身体和整身通过定义。相同随机流的干预按 20 毫秒核对动作、位姿前缀；检测噪声种子和热身关节初值种子可分别改变。场地边界到末障碍远端的投影距离必须大于身体在行进方向的最小投影全长 0.64 米，才有同时满足边界与出区判据的可能。对五个来自旧到点任务的场景，这段空间只有 0.30 或 0.43 米。场景分开标注，历史评价保留原义。[几何核查](../channel_competition/frozen_failure_report.py#L35) · [各问题与证据](../channel_competition/README.md#冻结-v37-的已知问题逐项复查)

在足式仿真的旧初始化里，零时刻采集的障碍帧使用了定位尚未到达时记录的世界原点。非原点起步会把该帧障碍的绝对跟踪位置错移。本轮修正配置 `align_first_detection_to_localization=True` 在 0.04 秒收到首个定位包后回填它对应的采集时刻，0.08 秒送达的障碍帧据此配准。航向沿用采集时的估计。开关随回合记录保存，早期实验使用其历史配置。[平移与后边界对照](../channel_competition/README.md#v37-在两墙之间怎样从后退恢复前进)

## Go2-W 与 MID-360 现场接入

2026-11-18 静态测试的机载目录为 `~/go2w_static_v21_01`。Orin NX 有线地址为 `192.168.123.18`，机上 Livox 配置指定 MID-360 为 `192.168.123.150`。现场记录显示 `eth0` 有 1 Gbps 载波，该雷达地址未完成 ARP 解析，设备发现也无应答。启动 Humble 容器及两个感知节点后，Foxy 和 Humble 都收到 0 帧点云和 0 帧定位。现场先核对 MID-360 电源、实际接线及设备地址，再确认 Livox 点云和 IMU 开始出数，最后检查 FAST-LIO 定位。本次记录尚不能判定具体硬件原因。历史 rosbag 的接口可用，现场数据链路仍待恢复。[机载检查结果](../channel_competition/evidence/go2w_static_v21_deployment_01.json) · [Livox 驱动配置](https://github.com/Livox-SDK/livox_ros_driver2#4-configuration-files)

### 本机接口与接线后的首次检查

| 信号 | 该机记录与发布端 |
| --- | --- |
| 雷达点云 | `/livox/lidar`，`sensor_msgs/msg/PointCloud2`，帧 `livox_frame`。每点 22 字节，从偏移 18 读取无符号 32 位 `offset_time`。逐点时间等于消息头时间加纳秒偏移。FAST-LIO 配置也订阅该话题。 |
| 雷达 IMU | `/livox/imu`，由定位器消费。采集节点直接订阅原始点云和定位输出。 |
| 定位 | `/Odometry`，`nav_msgs/msg/Odometry`，父系 `map`、子系名 `livox_frame`。发布代码写入 FAST-LIO 的 IMU 状态位姿，旧片段中车体尚未标定，定位位置有变化而 twist.x 始终为零。配置选用车体位姿差分。发布器在 publish 之后更新协方差，开头可能为零，后续报告值可能滞后一帧。 |
| 安装变换 | 配置已填机载 FAST-LIO 给出的 `IMU_T_LiDAR`。现场量取从实际发布的雷达点云系到车体系的外参 `body_from_cloud_xyz_xyzw` 后，代码用它乘以 `IMU_T_LiDAR` 的逆得到里程计子系到车体系的变换。同名 `livox_frame` 不能用来推断雷达、IMU 和车体原点重合。[变换实现](go2w_mid360.py#L79) |

宿主机的 Foxy/Python 3.8 已读取旧 bag。现场先在感知发布端所在的 Humble 环境检查，复用现有的 `ubuntu22_dev` 容器、`/home/unitree/ww` 挂载与 `deploy_ws`。将工作区内的 `go2w_static_v21_preflight_2026-11-18.zip` 解压到 Orin 的 `/home/unitree/ww/go2w_static_v21_preflight`，在容器内执行以下命令。采集依赖当前发行版的 ROS 消息库和 NumPy。Foxy 宿主机的 Python 3.8 推理运行库留给已安装的 v21。`inputs` 优先使用已加载的 ROS 2 环境，普通宿主机终端默认加载 Foxy，把同样的检查用于跨环境复核。[启动脚本](go2w_static.sh) · [历史帧与机载源码证据](../channel_competition/evidence/go2w_mid360_alignment_01.json)

```sh
source /opt/ros/humble/setup.bash
source /home/unitree/ww/docker_ubuntu22/deploy_ws/install/setup.bash
cd /home/unitree/ww/go2w_static_v21_preflight
bash run_static.sh inputs
```

八秒检查输出收帧数、频率、点字段、配对数、最大有效定位间隔、最大配对帧龄以及到达相对消息时间的范围。`transport_ok` 表示至少一个有效配对且无输入错误，失败退出码为 2。历史混合 bag 的 0.9 秒片段收到 9 帧点云和 4 帧定位，6 帧可配对。现场日志另显示 Orin 时钟落在 1970 年且 NTP 未同步。收到消息后，用到达时间范围区分消息时间在未来和超出 0.30 s 的情况，并确认传感器、定位器和采集端使用同一时钟基准。回放 bag 时，给采集端启用 `use_sim_time`，由 bag 发布 `/clock`。[检查逻辑](go2w_input_check.py#L10) · [ROS 时钟约定](https://design.ros2.org/articles/clock_and_time.html)

### 现场信号与标定

| 配置项 | 填写依据 |
| --- | --- |
| `odom_topic`、`cloud_topic`、`*_frame` | 在机载环境用 `ros2 topic list -t` 或 `rostopic list -v` 核对类型和消息头。里程计类型为 `nav_msgs/Odometry`。记录父系、子系、点云系和车体系的实际名称。定位选用连续且重力对齐的本地世界系。 |
| `cloud_format` | `livox_custom` 解码首点时间和逐点偏移。`livox_pointcloud2` 按 `point_time_field` 选择本机的 uint32 相对纳秒 `offset_time` 或通用配置的 float64 绝对纳秒 `timestamp`。`registered` 限于世界系中已去畸变的当次扫描。该机的 `/li_loc/lid_pcl` 输出帧标为 `livox_frame`，累计地图也不具备这一输入语义。[原始点解码](go2w_mid360.py#L129) |
| `body_from_cloud_xyz_xyzw` | 原始点云需要从**实际发布点云系到车体系**的平移（米）和单位四元数（x,y,z,w）。用已核对的静态 TF 或实测安装外参，注意驱动中已应用的外参。注册单帧模式填 `null`。车体系采用前 x、左 y、上 z。 |
| `odom_child_frame`、`body_from_odom_child_xyz_xyzw`、`twist_source` | 里程计子系为车体时安装变换填 `null`。若发布器确实给出子系速度，选 `odometry` 使用 longitudinal x、angular z。若定位只给位姿，选 `pose_difference`，用约 80 ms 历史车体位姿估有符号前速和角速度。若子系在雷达／IMU 原点，同时填写该子系到车体系的外参以补偿转动杆臂。[ROS 里程计定义](https://github.com/ros2/common_interfaces/blob/rolling/nav_msgs/msg/Odometry.msg) |
| `field_in_world_xy_yaw`、`goal_field_xy_m`、`limits_field_xmin_xmax_ymin_ymax_m` | 在当前 `map` 中标定场地原点和正 x 轴上的第二点，朝向为两点位移的 `atan2(Δy, Δx)`（弧度）。目标方向参考点和矩形边界用场地坐标。定位重启后重新对齐。 |
| `obstacle_z_world_min_max_m`、`self_body_xmin_xmax_ymin_ymax_m` | 在平地测量碰撞相关的世界系高度及自体回波的车体系平面范围。用已量高度的墙板和低障验证地面剔除，并从车头、两侧、车尾检查近地覆盖。安装高度和俯仰影响实测结果。[MID-360 规格](https://www.livoxtech.com/mid-360/specs) |
| `heading_std_if_unreported_rad`、`box_measurement_std_m` | 首选已核实的里程计 yaw 方差 `pose.covariance[35]`（rad²）。发布器不报告有效方差时，以独立朝向参照测重复定位误差，填其标准差（rad）。用墙板／箱体的重复观测对照实测中心，估计框心测量标准差（米）；单面观测造成的尺寸偏差另外记录。 |

### 验收配置并采集一次实机记录

以下命令从解压或仓库根目录执行。默认模板缺少八个现场项。`--check-site` 可离线列出缺项，在配置可用时输出由标定外参推导的里程计子系到车体变换，供现场核对。航向方差缺失时另需填写实测的航向标准差。采集可在 Humble 环境落盘，输出可送到已有 PyTorch 的 Orin 宿主机或工作站。

```sh
cp -n common/go2w_orin_mid360.json site.json
# 将 site.json 中的现场项填为实测值，再运行采集。
python3 -m common.go2w_capture --site site.json --check-site
python3 -m common.go2w_capture --site site.json --output run01.frames.jsonl
```

配置验收复用采集侧和推理侧的校验。实测验收用已知墙板核对框心、左右方向和车尾覆盖，再比较不同帧的箱体框心与实测基准，区分重复性与可见面偏差。[配置验收实现](go2w_capture.py#L74) · [原有参数校验](go2w_mid360.py#L24)

第一条记录保存配置快照，各帧记录点云起止、接收及处理完成时间、里程计时间、位姿、速度、航向方差、保留点数、障碍框。无有效回波、缺里程计覆盖或错误时钟会记录 `drop`。一次完整扫描中有回波、过滤后没有框会保留为空检测。需要复查原始点时，可同时用系统自带的 rosbag 录这两路、雷达 IMU 和现有 TF。回放 bag 时让采集节点使用同一 bag 时钟。

### 数据如何进入网络

原始扫描按逐点时间用 3D 里程计插值去畸变。历史片段的点云约 10 Hz，里程计约 5 Hz。本机选取 0.25 s 插值间隔上限；观测到的相邻定位间隔为 0.1995–0.2006 s。部分末点晚于对应定位约 10 µs，允许偏差不超过 50 µs 的端点使用已有位姿，观测时间戳照实保留。整帧新鲜度上限仍为 0.30 s。一次定位释放两帧时依次更新跟踪，只用较新一帧产生该时刻的动作提议。之后移除自体回波，按世界高度和 5 m 平面感知范围筛选，在场地系以 0.10 m 八邻域栅格聚类；至少三个占用格形成可见矩形。单面长墙可能偏薄，近物可能合并，细杆可能漏掉，需要现场参照核对。[采集调度](go2w_capture.py#L15) · [里程计](go2w_mid360.py#L106) · [插值](go2w_mid360.py#L174) · [障碍框](go2w_mid360.py#L194) · [场地系观测](go2w_mid360.py#L227)

现场顺序为静止看已量的墙板、底盘静止时移动单个箱体、人工控制车体转向时复看同一静态墙。核对左右符号、速度方向、墙的虚假运动、遮挡后跟踪年龄、轮边低障覆盖，以及处理延迟和掉帧。在单独授权实车运动后，再核对高层速度接口、独立遥控停止、命令失联及停车距离。宇树的 Go2-W SDK2 示例给出了 `SportClient.Move(vx, 0, wz)` 与 `StopMove()` 的对应关系；当前采集和推理程序只产出记录。[宇树 Go2-W 官方示例](https://github.com/unitreerobotics/unitree_sdk2/blob/main/example/go2w/go2w_sport_client.cpp)

## 足式仿真记录

通行次序实验在相同足式身体和传感器随机流上，只平移第三个运动体首次启动及后续日程。运动体在机器人实际通过横穿线的横向位置处经过的时间用于事后判定中心先后，整身通过与实际腿部接触仍单独记录。已知仿真身份只供离线选取和核查干预；输入干预在选定时间窗口内跟随匿名轨迹键。历史安全指令重放按同一物理步执行并逐步核对，接触由仿真检测。[动力学与感觉干预](../channel_competition/encounter_order.py)

变速和失见实验先按原噪声产生所有检测，再依采集时间只移除第三个运动体的回波，随后按原延迟交给匿名关联器。八帧缺失共 0.8 秒，期间已关联的目标仍可能带着旧速度进入策略。重新检测时关联器可能创建新键，归档逐个保留新旧框及其测量年龄。有限时窗的动作交换按 20 毫秒物理步验证实际执行值，并在下一次决策恢复原策略。[实验入口](../channel_competition/encounter_visibility.py) · [逐回合记录](../channel_competition/evidence/encounter_visibility_01.json)

冻结基线比较沿用足式 Go2 在热身后对齐的起点、时间戳检测关联、物体轴航向、10 Hz 双动作和 110 秒时限。可选计时探针从模拟定位与传感器采样起计，到调用导航前读取前端耗时；物理推进与腿部策略在这一计时范围之外。同一路径的导航器读取相同的因果输入，保存的仿真名称只参与事后对齐。15 毫秒截止实验按整次前端及导航计算的实测耗时决定是否采用新指令。[计时实现](../channel_competition/frozen_timing.py) · [闭环比较](../channel_competition/README.md#冻结-v37-与动态-mppi-的整程比较)

v37 的参照交接先用相同的已执行观测、指令和随机流预热接手网络，再在指定决策或估计位置切换。v15 使用原有的 12 列对象编码，从其成功接手轨迹训练 v37 时，用记录中的匿名检测身份补回第 13 列。仿真物体名称仅作轨迹核查。物理通过与接触继续在完整足式闭环中判定。[配对干预与训练记录](../channel_competition/README.md#从四墙与横穿成功轨迹学习)

v36 用足式身体的估计前进速度、偏航角速度及带时间戳的关联框计算相对墙端进展。按每个匿名轨迹保存的感觉状态随框重排一起迁移。新确认中，平移整个四墙课程会改变身体遇到首墙的时刻，墙间距、机身、控制频率、成功口径与同种子配对保持一致。[感觉与足式配对](../channel_competition/README.md#首墙端点与进场速度)

v35 用 10 Hz 决策前的身体位姿和实际下发的两维指令，拟合下一拍身体坐标系的平移和偏航。物理文件的时间戳指向 20 ms 步的开始，位姿记录在这一步之后，训练包按决策前一物理步对齐。0.8 秒预测在两条整段留出轨迹上的平面位置均方根误差为 2.91、3.23 cm。该模型只参与离线训练，配对评价继续使用足式 Go2 的 MuJoCo 接触、边界和倾斜记录。[身体拟合与误差](../channel_competition/wall_retention_fit.py#L113) · [本轮证据](../channel_competition/evidence/wall_retention_01.json)

持续意图交换使用 v33 的同一份足式控制权重，接手网络先用已执行的感知和指令历史预热，在指定决策前只写入另一回合上一拍的持续意图。该值参加本拍原有的保持或重采样。比较每个交接前 50 Hz 的位姿与执行指令，安全性继续按全区通过及真实接触、越界、倾斜计。新几何对照只将第五墙靠通道的墙端延长 0.16 m，外端、运动日程和配对随机流相同。[交接实现](../channel_competition/encounter_attribution.py#L29) · [实验结果](../channel_competition/README.md#墙间通行时的持续意图)

v33 的横穿时机估计使用足式纵向响应标定。一阶系数换算的响应时间为 0.211 s，配合机身测得的前进速度、匿名障碍速度和尺寸，近似计算减速空间与加速通过时间。诊断中，进场位置或时间仅用于选择切换网络的时刻，接手网络继续根据自己的观测、记忆和已执行指令决策。120203 的 1 kHz 接触记录给出右前腿碰第五墙的时刻 24.246 s。并列报告的平面包络间隙用于描述机身与周围物体的位置关系。新四墙和右侧八斜墙的两项比较中，v33 与 v21 的 50 Hz 指令和位姿均逐值一致。[足式响应标定](go2/response.py#L8) · [同历史干预与分项结果](../channel_competition/README.md#第四墙出口与横穿时机)

横穿动作与贴墙感觉实验使用同一足式 Go2、匿名检测、10 Hz 导航、0.9 m/s 上限和障碍全区通过口径。网络中途交接先用已执行的指令和实际感知历史预热接手网络，再逐项核对交接前 50 Hz 的机身位姿与指令。v31 的两次晚接手均清空第二个运动体，随后实际接触第四墙，两个回合均计失败。v32 的身体感受区只影响局部方向群体，射线距离和真腿接触分别记录。[交接及贴墙诊断](../channel_competition/README.md#横穿动作与贴墙感觉)

逐对象运动历史实验使用带采样时刻的匿名检测框。跟踪器用采样时刻的估计位姿把框中心转到世界坐标，与预测位置在 0.55 m 内一一关联。速度轨迹超过 1.2 s 未看到就过期，新轨迹从新的运动背景开始。航向估计可以在旧位置附近找回尺寸吻合且唯一的轴向参照。开发试跑中，丢掉轴向参照曾让同一组 v21 指令在 13.94 s 开始偏离归档。修正后，八条记录的逐决策航向误差均为零。仿真名称仅用于轨迹评分与录像。闭环比较各版本使用相同的检测关联。[检测关联](go2/detection_association.py#L26) · [延迟检测回放](../channel_competition/object_motion_replay.py#L26)

v27 与 v21 的配对沿用足式 Go2、轴向感知、对齐起点、0.9 m/s 上限和 110 s 截止。所有八个静态条件的逐步指令与机身位姿完全一致。原六个混合条件 v27 通过 6 个，v21 通过 5 个。另四组新种子中 v27 通过 3 个，v21 通过 4 个。两段同步录像复用记录的机身、关节和障碍位姿，分别展示 v27 启动后越过障碍及新种子右后腿的实际接触。[重启三版回放](../channel_competition/results/restart_response_01/video/comparison.mp4) · [交错失败回放](../channel_competition/results/restart_response_01/video/crossing.mp4) · [逐项记录](../channel_competition/evidence/restart_response_01.json)

v21 与 v25 的配对诊断沿用同一足式 Go2 仿真条件。分墙统计按车尾沿任务方向越过墙后持续留在其前方计时，真实碰撞另记。八斜墙左例两版在第一墙的持续越过时间为 7.34 和 36.54 s，全区时间为 43.18 和 73.50 s。本次另做 15 个冻结对照回合，沿用原有感觉与身体接口。[轨迹与冻结对照](../channel_competition/README.md#v21-与-v25-的退化定位)

2026-11-18 的 v25 使用同一足式 Go2、对象轴向航向提示、对齐起点和 0.9 m/s 上限。评价按无实际接触、越界或过度倾斜地完整通过障碍区计算。原视频环境与意图种子 98302 / 112702 下，v25 在 8.96 s 持续越过第一墙，34.64 s 通过全区。同一环境换用意图种子 112701 后，车尾曾越过第一墙又退回，110 s 超时。四画面回放复用三条既有轨迹和本轮候选的已记录关节位姿，共用仿真时钟。十四例开发复测中 v25 静态 7/8、混合 6/6，三组新种子复核 3/3。[训练和物理结果](../channel_competition/README.md#三版优势的联合训练) · [同场四版回放](../channel_competition/results/retention_01/video/comparison.mp4)

2026-11-18 三版冻结对照核对了第一面墙的逐步投影净距。原视频 v22 车尾只在 34.82 至 34.88 s 越过第一墙远端，此后又退回。三画面对照已将累计首次越线显示为“尾部曾越过”，当前是否持续脱离见净距曲线，整体成功仍按安全通过整个障碍区记录。[冻结对照与完整证据](../channel_competition/README.md#三版冻结权重对照)

2026-11-18 的首批价值预拟合小试使用足式 Go2、对象轴向航向提示、对齐起点和 0.9 m/s 上限。八次新训练中两个后两墙短课程均在第四墙前超时，这两条经验参与了策略更新。八次新部署按实际接触、地图边界、倾斜和完整通过障碍区评价，七例安全通过，一例无接触超时。v21 的八条对照记录沿用原数据。[训练记录与下一步](../channel_competition/README.md#首批价值预拟合与下一轮静态训练)

2026-11-18 [意图反馈与定向训练](../channel_competition/README.md#意图反馈与定向训练)完成 32 训练＋12 复测，共 44 个新物理回合，另复用四条旧参考。v22 原固定四例通过，但补充意图采样出现一次 110 s 停滞，未采用；静态候选继续为 v21。身体策略、接触几何、控制周期、运动上限与成功口径未变，超时不等于碰撞，到达和停止不计分。

物理协议增加可选 `intent_seed`，只传给 `BioNavigator` 的意图生成器；不改变身体、传感、环境或运动残差生成器种子，默认仍沿用既有种子派生方式。补充复测使用相同环境种子与不同意图种子；不同路径的可见性和观测仍可能不同。新训练继续使用意图及上游运动探索，部署仅保留意图采样；没有对运动噪声做因果干预，不能声称它已被确定为停滞原因。真值仍只供回报和评价，神经网络保有完整动作权限。

本轮 112.96 s 对照视频重绘同环境／意图种子的旧通过与新停滞记录，独立标明碰撞体间距、保守包络与完成状态；共同一倍时钟、结束后保持画面。没有新增录像物理回合，已检查中段及结尾，无待续进程。

2026-11-17 [方向群体读出修正](../channel_competition/README.md#方向群体读出与有界归一化)已完成：生物网络增加可学习的归一化背景，避免接近抵消的群体被放大为满强度指令；身体、传感、控制周期、冻结足式 Go2 策略和物理成功判据保持原接口。当前静态候选为 v21，四例均无实际接触／越界／倾斜通过，平均 45.00→36.47 s；四墙镜像仍变慢，混合参考 v15 保留。只在神经内部修改读出，没有底座动作接管，前进上限仍为 0.9 m/s。

本轮 96 训练＋12 复测，共 108 个新物理回合；四条旧参考复用，实际接触与保守余量仍分开记录。八斜墙前后视频重用轨迹及碰撞体间距审计，不重跑物理。局部数值导数改善和静态开发成绩均不能推广为动态避障或真实感知验证；`object_axis` 无额外轴角噪声、非旋转障碍和起点对齐的限制继续适用。

2026-11-17 静态通过学习已完成，足式身体、传感、冻结身体策略和物理成功判据沿用原接口。[新学习流程](../channel_competition/README.md#静态通过学习与信用分配修正)修改训练用价值上下文、回合权重、进展奖励尺度与 PPO 更新接受检查；真值仍只用于回报和评价，只有神经策略生成导航动作。两／四／五／八静态墙课程使用 `object_axis` 与 `align_start`，前进上限 0.9 m/s；保守包络预警、实际接触、地图越界及倾斜继续分别记录。

选用八轮 v19 作为静态开发候选，四个固定任务均通过，平均 48.07→45.00 s，但八斜墙左侧退化；原 v15 仍为混合任务参考。96 训练＋10 复测共 106 个新物理回合，另复用两个参考；55.28 s 对照视频只重绘保存轨迹，没有额外仿真。学习中的四次 KL 超限尝试恢复了策略与 Adam 状态，身体接口和在线动作权限不受接管。无待续进程。

2026-11-17 交会课程与时间分层试验已完成，身体、感知、接触几何与成功判据没有修改，继续保留 v15。新候选 v18 保留原制动，只在神经内部把近时／较远时方向活动路由到快／持续驱动；八轮物理训练后原六例为 2/6，未选用。只移除第二个运动障碍的两个简化任务均通过，复杂任务仍未修好，详见[试验结果](../channel_competition/README.md#交会课程与时间分层试验)。

随机神经执行现在在 [BioNavigator.command](../channel_competition/bio_navigation.py#L336) 保存采样时的 `behavior_log_prob`，供 [pack_rollouts](../channel_competition/physical_learning.py#L33) 读取，避免用大批量浮点重算值替代实际行为密度。方向归一化可放大 batch=1 与整批计算的数值差异；超阈值样本须以在线形状复核，真实指令不一致仍拒绝。只允许恢复尚未进行首次 PPO 更新且权重相同的新采物理批次，不复用旧策略轨迹冒充在策略样本。

短任务使用首碰前记录的位姿／障碍相位作为新的环境初始条件，身体、感知与神经状态正常重新初始化，不是保存状态恢复。新评估首碰结束，旧视频保留完整结尾，失败时长不能直接比较。Windows 路径长度问题通过使用编号回合目录解决；138 条完整物理记录及三次未完整落盘的尝试分别计费记录。其他方法本轮未训练，视频中的 MPPI 复用已有结果。没有待续进程。

2026-11-17 下一轮 1–3 项已完成，第 4 项未运行。身体、接触几何和成功判据保持不变；新转身／身体风险没有稳定改善，保留 v15。物理训练显式接受 `--heading-cue object_axis --align-start --deadline`，避免采样与复测配置不同；GRU 随机动作和递归状态可由同一物理 PPO 接口重放。一次 10 s、100 条实采动作的最大重放误差为 5.96×10⁻⁸。

[SEA run_case](../channel_competition/sea_nav_trial.py#L223) 新增显式 `align_start`，五方法统一传递物理起点对齐。SEA 保留原射线、定位接口、侧移与 CBF。八例无碰撞通过为 v15 5/8、GRU v2 0/8、动态 MPPI 8/8、DWA 2/8、SEA 6/8；SEA 五个无碰撞例越过未向它提供的虚拟地图边界，不能称为实际碰撞。接触、越界、倾斜与包络预警继续分列。

五方法四十条记录中八条为同配置旧 v15 记录复用，新增三十二回合；[完整成本与结果](../channel_competition/README.md#身体预测修复配对学习与五方法复测) 区分训练、复测、复用和渲染。新视频为共同时钟、97.12 s、2400×1080、25 fps；中文标签修正后只重新合成，物理轨迹没有重跑。到达和停稳不计分。

代理的单墙进度统计也改用公共 `obstacle_tail_clearances`：移除统计中遗留的额外 5 cm，并沿任务方向判断，避免任务已成功但墙通过计数仍为零。这个计数不进入奖励、终止或策略；固定探测确认主成功率／失败率不变，原始日志与修正诊断分开保存。

2026-11-16 起，当前及今后所有底座接口统一为 **足式 Go2**，唯一入口为 `common/go2`。旧 Go2-W 实现、标定与阶段成果已归档，索引见 [归档记录](../channel_competition/evidence/go2w_gain24_archive_01.json)。当前包不依赖归档目录，也不提供轮足默认或兼容运行入口。

导航网络直接决定机身前进／后退和转向，身体策略只执行速度请求；本目录不提供人工导航接管。独立 APF／DWA／MPPI 基线仍位于 `channel_competition/classical_navigation.py`，其预测模型也改用足式标定。功能网络、GRU 和人工基线共用因果跟踪；SEA-Nav 接入保留原生激光历史、侧移和 CBF。五者共享足式身体与避障评价，不能称为相同观测／动作接口。

2026-11-17 复杂场景修复新增显式 `object_axis` 航向配置：[bio_simulation.protocol](../channel_competition/bio_simulation.py#L23) 将已有 10 Hz、80 ms 延迟的对象检测身份与 `relative_yaw` 传入 [HeadingEstimator.update](go2/heading.py#L167)，采用 `geometry=False`、`mapping_walk=0`、`maximum_contexts=1`，关闭航迹校正。未知对象世界轴向从不确定的起始航向先验初始化；只使用相对角及其历史变化，不能据此认为获得了绝对航向真值。当前场景的对象只平移不旋转，解析朝向检测没有额外角噪声；真实轴向识别、旋转对象与角噪声鲁棒性尚未验证。XY 定位与对象运动跟踪保持原接口，不向网络提供未来日程。

`bio_experiment` 新增 `--heading-cue object_axis --align-start`，分别选择上述感觉配置及此前实现的预热后环境起点对齐。旧默认仍使用点地标与航迹校正、不开启起点对齐，模型元数据不会隐式更改它们。`navigate` 保留原 `sensor_replay`／`obstacle_replay` 格式，另记 `orientation_replay=[接收步,采集步,对象编号,相对朝向]`，逐回合声明 `heading_cue`、`use_course_heading`、`landmark_observations_used` 和感知假设。[simulation_video.py:98](go2/simulation_video.py#L98) 按实际观测配置决定是否绘制地标射线，轴向方案不再显示未使用的射线。

[MotionHeading.update](go2/motion_heading.py#L34) 另有可选 `turn_gate='excursion'`：以窗口内积分航向峰谷范围门控，容忍足式瞬时角速率峰值，同时拒绝大转弯后回正；历史默认仍为 `instantaneous`。保存感觉重放改善并没有转化为闭环成功，因此最终 v15 候选不使用这条航迹校正。新增两项门控测试与一项延迟未知轴向测试通过，原五项感知测试也通过。

修复后的完整控制器在原十二个复杂场景由 6/12 提高到 11/12，五静态三动态 2/6 → 6/6；旧六例保留测试为 4/6。十八例中仍有三次真实后腿接触，不是保守包络余量告警。感知与神经连接同时改变，不能把改善全归因于神经组织。完整修改、133 个物理回合成本、112.96 s 对照视频及限制见[修复复测报告](../channel_competition/README.md#复杂场景修复与原失败复测)。下文保留此前阶段记录。

2026-11-17 复杂场景诊断发现站立预热后物理 yaw 偏转约 11°，而导航仍从预热前先验开始。`Go2Base.prepare(..., align_after_warmup=True)` 新增显式环境复位：先同步 MuJoCo 派生姿态，再刚性对齐指定 XY／yaw，并用位置积分／差分运输自由关节速度，保留关节、身体相对速度和倾斜。默认关闭以保留历史行为；`bio_simulation.navigate` 从 `align_start_after_warmup` 协议读取开关，记录该标志及 `actual_initial_pose`。此过程发生在任务感觉采集之前，不给策略真实航向，也不在导航过程中修正身体位置。一项针对性状态保持测试通过。

冻结 v11 的六类复杂场景十二回合，原接口 5/12 无碰撞通过、其中一例越界；显式对齐组 6/12 无接触、越界或倾斜通过，五静态三动态仍仅 2/6。后续航向漂移没有被起点复位解决：两例保存感觉重放中，所有 120／41 个首事件前航迹校正窗口均违反单样本陀螺 0.22 rad/s 门限，校正零次；暂未修改航向滤波器。初版复位四个小试和全部失败均保留，详见[复杂场景结果与诊断](../channel_competition/README.md#五静态三动态与复杂场景诊断)。新录像是同一网络的四个不同场景，1920×1080、25 fps、88.44 s，保留失败和共同时间，不能当作四方法比较。

2026-11-17 新增直接足式物理 PPO：`channel_competition/physical_learning.py` 每轮冻结当前采样权重，用本底座新采集的因果感觉、神经状态、意图与动作学习；352 个训练回合的动作重放最大误差约 0.00000410。真值仅计算环境回报，不输入策略。`bio_simulation.navigate` 的 `stop_on_contact=True` 只供训练／参数搜索在实际接触后终止，默认评价仍保留完整失败记录；它不刹车或接管动作。对象保守包络预警不产生物理碰撞惩罚，地图与倾斜仍另列。身体策略和感知接口没有改动。

选定 v11 候选的四个原混合开发场景 4/4 无接触、越界或倾斜通过，扩展六场 3/6、纯静态两场 2/2；空场指令 0.893、实际 0.853 m/s。新增身体尺度感觉场位于导航网络内，只参与软方向竞争，不修改本底座接触几何或评价阈值。比较视频复用保存的关节／障碍状态，1280×1080、25 fps、29.16 s，保留共同仿真时间和失败过程。参见[本轮训练与限制](../channel_competition/README.md#生物组织保留与足式共同学习)。

2026-11-17 新增普通 GRU 神经对照，经同一 `BioNavigator` 检查点工厂和物理执行器接入本底座，不增加专用感知或动作后处理。配对测试的前进／后退／转向上限均为 0.9／0.25 m/s／1.1 rad/s。碰撞依据 1 kHz 接触记录，包络余量单列；相遇时刻变化仅由环境执行，不提供给策略。`comparison_video.py` 现支持二至五方法，共同时钟、1 倍速、完整失败结尾；五方法采用 2400×1080 三列两排，空余区域说明评价与接口差异。实验设置与限制见 [GRU 对照](../channel_competition/README.md#普通gru配对学习对照)。

SEA 录像声明 `command_columns=[forward,lateral,yaw]`；其他方法默认为 `[forward,yaw]`。运动换向统计与录像按列名读取转向，避免把侧移当成转向；不绘制 SEA 未使用的地标射线。SEA 导航 50 Hz，其余四方法 10 Hz，身体执行频率保持一致。五方法的新场景均为 5 个持续动态障碍＋2 道静态墙，到达与停稳不参与成功判定。

SEA 十帧输入是约 0.2 s 的控制历史，包含 10 Hz 射线重复值，不是一秒独立激光扫描。本地射线来自当前场景几何，没有额外测距噪声或检测延迟；主线对象检测含 0.025 m 位置噪声及 80 ms 延迟，再进行因果运动跟踪。SEA 没有对象速度／尺寸跟踪和虚拟地图边界输入。比较时须报告这些信息差异，不能仅凭同一物理场景称为同感知实验。参见[离线差距诊断](../channel_competition/README.md#与-sea-nav-差距的离线诊断)。

## 身体与数据边界

复用本地保留的 `rl_sar go2/robot_lab` 预训练策略、Go2 MJCF 和 Menagerie 网格。策略来源、许可证及资源位置见 [sources.json](go2/sources.json)；资源已完整放入 [vendor](go2/vendor)，无需历史归档或联网下载。外部身体预训练费用未知，本轮没有重新训练身体策略。

| 接口 | 足式 Go2 约定 |
| --- | --- |
| 身体观测 | 45 维：角速度、重力方向、三维速度请求、12 关节位置／速度、上一拍 12 动作 |
| 身体输出 | 12 路腿关节位置偏移；目标关节速度为零，无轮速动作 |
| 关节顺序 | FR、FL、RR、RL，每腿 hip、thigh、calf；按名称映射 MuJoCo 地址 |
| MuJoCo 状态 | 19 个 qpos、18 个 qvel、12 个执行器；四个足端碰撞体 |
| 执行频率 | 主方法导航 10 Hz（SEA 适配 50 Hz）→ 身体策略 50 Hz → PD 200 Hz → 物理 1 kHz |
| 初始化 | 1.5 s 固定站立 PD，再执行 2 s 零速度请求；不是起身训练 |
| 控制权限 | 网络请求原值送入身体策略，没有路线规划器、动作否决或终点接管 |
| 硬件 | 仅仿真，不调用 ROS／DDS 或实机接口 |

模型自带关节惯量、碰撞几何和执行器限幅保持原定义。足端摩擦与地面同时设置，避免足端较高接触优先级覆盖实验摩擦值。接触力、滑移、非足端着地、关节速度和力矩饱和仅作测量。仿真真值不进入导航决策；冻结身体策略按其训练接口读取本体状态。

原定位、地标航向估计、解析障碍检测与因果跟踪迁入同一足式包，噪声／延迟语义不变。定位使用延迟 XY，航向由陀螺与地标方位估计；不把真值航向、未来运动日程或接触评价送给导航网络。静态与动态物体共用带遮挡的检测接口。超过 1.2 s 未更新的跟踪会过期；这不代表确认障碍已消失。传感器仍是仿真工程模型，不代表实机视觉能力。

## 足式响应标定

[calibration.py](go2/calibration.py) 用冻结身体策略采集两个拟合曲线和一个不参与拟合的换向／转向序列。当前 [response.json](../channel_competition/models/response.json) 来自这三次足式空场运行：拟合 1,120 个 0.1 s 响应样本，覆盖前进请求 −0.25～0.9 m/s、转向请求 ±1.1 rad/s。没有复用轮足响应系数。

0.6 m/s 直行请求的两段末端实际前进速度约为 0.505／0.526 m/s；0.9 请求约为 0.840 m/s。小正／反向请求存在明显低速死区，零请求也可出现航向漂移。未参与拟合序列的递归预测 RMSE 为前进 0.0649 m/s、转向 0.1468 rad/s、侧向 0.0498 m/s；该低阶代理不包含完整步态相位，不能当作精确物理模型或导航能力证明。

默认训练、意图探测及人工基线统一经 [load_response](go2/response.py#L8) 读取足式标定。轮足标定会被拒绝；从物理回合拟合或提取训练起点也要求足式记录。响应探测与局部重拟合保留在 [response_probe.py](go2/response_probe.py)，同样检查数据平台。

```bash
python -m common.go2.calibration --output channel_competition/results/go2_response_new
python -m common.go2.response_probe --output channel_competition/results/go2_stop_check
```

第一条命令会用新空场测量更新默认足式标定；可用 `--calibration` 指定其他输出文件。

## 避障成功、接触与录像

固定课程的代理逐墙诊断沿赛道纵轴计算车尾净距。侧边重置或中途起步使用与完整课程相同的诊断轴，以便从首次通过数中扣除起步时已越过的墙。物理成功与代理终止仍由各自的障碍区通过条件判定。[代理逐墙统计](../channel_competition/spatial_training.py#L73)

2026-11-17 用户最新要求：到达完全不重要。`obstacle_region_cleared` 为 NumPy 物理和 Torch 代理提供共同判据：沿起点到目标方向，机器人尾部越过初始障碍区最远出口平面，且当前所有有效障碍同时位于尾后，区域通过即结束。旋转障碍用投影半尺寸计算；无障碍、起点已经越过区域、机器人原地等待物体移走均不计新的避障通过。该几何只描述“是否通过”，不把保守净空当作实际碰撞。终点仍提供行进方向；8 cm 标记进入、速度和停稳都只是历史诊断，不影响当前成功。真值不进入策略，也不修改动作。

实际碰撞依据每 1 ms 的接触记录。保守矩形包络的 5 cm 提示、地图越界和过度倾斜分别记录。原 0.47×0.32 m 半尺寸包络暂时保留：本轮空场采样的碰撞几何半尺寸最大约 0.418×0.307 m，落在该包络内；这只是所测步态范围，不是所有姿态的保证。离线审计使用足式实际碰撞几何，25 Hz 的采样距离不替代物理接触日志。

`collision_free_completed` 为通过前无实际接触；`safe_completed` 与 `physical_event_free_completed` 还排除通过前地图越界和过度倾斜。`obstacle_passage_s` 记录通过时刻，`arrival_s` 单独保留标记诊断。历史记录可离线重标：只在首次区域通过前判断成功，完整记录的接触旗标仍保留，新增 `collision_before_completion` 区分前后事件。包络预警不否决成功，`legacy_buffered_*` 仅供追溯。代理只在包络穿透／越界时失败，正间距不足 5 cm 仍有软代价；代理穿透不等同足式实际接触。“流畅”保留运动诊断，不新增成功阈值。

新回合声明 `platform=Go2` 并记录身体接口预算。录像、几何审计和视频合成会拒绝旧轮足记录，避免用 12 关节身体解释旧 16 关节配置；历史轮足录像请使用归档快照。视频只重放保存的关节状态，不再次运行控制，不绘制虚构规划路线。运行中与结束保持画面明确区分。

SEA-Nav 小规模接入复用同一 Go2 身体的三维命令接口，保留原生侧移；其激光观测与 50 Hz 上层策略不同于主线 10 Hz 对象跟踪输入，只作接口试验。主线及人工基线仍用相同二维前进／转向接口。详见[强基线接入](../channel_competition/README.md#动态预测mppi与强基线接入)。

## 实现索引

| 文件 | 入口与职责 |
| --- | --- |
| [base.py](go2/base.py) | `require_go2_record`：22 行；`scene_xml`：28 行；`Go2Base`：57 行；`observation`：100 行；`infer`：113 行；`pd`：124 行；`prepare`：133 行；`step`：156 行；`measure`：174 行；`audit`：222 行。45→12 身体接口、足端接触和仿真执行 |
| [response.py](go2/response.py) | `load_response`：8 行。统一足式标定入口及平台核对 |
| [calibration.py](go2/calibration.py) | `calibrate`：14 行；CLI：91 行。足式空场测量、响应拟合、未参与拟合序列及包络记录 |
| [response_probe.py](go2/response_probe.py) | `response_features`：12 行；`probe`：18 行；`fit_offset`：97 行；`fit_speed_response`：126 行；CLI：183 行。冻结身体的响应检查及局部重拟合 |
| [localization.py](go2/localization.py) | `Localization`：23 行；`update`：37 行；`sensor_reading`：64 行。延迟／噪声 XY 与速度 |
| [landmark_sensing.py](go2/landmark_sensing.py) | `LandmarkBearings`：13 行；`sample`：19 行；`BearingHistory`：40 行。仅身份／方位及采集时刻 |
| [heading.py](go2/heading.py) | `HeadingEstimator`：49 行；`update`：162 行；`correct_heading`：235 行；`snapshot`：256 行。航向、陀螺偏置与地标估计 |
| [motion_heading.py](go2/motion_heading.py) | `MotionHeading`：26 行；`update`：33 行。有限侧滑假设下的运动方向约束 |
| [dynamic_sensing.py](go2/dynamic_sensing.py) | `surface_visible`：21 行；`ObstacleDetections`：43 行；`ObstacleTracks`：72 行；`update`：92 行；`expire`：123 行。表面可见性和因果对象跟踪 |
| [world.py](go2/world.py) | `DynamicCourse`：7 行；`centers`：25 行；`object_centers`：46 行；`clearance`：57 行；`MovingWorld`：65 行；接触回调：79 行。环境专用运动日程与碰撞记录 |
| [geometry.py](go2/geometry.py) | `rectangle`：7 行；`footprint_boundary_clearance`：12 行；`polygon_clearance`：22 行。保守包络及独立几何评价 |
| [completion.py](go2/completion.py) | `obstacle_tail_clearances`：12 行；`obstacle_region_cleared`：38 行；`goal_reached`：53 行；`PointArrivalParameters`：60 行；`PointArrival`：65 行；`reached`：76 行；`update`：79 行。区域通过判据与历史标记诊断 |
| [clearance_audit.py](go2/clearance_audit.py) | `audit`：16 行；CLI：77 行。保存状态上的足式碰撞体距离 |
| [simulation_video.py](go2/simulation_video.py) | `line`: 18; `render`: 27; `main`: 176 |
| [comparison_video.py](go2/comparison_video.py) | `compose`: 17; `main`: 146 |

`tests/test_go2_platform.py` 核对外部策略的关节／观测维度、足端摩擦和轮足数据拒绝；迁移后的全部 81 项测试通过。接口修改同步三个 README，未来实验继续使用足式底座；硬件执行需另行明确授权。
