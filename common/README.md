# Go2 身体与 Go2-W 现场接口

## 足式 Go2 仿真

MuJoCo 以 1 kHz 积分，12 路腿关节 PD 以 200 Hz 更新，冻结机身策略以 50 Hz 跟随导航速度。地图、障碍运动日程和碰撞真值由环境用于生成观测和评价。训练来源、模型资源和许可随第三方机身资产保存。[身体适配](go2/base.py) · [感知关联](go2/detection_association.py) · [资源来源](go2/sources.json)

## Go2-W 感知和回线

2026-11-20 现场使用 Orin NX 和 MID-360。在 `ubuntu22_dev` 容器内，从 `/home/unitree/ww/go2w_local_lio_h8001U` 执行 `bash run_local.sh` 启动本地定位，依赖 Livox 驱动已运行。导航订阅 `/go2w_local/lidar` 和 `/go2w_local/odometry`。定位子帧虽名为 `base_link`，位姿对应雷达 IMU；现场需核对安装外参、场地原点和目标。静置采样 35 秒时，333 帧点云中有 332 帧及时配对，预热后的里程计延迟 P95 为 31.7 ms。[采集及配对](go2w_capture.py) · [标定参数示例](go2w_site.example.json)

现场按对象估计两对框边共同支持的速度。单障碍模式在整车越过首个静止障碍后更新路线参考，连续 0.30 秒满足横向误差 ≤0.10 m、航向误差 ≤12° 才结束试验。[逐框速度](../channel_competition/go2w_shadow.py#L25) · [回线判定](../channel_competition/go2w_route.py#L45)

## 打包和机载验收

单障碍回线阶段沿主路线保持一个车长的前视距离，参考点裁剪在场地范围内。车体经过原目标点纵向位置时，继续依据横向偏差和航向判断回线是否完成。该现场接口作为只读基线保留。[回线实现](../channel_competition/go2w_route.py) · [离线回归案例](../tests/test_go2w_mid360.py)

### 四障碍区域配置

实机主线 `field-flynav-core` 的 `shifted_doorway` 场景由两个箱子的可见内缘确定门线。前视目标沿入门和出门路线生成，车身截面从门内通过且车尾清出箱区才记 `passed`。旧场界坐标只用于历史数据解释。冻结的 v37 区域回放使用原来的场界和区域终点。[箱门路线](../channel_competition/go2w_doorway.py) · [历史区域路线](../channel_competition/go2w_route.py)

在开发机回放含这些场地字段的感知文件，使用 `python -m channel_competition.go2w_shadow --input FRAMES.jsonl --output NEW_PROPOSALS.jsonl --profile field-v37-region`。现场流也可送入 `bash run_v37.sh infer NEW_PROPOSALS.jsonl field-v37-region`。四障碍记录的首次锁定框给出 4.65 米，后期宽框给出 5.15 米。现场配置应填写实测障碍区远端及场地边界，两种估计均只用于重建。区域模式的整车通过判定允许保留横向偏移。[感知与推理入口](../channel_competition/go2w_shadow.py) · [区域读出](../channel_competition/region_readout.py)

### 安装与验收

在开发机仓库根目录执行以下命令。安装器复用机上已有的 ARM Python 3.8 运行库，默认路径为 `~/go2w_static_v21_01/runtime`，也可用 `GO2W_RUNTIME` 指定。安装会在临时目录重放单障碍 209 次决策和两段四障碍记录的 9 次决策，验收通过后发布到 `~/go2w_v37_region_02`。目标目录已存在时安装器会退出。

```sh
python deployment/build.py --output dist/go2w-v37
python dist/go2w-v37/install.py go2-wired
```

机载目录中，`bash run_v37.sh verify` 可再次验收。已加载现场 ROS 环境时，`bash run_v37.sh shadow SITE.json NEW_PROPOSALS.jsonl [PROFILE]` 记录实时网络提议。实车运动由操作员另行启动 `drive`。执行端默认使用单障碍配置。区域试验需在推理端和执行端显式选用相同的 `field-v37-region`，整车通过后执行端发出停车请求。[机载命令](go2w_v37.sh) · [实车指令与停车](go2w_route_drive.py)

## PandarXT-16 与 FlyNavCore 现场接入

路线 C 的静止入口沿用 XT-16 预检的采样、KISS-ICP 和场地对齐。15 W 复测在策略预热后以深度 1 订阅，记录回调间扫描间隔及对齐前丢弃，对齐后第一帧起分流保存 capture 和 proposals。时延验收包含首拍、超时和断流。[构包](../workstation/go2w_pilot/build_bundle.py#L21) · [传感器入口](../workstation/go2w_pilot/xt16_odometry.py#L21) · [收帧与静态对齐](../workstation/go2w_pilot/xt16_static_capture.py#L59) · [全窗口统计](../workstation/go2w_pilot/summarize_soak.py#L21) · [操作手册](../workstation/go2w_pilot/README.md)

Phase 2 实测几何从第三个采集参数载入。每回合记录传感器原点对齐和场地来源。执行器要求独立的授权启动记录、测量场地和匹配的实时权重标头，记录实际发布时间、四轮及底盘反馈、接管来源和终止原因。[场地数据](../workstation/go2w_pilot/xt16_static_capture.py#L12) · [机载日志字段](go2w_route_drive.py#L45) · [操作手册](../workstation/go2w_pilot/README.md)

2026 年 11 月 25 日，新 Go2-W 的禾赛 PandarXT-16 管理地址为 `192.168.123.20`，点云目的地址为 Orin 的 `192.168.123.18:2368`。电脑接收测试已验证 568 字节的 16 线点云数据包，结束后回读确认目的地址为 Orin。[禾赛 XT-16 手册](https://www.hesaitech.com/wp-content/uploads/2025/08/PandarXT-16_User_Manual_X02-en-250810.pdf)

使用禾赛 ROS 2 驱动的 `/lidar_points` 和帧 `hesai_lidar`。驱动配置的 `use_timestamp_type: 1` 选择主机接收时间，采集端按 `hesai_pointcloud2` 读取 FLOAT64 秒级 `timestamp`，并与同一时钟下的机身里程计配对。这台机器的里程计话题、参考帧、雷达外参及场地几何需从本机 ROS 和现场测量获得。部署目录中的 `site.xt16.example.json` 保留这些待测字段。[禾赛 ROS 驱动](https://github.com/HesaiTechnology/HesaiLidar_ROS_2.0) · [点云解码](go2w_mid360.py#L140) · [采集入口](go2w_capture.py#L131)

先对已填写话题和帧名称的场地文件运行 `python3 -m common.go2w_capture --site SITE.json --check-inputs`。再补齐外参和场地字段，用 `--check-site` 校验，并用 `--output FRAMES.jsonl` 静态采集。推理环境执行 `python -m channel_competition.go2w_shadow --profile field-flynav-core --checkpoint channel_competition/models/flynav_core/flynav_core_s101.pt --runtime flynav_core_s101.onnx --input FRAMES.jsonl --output PROPOSALS.jsonl`。有区域远端的场地配置在整车越过该线后报告 `passed`，单障碍模式报告 `rejoined`。实时运动需要单独授权并由实机端显式选用 `--profile field-flynav-core`。指令发布器逐拍映射原始有符号纵向速度和转向角速度。[执行入口](go2w_route_drive.py#L10)

这台 Orin 预装的是 Foxy 的 `hesai_lidar` 驱动，话题和帧分别为 `/rslidar_points`、`rslidar`。使用机载 `hesai.foxy.yaml` 的 `publish_type: points` 和 `timestamp_type: realtime`，独立静态检查收到 60 帧/6 秒。Foxy 采集使用系统 Python 3.8，FlyNavCore 独立使用 Python 3.9 的 PyTorch 2.5.1。ARM 上用定稿权重完成 209 次回放决策；本机 ONNX Runtime 1.19.2 执行该图时触发断言，现场配置使用 PyTorch。原厂定位尚无有效里程计输出，`site.xt16.pending.json` 的关键测量字段待填。

### XT-16 静态定位验收

原装 LIO-SAM 在这台设备上报 `LidarCheckOut Failed`。独立定位使用 KISS-ICP 1.3.0，把 XT-16 扫描末端的位姿发布为 `/go2w_xt16/odometry`，子帧为 `rslidar`。静态采集对定位和分框分别按每三个点保留一个，并保留分框输入的扫描时间两端。点云和定位运行在域 37，通过 Fast DDS 共享内存传输。底盘接口使用原域 0，FlyNavCore 通过机载文件读取采集结果。[KISS-ICP](https://github.com/PRBonn/kiss-icp) · [Fast DDS 共享内存](https://fast-dds.docs.eprosima.com/en/2.x/fastdds/transport/shared_memory/shared_memory.html)

2026 年 11 月 25 日的两次机载静态联调分别持续 25 秒和 35 秒，产生 244 条和 344 条提议，端到端 P95 为 216 和 217 毫秒。每次仅首个冷启动输出超过 300 毫秒，稳态输出最大延迟分别为 283 和 281 毫秒。35 秒内定位约 10 Hz，静止峰值位移 2.13 毫米。当前诊断场地使用名义外参和虚拟边界。新机的现场边界、外参和运动中定位精度仍需实测。数据与脚本保存在本地 `runs/go2w_xt16_preflight/`，机载运行目录包含传感器启动环境 `xt16_sensor_env.sh`。
