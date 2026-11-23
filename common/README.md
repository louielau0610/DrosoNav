# Go2 身体与 Go2-W 现场接口

## 足式 Go2 仿真

MuJoCo 以 1 kHz 积分，12 路腿关节 PD 以 200 Hz 更新，冻结机身策略以 50 Hz 跟随导航速度。地图、障碍运动日程和碰撞真值由环境用于生成观测和评价。训练来源、模型资源和许可随第三方机身资产保存。[身体适配](go2/base.py) · [感知关联](go2/detection_association.py) · [资源来源](go2/sources.json)

## Go2-W 感知和回线

2026-11-20 现场使用 Orin NX 和 MID-360。在 `ubuntu22_dev` 容器内，从 `/home/unitree/ww/go2w_local_lio_h8001U` 执行 `bash run_local.sh` 启动本地定位，依赖 Livox 驱动已运行。导航订阅 `/go2w_local/lidar` 和 `/go2w_local/odometry`。定位子帧虽名为 `base_link`，位姿对应雷达 IMU；现场需核对安装外参、场地原点和目标。静置采样 35 秒时，333 帧点云中有 332 帧及时配对，预热后的里程计延迟 P95 为 31.7 ms。[采集及配对](go2w_capture.py) · [标定参数示例](go2w_site.example.json)

现场按对象估计两对框边共同支持的速度。单障碍模式在整车越过首个静止障碍后更新路线参考，连续 0.30 秒满足横向误差 ≤0.10 m、航向误差 ≤12° 才结束试验。[逐框速度](../channel_competition/go2w_shadow.py#L25) · [回线判定](../channel_competition/go2w_route.py#L45)

## 打包和机载验收

单障碍回线阶段沿主路线保持一个车长的前视距离，参考点裁剪在场地范围内。车体经过原目标点纵向位置时，仍需依据横向偏差和航向判断回线是否完成。开发版已核对实测末位姿、其镜像以及四种旧静止点的目标信号，六例参考距离均至少 0.94 米。本次只做了离线检查。[回线实现](../channel_competition/go2w_route.py#L50) · [回归案例](../tests/test_go2w_mid360.py) · [六例离线回归数据](../channel_competition/evidence/v37_mechanism_01.json)

### 四障碍区域配置

场地配置中的 `goal_field_xy_m` 给出起点前方的路线方向及参考点纵向位置。`region_far_edge_m` 是障碍区远端沿该方向距起点的米数，应位于参考点之前。区域参考点跟随车体横向位置。当纵向余量不足一个车身转动半径时，程序前移参考点，并按当前航向下的车体尺寸限制它在场内的位置。整身越过远端时记录 `passed`，车体越界时记录 `outside_field`。[路线与车体投影](../channel_competition/go2w_route.py#L91)

在开发机回放含这些场地字段的感知文件，使用 `python -m channel_competition.go2w_shadow --input FRAMES.jsonl --output NEW_PROPOSALS.jsonl --profile field-v37-region`。现场流也可送入 `bash run_v37.sh infer NEW_PROPOSALS.jsonl field-v37-region`。四障碍记录的首次锁定框给出 4.65 米，后期宽框给出 5.15 米。现场配置应填写实测障碍区远端及场地边界，两种估计均只用于重建。区域模式的整车通过判定允许保留横向偏移。[感知与推理入口](../channel_competition/go2w_shadow.py) · [区域读出](../channel_competition/region_readout.py)

### 安装与验收

在开发机仓库根目录执行以下命令。安装器复用机上已有的 ARM Python 3.8 运行库，默认路径为 `~/go2w_static_v21_01/runtime`，也可用 `GO2W_RUNTIME` 指定。安装会在临时目录重放单障碍 209 次决策和两段四障碍记录的 9 次决策，验收通过后发布到 `~/go2w_v37_region_02`。目标目录已存在时安装器会退出。

```sh
python deployment/build.py --output dist/go2w-v37
python dist/go2w-v37/install.py go2-wired
```

机载目录中，`bash run_v37.sh verify` 可再次验收。已加载现场 ROS 环境时，`bash run_v37.sh shadow SITE.json NEW_PROPOSALS.jsonl [PROFILE]` 记录实时网络提议。实车运动由操作员另行启动 `drive`。执行端默认使用单障碍配置。区域试验需在推理端和执行端显式选用相同的 `field-v37-region`，整车通过后执行端发出停车请求。[机载命令](go2w_v37.sh) · [实车指令与停车](go2w_route_drive.py)
