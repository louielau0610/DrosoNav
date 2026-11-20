# Go2 身体与 Go2-W 现场接口

## 足式 Go2 仿真

MuJoCo 以 1 kHz 积分，12 路腿关节 PD 以 200 Hz 更新，冻结机身策略以 50 Hz 跟随导航速度。地图、障碍运动日程和碰撞真值由环境用于生成观测和评价。训练来源、模型资源和许可随第三方机身资产保存。[身体适配](go2/base.py) · [感知关联](go2/detection_association.py) · [资源来源](go2/sources.json)

## Go2-W 感知和回线

2026-11-20 现场使用 Orin NX 和 MID-360。在 `ubuntu22_dev` 容器内，从 `/home/unitree/ww/go2w_local_lio_h8001U` 执行 `bash run_local.sh` 启动本地定位，依赖 Livox 驱动已运行。导航订阅 `/go2w_local/lidar` 和 `/go2w_local/odometry`。定位子帧虽名为 `base_link`，位姿对应雷达 IMU；现场需核对安装外参、场地原点和目标。静置采样 35 秒时，333 帧点云中有 332 帧及时配对，预热后的里程计延迟 P95 为 31.7 ms。[采集及配对](go2w_capture.py) · [标定参数示例](go2w_site.example.json)

现场按对象估计两对框边共同支持的速度。车身整身越过首个静止障碍后，更新路线参考；连续 0.30 秒满足横向误差 ≤0.10 m、航向误差 ≤12°，才结束试验。首次记录的三颗意图种子及镜像共有六个运动学分支达到该标准。实际车身响应和接触仍需现场测量。[逐框速度](../channel_competition/go2w_shadow.py#L23) · [回线判定](../channel_competition/go2w_route.py#L30)

## 打包和机载验收

在开发机仓库根目录执行以下命令。安装器复用机上已有的 ARM Python 3.8 运行库，默认路径为 `~/go2w_static_v21_01/runtime`，也可用 `GO2W_RUNTIME` 指定。安装会在临时目录重放 209 次决策，验收通过后发布到 `~/go2w_v37_route_01`。目标目录已存在时安装器会退出。

```sh
python deployment/build.py --output dist/go2w-v37
python dist/go2w-v37/install.py go2-wired
```

机载目录中，`bash run_v37.sh verify` 可再次验收。已加载现场 ROS 环境时，`bash run_v37.sh shadow SITE.json NEW_PROPOSALS.jsonl` 记录实时网络提议。感知在单独容器运行时，可将采集帧流送到宿主机 `bash run_v37.sh infer NEW_PROPOSALS.jsonl`。实车运动由操作员另行启动 `drive` 入口。[机载命令](go2w_v37.sh) · [实车指令与停车](go2w_route_drive.py#L10)
