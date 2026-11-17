# 足式 Go2 的感知、仿真与评价底座

2026-11-16 起，当前及今后所有底座接口统一为 **足式 Go2**，唯一入口为 `common/go2`。旧 Go2-W 实现、标定与阶段成果已归档，索引见 [归档记录](../channel_competition/evidence/go2w_gain24_archive_01.json)。当前包不依赖归档目录，也不提供轮足默认或兼容运行入口。

导航网络直接决定机身前进／后退和转向，身体策略只执行速度请求；本目录不提供人工导航接管。独立 APF／DWA／MPPI 基线仍位于 `channel_competition/classical_navigation.py`，其预测模型也改用足式标定。所有方法共用因果感知、身体执行、到达定义和评价。

2026-11-17 新增普通 GRU 神经对照，经同一 `BioNavigator` 检查点工厂和物理执行器接入本底座，不增加专用感知或动作后处理。配对测试的前进／后退／转向上限均为 0.9／0.25 m/s／1.1 rad/s。碰撞依据 1 kHz 接触记录，包络余量单列；相遇时刻变化仅由环境执行，不提供给策略。`comparison_video.py` 现支持二／三／四方法，共同时钟、1 倍速、完整失败结尾。实验设置与限制见 [GRU 对照](../channel_competition/README.md#普通gru配对学习对照)。

## 身体与数据边界

复用本地保留的 `rl_sar go2/robot_lab` 预训练策略、Go2 MJCF 和 Menagerie 网格。策略来源、许可证及资源位置见 [sources.json](go2/sources.json)；资源已完整放入 [vendor](go2/vendor)，无需历史归档或联网下载。外部身体预训练费用未知，本轮没有重新训练身体策略。

| 接口 | 足式 Go2 约定 |
| --- | --- |
| 身体观测 | 45 维：角速度、重力方向、三维速度请求、12 关节位置／速度、上一拍 12 动作 |
| 身体输出 | 12 路腿关节位置偏移；目标关节速度为零，无轮速动作 |
| 关节顺序 | FR、FL、RR、RL，每腿 hip、thigh、calf；按名称映射 MuJoCo 地址 |
| MuJoCo 状态 | 19 个 qpos、18 个 qvel、12 个执行器；四个足端碰撞体 |
| 执行频率 | 导航 10 Hz → 身体策略 50 Hz → PD 200 Hz → 物理 1 kHz |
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

## 到达、接触与录像

2026-11-17 起，到达条件改为真实机器人中心进入终点标记范围，满足一次即可，不要求速度、朝向或持续停稳。当前采用现有十字半长对应的 0.08 m 半径；绿色圆准确显示判定范围。环境依据真实位置结束回合，观测到达另记，不因估计误差提前截断；评价真值不进入导航输入，也不改变网络动作。`goal_reached` 供 NumPy 物理评价和 Torch 训练共用。速度滤波仅保留诊断用途。

实际碰撞依据每 1 ms 的接触记录。保守矩形包络的 5 cm 提示、地图越界和过度倾斜分别记录。原 0.47×0.32 m 半尺寸包络暂时保留：本轮空场采样的碰撞几何半尺寸最大约 0.418×0.307 m，落在该包络内；这只是所测步态范围，不是所有姿态的保证。离线审计使用足式实际碰撞几何，25 Hz 的采样距离不替代物理接触日志。

新记录的 `safe_completed` 与 `physical_event_free_completed` 均排除实际接触、地图越界和过度倾斜；包络预警不否决成功。旧严格口径另存 `legacy_buffered_safe_completed`。代理训练只在包络间距 <0 时终止，正间距不足 5 cm 仍有软代价；它仍是几何近似，负包络间距也不能证明实际腿部接触。“流畅”沿用运动诊断，不另设未经约定的成功门槛。历史视频按各自保存的到达参数显示，不能自动改写为新成绩。

新回合声明 `platform=Go2` 并记录身体接口预算。录像、几何审计和视频合成会拒绝旧轮足记录，避免用 12 关节身体解释旧 16 关节配置；历史轮足录像请使用归档快照。视频只重放保存的关节状态，不再次运行控制，不绘制虚构规划路线。运行中与结束保持画面明确区分。

足式迁移的旧规则下，两例三动态加五静态均通过全部障碍、终点未完成。此次新规则复跑正向例，77.78 s 无接触／越界／过度倾斜完成；镜像旧记录最接近 0.1129 m，仍未进入 8 cm 范围，没有据此改判成功。详见[本次修复](../channel_competition/README.md#终点标记到达与代理余量修复)和[历史迁移记录](../channel_competition/README.md#足式go2迁移与轮足阶段归档)。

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
| [completion.py](go2/completion.py) | `goal_reached`：10 行；`PointArrivalParameters`：17 行；`PointArrival`：22 行；`reached`：33 行；`update`：36 行 |
| [clearance_audit.py](go2/clearance_audit.py) | `audit`：16 行；CLI：77 行。保存状态上的足式碰撞体距离 |
| [simulation_video.py](go2/simulation_video.py) | `render`：27 行；`main`：163 行 |
| [comparison_video.py](go2/comparison_video.py) | `compose`：17 行；CLI：124 行。二／三／四项足式记录，共同时钟、1 倍速合成；支持标题、副标题与页脚 |

`tests/test_go2_platform.py` 核对外部策略的关节／观测维度、足端摩擦和轮足数据拒绝；迁移后的全部 81 项测试通过。接口修改同步三个 README，未来实验继续使用足式底座；硬件执行需另行明确授权。
