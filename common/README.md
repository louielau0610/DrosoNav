# 神经避障的感知、仿真与评价基础

本目录只保留当前双群体导航需要的 Go2-W 实现。导航决策全部来自 [BioNavigator](../channel_competition/bio_navigation.py)；本目录不包含人工路线规划、目标跟踪、公共避障控制、PI 导航反馈或人工终点接管。

## 模块与边界

| 文件 | 入口与职责 |
| --- | --- |
| [experiment.py](experiment.py) | `save_json`：5 行。禁止非有限值的实验 JSON 序列化 |
| [base.py](go2w/base.py) | `scene_xml`：21 行；`Go2WBase`：50 行；`prepare`：132 行；`step`：154 行；`measure`：172 行；`audit`：220 行。冻结身体策略、关节执行和独立真值测量 |
| [localization.py](go2w/localization.py) | `wrap`：9 行；`SensorConfig`：14 行；`Localization`：23 行；`update`：37 行；`sensor_reading`：64 行。带延迟和噪声的声明式仿真定位 |
| [landmark_sensing.py](go2w/landmark_sensing.py) | `LandmarkBearings`：13 行；`sample`：19 行；`BearingHistory`：40 行；`update`：54 行。仅输出地标身份和相对方位，并按采集时间运输 |
| [heading.py](go2w/heading.py) | `AnchorAssociation`：12 行；`HeadingParameters`：30 行；`HeadingEstimator`：49 行；`update`：162 行；`correct_heading`：235 行；`snapshot`：256 行；`budget`：265 行。普通航向、陀螺偏置、地标方位／逆深度联合估计 |
| [motion_heading.py](go2w/motion_heading.py) | `CourseParameters`：14 行；`MotionHeading`：26 行；`update`：33 行；`budget`：77 行。用过去位置／命令形成有限侧滑假设下的航向约束 |
| [dynamic_sensing.py](go2w/dynamic_sensing.py) | `intersects`：7 行；`ObstacleDetections`：21 行；`sample`：27 行；`ObstacleTracks`：48 行；`predict`：60 行；`update`：67 行；`budget`：96 行。延迟相对检测与因果位置／速度／加速度跟踪 |
| [geometry.py](go2w/geometry.py) | `rectangle`：7 行；`polygon_clearance`：12 行。0.47×0.32 m 半尺寸足迹与矩形距离／穿透评价 |
| [world.py](go2w/world.py) | `DynamicCourse`：7 行；`centers`：18 行；`visible`：32 行；`clearance`：39 行；`MovingWorld`：48 行；接触回调：62 行。环境专用的障碍日程、遮挡和真实接触 |
| [completion.py](go2w/completion.py) | `PointArrivalParameters`：8 行；`PointArrival`：14 行；`reached`：25 行；`update`：29 行；`parameters`：38 行。位置与平移零速的一次到达 |
| [simulation_video.py](go2w/simulation_video.py) | `line`：16 行；`render`：25 行；CLI：114 行。离线重放完整关节状态，绘制独立评价信息 |

## 感知与身体执行

定位假设为 25 Hz 位置包、40 ms 延迟，速度来自带噪声的位置差分和滤波；定位不是实机定位系统验收。虽然仿真传感器接口构造位姿包，当前航向估计只取其 XY；航向来自陀螺和带身份地标方位，不使用定位包附带的绝对航向。

地标世界坐标、可见性和障碍未来日程仅在环境侧。障碍检测为解析几何遮挡，非真实视觉模型；跟踪只用采集时刻保存的估计位姿转换相对观测。当前神经网络保留最后跟踪状态及年龄，未增加公共占据预测、轨迹可行性集合或碰撞否决。普通感知滤波不能被描述为生物决策创新。

执行链为神经机身速度 → 冻结 Go2-W 身体策略 → 12 路腿位置／4 路轮速目标 → 电机 PD → MuJoCo。策略 50 Hz、PD 200 Hz、物理 1 kHz。准备阶段站立和最初等待位置观测属于仿真初始化，随后所有导航速度／转向原值来自神经网络。没有实际硬件接口调用。

模型、策略、配置和来源保存在 [vendor](go2w/vendor) 与 [sources.json](go2w/sources.json)，沿用既有底层资源及许可说明。本次未改变身体策略，外部预训练费用未知。旧纯腿式 Go2、S/P 及旧动作适配工程已退出源码和安装包。

## 到达与评价

`PointArrival` 只接受位置、世界 XY 速度和目标，不再有朝向、置信度、终点阶段或停稳时长参数。判定为位置误差 < 0.05 m 且平移速度 < 0.04 m/s；观测速度沿用 0.12 s 滤波。真实一次到达与观测宣布完成独立记录，后者触发结束，不向运动接口写入零指令。

接触回调在每个 1 ms 物理步记录实体接触；足迹净空与倾斜另外评价。到达真值、接触事件和录像叠字不反馈到神经决策。日志的控制输入时刻为 `time`，其对应真实状态采于该拍执行后，即 `time + 0.02 s`；录像使用明确的 `video_time`。

录像只显示神经动作、实际状态及位置／速度到达条件，不绘制虚构规划路线或终点朝向箭头。结束后追加 1 s 静帧；标题区分首次真实到达与观测结束。

本次整理后的 8 项主线测试及两例物理回归见 [网络 README](../channel_competition/README.md)。维护时同步本表的实际入口行号；当前研究现状和训练决策统一写在网络 README。
