# 神经避障的感知、仿真与评价基础

本目录提供 H/P 参考、空间候选与新果蝇组合网络共用的 Go2-W 实现。导航决策全部来自 [BioNavigator](../channel_competition/bio_navigation.py) 所加载的学习网络；本目录不包含人工路线规划、目标跟踪、公共避障控制、PI 导航反馈或人工终点接管。新增候选复用相同身体、因果感知、到达观察器和安全评价。

`fly_circuit_v2` 的目标比较、运动证据、神经减速和瞬态／持续转向，以及 v3 的持续意图，均位于 `channel_competition/fly_navigation.py`。矩形表面上的几何角速度／角宽由导航编码器重算，只使用既有跟踪、边界和自身速度，没有新增传感真值。该近似未建模物体旋转和自身横移，也不是真实光流或 MID360 检测器；共同底座仍无实机控制调用。v3 经 `bio_navigation.py:249` 的检查点工厂及 `BioNavigator.command:305` 接入原 10 Hz／50 Hz 执行链，物理执行保留确定性意图状态，不使用训练探索噪声。身体策略、到达阈值和安全评价未改；本轮三个六例物理批次均为 0/6 安全完成，不能由意图持续性推断底座执行安全。

## 模块与边界

| 文件 | 入口与职责 |
| --- | --- |
| [experiment.py](experiment.py) | `save_json`：5 行。禁止非有限值的实验 JSON 序列化 |
| [base.py](go2w/base.py) | `scene_xml`：21 行；`Go2WBase`：50 行；`prepare`：132 行；`step`：155 行；`measure`：173 行；`audit`：221 行。冻结身体策略、声明初始位姿、关节执行和独立真值测量 |
| [localization.py](go2w/localization.py) | `wrap`：9 行；`SensorConfig`：14 行；`Localization`：23 行；`update`：37 行；`sensor_reading`：64 行。带延迟和噪声的声明式仿真定位 |
| [landmark_sensing.py](go2w/landmark_sensing.py) | `LandmarkBearings`：13 行；`sample`：19 行；`BearingHistory`：40 行；`update`：54 行。仅输出地标身份和相对方位，并按采集时间运输 |
| [heading.py](go2w/heading.py) | `AnchorAssociation`：12 行；`HeadingParameters`：30 行；`HeadingEstimator`：49 行；`update`：162 行；`correct_heading`：235 行；`snapshot`：256 行；`budget`：265 行。普通航向、陀螺偏置、地标方位／逆深度联合估计 |
| [motion_heading.py](go2w/motion_heading.py) | `CourseParameters`：14 行；`MotionHeading`：26 行；`update`：33 行；`budget`：77 行。用过去位置／命令形成有限侧滑假设下的航向约束 |
| [dynamic_sensing.py](go2w/dynamic_sensing.py) | `intersects`：7 行；`surface_visible`：21 行；`ObstacleDetections`：43 行；`sample`：49 行；`ObstacleTracks`：72 行；`predict`：85 行；`update`：92 行；`expire`：123 行；`budget`：131 行。矩形表面采样可见性、统一延迟检测、因果跟踪与失联过期 |
| [geometry.py](go2w/geometry.py) | `rectangle`：7 行；`polygon_clearance`：12 行。0.47×0.32 m 半尺寸足迹与矩形距离／穿透评价 |
| [world.py](go2w/world.py) | `DynamicCourse`：7 行；`centers`：25 行；`object_centers`：46 行；`visible`：50 行；`clearance`：57 行；`MovingWorld`：66 行；`place`：77 行；接触回调：80 行。多对象场景、环境专用运动日程、遮挡和真实接触 |
| [completion.py](go2w/completion.py) | `PointArrivalParameters`：8 行；`PointArrival`：14 行；`reached`：25 行；`update`：29 行；`parameters`：38 行。位置与平移零速的一次到达 |
| [simulation_video.py](go2w/simulation_video.py) | `line`：16 行；`render`：25 行；CLI：118 行。离线重放完整关节状态，绘制独立评价信息与场地边界 |

## 感知与身体执行

定位假设为 25 Hz 位置包、40 ms 延迟，速度来自带噪声的位置差分和滤波；定位不是实机定位系统验收。虽然仿真传感器接口构造位姿包，当前航向估计只取其 XY；航向来自陀螺和带身份地标方位，不使用定位包附带的绝对航向。

地标世界坐标、可见性和障碍未来日程仅在环境侧。静态和动态障碍均通过同一解析几何遮挡、噪声及延迟检测接口，不是真实视觉模型；跟踪只用采集时刻保存的估计位姿转换相对观测。神经网络读取最后跟踪状态及年龄；超过 1.2 s 未获得新观测的跟踪释放缓存槽位，重新出现后重新初始化。这表示观测过期，不表示确认对象已经消失。没有增加公共占据预测、轨迹可行性集合或碰撞否决。普通感知滤波不能被描述为生物决策创新。

检测现在保留矩形半尺寸和相对方向。方向由采集时保存的估计航向转回跟踪坐标，不能直接把环境绝对方向传入导航；当前位置变换仍沿用原来的因果接口。当前解析传感器没有额外添加尺寸噪声，这不是实机形状检测能力。形状进入神经对象编码，完整控制输入记录在神经轨迹中；碰撞和足迹净空仍由独立评价计算。

v5 神经候选在导航编码器内由这些跟踪尺寸／方向生成机器人坐标下的四个角点，再交给可学习编码器；公共感知接口没有新增真值、通路或动作建议。注意力查询范数和可学习增益随神经日志记录，控制指令仍原值传递。

长墙诊断发现中心射线或中心距离会漏掉近处可见表面，现改为检查四角及各面最近投影点，共八个表面采样点。任一点在 5 m 内且未被其他对象遮挡，即生成同样时延／噪声的对象包。它是有限采样的解析可见性近似，不是完整视觉重建；包仍报告带噪声中心和精确半尺寸。网络编码同时取消米制几何尺寸的通用 ±4 截断，避免把 6 m 半长的墙错误缩短。

开发场景可显式给出 `start`、`goal`、`limits` 和 `objects`。对象含名称、中心与矩形半尺寸；当前场景使用轴对齐几何。带 `motion` 的对象为可碰撞运动体，环境按 `times`／`offsets` 插值，可选择周期重复；其余对象为静态几何。运动日程仅供仿真使用。没有对象时可执行基础目标跟踪诊断。`prepare` 按声明的初始位姿站立，航向估计以声明初始角作为先验，仍由传感器估计后续状态。

执行链为神经机身速度 → 冻结 Go2-W 身体策略 → 12 路腿位置／4 路轮速目标 → 电机 PD → MuJoCo。策略 50 Hz、PD 200 Hz、物理 1 kHz。准备阶段站立和最初等待位置观测属于仿真初始化，随后所有导航速度／转向原值来自神经网络。没有实际硬件接口调用。

模型、策略、配置和来源保存在 [vendor](go2w/vendor) 与 [sources.json](go2w/sources.json)，沿用既有底层资源及许可说明。本次未改变身体策略，外部预训练费用未知。旧纯腿式 Go2、S/P 及旧动作适配工程已退出源码和安装包。

## 到达与评价

`PointArrival` 只接受位置、世界 XY 速度和目标，不再有朝向、置信度、终点阶段或停稳时长参数。判定为位置误差 < 0.05 m 且平移速度 < 0.04 m/s；观测速度沿用 0.12 s 滤波。真实一次到达与观测宣布完成独立记录，后者触发结束，不向运动接口写入零指令。

接触回调在每个 1 ms 物理步记录实体接触；足迹净空与倾斜另外评价。到达真值、接触事件和录像叠字不反馈到神经决策。日志的控制输入时刻为 `time`，其对应真实状态采于该拍执行后，即 `time + 0.02 s`；录像使用明确的 `video_time`。新记录通过 `object_names` 对齐全部静态／动态对象的 `object_centers`、`track_centers`、`track_age` 与检测日志身份索引；`actor_centers` 仍只表示运动体。网络轨迹同时记录所选观测槽身份，用于离线诊断。

录像显示神经动作、实际状态及位置／速度到达条件，地面蓝框表示评价所用的场地范围，帮助识别从障碍外端越界绕行。蓝框不创建实体墙，也不参与神经决策；不绘制虚构规划路线或终点朝向箭头。结束后追加 1 s 静帧；标题区分首次真实到达与观测结束。

此前整理回归、能力探索及后续算法改进见 [网络 README](../channel_competition/README.md)。测试覆盖神经权限与梯度、对象顺序／新增对象响应、代理到达与安全失败、薄墙／长墙几何、感知时序、场景和点到达；反传窗口测试核对前向状态没有重置。维护时同步本表的实际入口行号；研究现状和训练决策统一写在网络 README。
