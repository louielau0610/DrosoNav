# 共享实现

三个方向共用身体、感觉、执行和任务组件，参数只在所属代码定义一次。研究职责、结果和计划集中在各方向 README。

## Go2-W

| 文件 | 职责 |
| --- | --- |
| [base.py](go2w/base.py) | `Go2WBase`、`scene_xml`：策略、PD、物理场景 |
| [navigation.py](go2w/navigation.py) | `Localization`、路径/终点跟踪器、公共反馈 |
| [sensory_interface.py](go2w/sensory_interface.py) | `Proprioception`、因果历史与特征 |
| [target_adapter.py](go2w/target_adapter.py) | `BoundedTargetAdapter`：腿/轮目标增量与变化率限制 |
| [geometry.py](go2w/geometry.py) | 轮顺序及机身/轮通道工程投影 |
| [coordination_task.py](go2w/coordination_task.py) | `route`、`Workspace`、`WorldEvents`：连续参考、实体边界与评价专用扰动；旧网格已移除 |
| [smoke.py](go2w/smoke.py) | 资源加载与短时物理检查 |

链路为机身命令 → 策略 → 12 腿位置/4 轮速目标 → 有界适配 → PD → 物理。策略 50 Hz、PD 200 Hz、物理 1000 Hz；默认腿增量 ±0.04 rad、轮增量 ±3 rad/s。实际新动作权限需验证，策略历史保留原始动作。

局部感觉来自有显式延迟/噪声的编码器、IMU 和过去目标。定位代表外部定位系统假设；世界真值和未来事件仅供评价与事件施加。

[sources.json](go2w/sources.json) 与 `vendor` 保存已有 [rl_sar](https://github.com/fan-ziqi/rl_sar) / [rl_sar_zoo](https://github.com/fan-ziqi/rl_sar_zoo) 资源来源、许可证和适配参考。外部策略既有训练成本未知，本次未训练；参数默认值可优化。

## S/P 组件

[policy.py](sp/policy.py) 定义 `InterfacePolicy`；[control.py](sp/control.py) 定义 `Go2Plant`、IK、公共支撑和 `ReferencePolicy`。主要权限是足端前后步幅/偏置；步频、抬脚和相位由公共步态提供，PD 使用正确的 `dqref-dq`。

它仍是独立 Go2 仿真组件，尚未整合进 Go2-W。旧训练检查点已移除，随机初始化不能冒称已训练策略。旧观察和支撑包含仿真接触、姿态及动力学信息，不能冒充实机感觉。模型来源和许可证见 [provenance.json](sp/assets/provenance.json) 与 `assets/LICENSE`。

安装与测试见[项目入口](../README.md)。新日志进入所属方向 `results/`，不在共享目录堆积批次或源码快照。
