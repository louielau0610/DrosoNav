# hΔK/PFG 启发的双群体直接避障

本目录是项目唯一导航主线。H/P 群体状态直接驱动机身速度和转向，拥有完整动作权限；训练、实验与评价不再依赖旧公共规划器或旧实验框架。

## 网络原理与权限

设计参考 [Lanz 等的 hΔK/PFG 分裂吸引子研究](https://www.nature.com/articles/s41586-026-11144-9)。这里采用双群体递归、不同突触时间尺度、共享抑制及可训练抑制门的计算结构。32 列感觉编码、运动读出、机器人训练目标和参数范围是工程扩展，不是 MaleCNS 实测权重或已证实的果蝇动态避障回路。

P 接收当前感觉驱动，P→H 慢递归与 H→P 快反馈共同维持／更新状态。共享抑制参与竞争，可训练抑制输入控制 H 的写入与释放。运动读出只读取 H/P 活动，无感觉直接绕过双群体到动作的支路。连续性来自神经状态和运动细胞时间常数，没有独立人工防摆动器。

输入为当前估计位姿、测得速度、目标、地图边界、障碍跟踪状态及其年龄／不确定度、上一条神经指令。适配器仅得到目标和边界，不得到仿真对象、障碍未来日程、场景编号或真值。对象排序和缩放只是感觉编码，不产生路线、碰撞评分或动作屏蔽。

当前网络含 **14,016 个可训练参数、197 个动态标量、1,024 个固定环形核标量**。神经更新周期 0.1 s，身体执行周期 0.02 s；两次更新之间原值保持神经输出。运动细胞范围为前进 0.75 m/s、后退 0.25 m/s、转向 ±1.1 rad/s。

```mermaid
flowchart LR
    S[因果感觉与目标] --> E[可训练编码]
    E --> P[P 群体]
    E --> G[抑制门]
    P -->|慢递归| H[H 群体]
    H -->|快反馈| P
    H --> G
    P --> G
    G --> H
    H --> I[共享抑制]
    P --> I
    I --> H
    I --> P
    H --> M[神经运动细胞]
    P --> M
    M --> B[冻结身体策略与电机执行]
```

## 实现索引

| 文件 | 入口与职责 |
| --- | --- |
| [bio_navigation.py](bio_navigation.py) | `BioParameters`：17 行；`encode_observation`：41 行；`SplitNavigationNetwork`：67 行；`step`：102 行；`BioNavigator`：151 行；`observation`：169 行；`command`：183 行。编码、双群体动力学、神经读出与原值转交 |
| [bio_training.py](bio_training.py) | `sample_world`：21 行；`moving_objects`：62 行；`clearance`：70 行；`rollout`：87 行；`fit_response`：156 行；`train`：184 行；CLI：237 行。合成代理训练、开发响应拟合与记录 |
| [bio_simulation.py](bio_simulation.py) | `protocol`：22 行；`navigate`：31 行。唯一物理运行链，隔离感觉、神经控制和真值评价 |
| [bio_experiment.py](bio_experiment.py) | `cases`：17 行；`snapshot`：33 行；`execute`：43 行；CLI：83 行。先保存协议、源码与权重，再并行执行完整回合 |
| [evaluation.py](evaluation.py) | `episode_metrics`：6 行；`motion_metrics`：28 行。到达、安全、效率及低位移转向诊断 |

`BioNavigator` 已移除旧规划器兼容壳：没有 tracker、steering、人工终点状态、候选集合、假轨迹或 PI 积分。动作标签仅供日志使用，不反馈到神经状态。每个回合保存 H/P、抑制、释放门、原始读出及实际指令，并核对送入底层的指令与网络输出逐值相同。

## 权重与训练

[models/navigation.pt](models/navigation.pt) 是前轮最终 480 次更新的固定网络，整理时原样复制，未重新训练。[metadata.json](models/metadata.json) 记录来源、参数和成本；该模型训练时使用过旧精确姿态目标，不能将它称为已按新标准重新训练。

当前训练代码只保留位置与平移制动目标，删除旧终点朝向／角速度目标和精确姿态运行选项。损失还包含目标进展、碰撞／边界、峰值风险和指令变化；不以公共规划器输出为教师。训练环境是可微运动近似，未来障碍状态只用于环境演化和损失，不能成为网络输入。代理训练仍使用固定时域，代理终态通过率不等同于完整 MuJoCo 回合的到达率。

默认读取随仓库发布的 [response.json](models/response.json)，来自已经完成的开发数据离线响应拟合，不依赖旧目录继续运行：

```bash
python -m channel_competition.bio_training --output channel_competition/results/train_01 --epochs 480 --batch 64
python -m channel_competition.bio_experiment --output channel_competition/results/evaluate_01 --checkpoint channel_competition/results/train_01/controller.pt
```

`--resume` 可从指定神经权重继续训练；`--response-calibration` 可指定响应 JSON，或用 `--calibration-development` 从完整开发回合重新拟合，二者互斥。禁止用独立验证数据拟合。环境响应与感知误差的近似仍有限，当前编码没有固定停车挡墙，不能把身体能力或避障安全视为已证明。

## 实验与评价

默认 `--case-set reviewed` 只运行用户查看的两例；另有 `development` 和 `prior-validation`。所有内置条件都已经查看，均标记为复现，不能重复称为新独立验证。`--intervention no_gate` 或 `no_recurrence` 是继承权重的因果干预，不等同于重新训练的替代结构比较。

到达条件统一为位置误差 < 0.05 m、完整 XY 平移速度 < 0.04 m/s。观测沿用 0.12 s 速度滤波，没有朝向、角速度、置信度、导航阶段或持续停稳门槛。评价器只结束回合，不接管运动或人为归零。真实首次到达、观测完成声明和安全完成分开报告；安全完成要求曾真实到达且观测确认，并且全程无实体接触、足迹净空 < 0.05 m 或倾斜 > 0.35 rad 的违反。失败／不安全回合的安全完成耗时记缺失，不混入快速成功。

**本次结构清理回归：8 项测试通过，2 个物理回合均安全完成。** reviewed_case 在 15.68 s 首次真实到达，16.00 s 观测结束；independent 对应 15.72 s、16.04 s。12 类记录，包括真实／观测位姿、神经指令、障碍状态、速度、到达事件、完整关节状态，与清理前最大差异全部为 0。证据见 [mainline_regression.json](evidence/mainline_regression.json)。

到达是一次事件，不保证后续每一帧都留在目标圆内：reviewed_case 最后一帧真实误差为 5.035 cm，真实速度 0.0289 m/s；其真实到达发生在此前，观测确认有 0.32 s 延迟。该末帧原值保留，没有扩大位置阈值或隐去观测误差。

本次没有新增梯度更新；两个回合含初始化共 39.04 s 仿真，物理工作进程墙钟合计 8.04 s，货币费用未知。原导航训练三次累计 1,080 次更新，身体策略为外部预训练，历史成本不计为本次新增，也不写为零费用。两例回归不证明结构独有优势或广泛安全性。

完整回合、源码快照和录像生成在本地被忽略的 `results/neural_main_cleanup_01`；GitHub 保留可复现代码、模型和轻量回归记录。旧人工控制器源码、测试和说明已删除，历史实验数据留在本地结果目录。
