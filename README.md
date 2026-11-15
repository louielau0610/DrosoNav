# MaleCNS：hΔK/PFG 启发的双群体避障网络

当前唯一主线是 **双群体网络直接决定前进、后退与转向**。导航中没有公共规划器、人工路线排序、PFL／PI 导航控制、动作否决或人工终点接管。当前训练好的网络、必要感知、Go2-W 仿真底座、评价和录像入口均随仓库提供。

“完全生物避障”指生物启发网络掌握完整导航决策权。定位与障碍跟踪仍是普通工程感知，身体使用冻结的预训练轮足策略及电机 PD；这些模块不决定避障路线。当前结果来自 MuJoCo 仿真，不涉及实机控制。

后续工作服务于论文研究：先探索能力，再比较 GRU／MLP 并依据结果改进网络，明确优势后开展论文级验证。安全成功率、样本效率、遮挡后行为延续、泛化和决策连续性均可形成研究方向，不提前锁定主张或最终结构，不以完整重训、严格统计和全套消融阻塞探索。具体安排见 [论文研究计划](channel_competition/README.md#论文研究计划)。

**首轮能力探索已完成：原权重运行 72 个开发任务及 10 个补充诊断。** 静态、动态、混合场景分别安全完成 3/24、2/24、5/24。已修复静态感知、多对象记录、失联缓存及偏移目标的运动指标；结果暴露了基础目标跟踪、连续多障碍响应和观测到达误报等问题，尚未开展新训练或基线比较。详见 [结果与后续方向](channel_competition/README.md#第一轮能力探索已完成)。

## 运行

Python 3.12；Windows 可将 `python` 换为 `.venv-go2/Scripts/python.exe`。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m channel_competition.bio_experiment --output channel_competition/results/run_01
```

默认加载 [当前网络](channel_competition/models/navigation.pt)，运行用户已经查看的 reviewed_case 与 independent 两例。输出目录必须尚不存在。无需旧人工控制器、旧标定工程或本机历史实验目录。

```bash
python -m common.go2w.simulation_video channel_competition/results/run_01/bio_direct_reviewed_success_case_s61501.npz --output channel_competition/results/run_01/videos/reviewed_case.mp4
python -m common.go2w.simulation_video channel_competition/results/run_01/bio_direct_frozen_independent_s71612.npz --output channel_competition/results/run_01/videos/independent.mp4
```

录像重放已记录的完整关节状态，末尾追加 1 s 静帧，不再次执行控制。

## 到达定义与此前整理回归

**位置误差 < 5 cm 且平移速度 < 0.04 m/s，满足一次即到达**；没有朝向、角速度、航向置信度或持续停稳要求。速度阈值是数值零速容差。真实到达与观测确认分别记录，观测首次满足条件便结束回合；安全评价另查接触、足迹净空和倾斜。

2026-11-15 清理旧分支后，使用相同权重和种子完成 2 个物理回合：

| 案例 | 首次真实到达 | 观测确认／结束 | 最小足迹净空 | 接触／安全违反 |
| --- | ---: | ---: | ---: | --- |
| reviewed_case | 15.68 s | 16.00 s | 0.0716 m | 无／无 |
| independent | 15.72 s | 16.04 s | 0.1327 m | 无／无 |

两例的位姿、观测、速度、神经指令、障碍位置及完整关节录像状态与整理前逐值相同，最大差异均为 0。8 项现有主线测试通过；本次没有训练或更换模型。安装包已构建并确认包含网络权重、响应标定与身体资源，不包含旧分支或历史实验目录。详见 [整理回归记录](channel_competition/evidence/mainline_regression.json)。

这是已看案例的工程回归，不是新的独立验证或生物优势证明。历史实验存在其他条件下的净空违反，两个案例不能代表全部场景可靠。

## 项目结构

| 位置 | 职责 |
| --- | --- |
| [channel_competition](channel_competition/README.md) | 双群体网络、训练、物理运行与独立评价；包含当前权重及响应标定 |
| [common](common/README.md) | 定位、航向估计、障碍跟踪、世界／接触、到达观察器、身体执行与录像 |
| [tests](tests) | 神经因果依赖、指令直通、训练梯度、保持／释放、感知时序与到达判定 |

旧人工控制器、旧分支源码、测试和项目说明已从当前主线删除。历史数据和不再使用的平台资产仅在本地被忽略的 `results/pre_neural_archive` 中保留，不进入包或运行依赖；已提交过的旧代码可从 Git 历史追溯。

继续训练入口与网络原理见 [网络说明](channel_competition/README.md)。只在本页、网络 README 和公共实现 README 维护当前文档，不再维护平行旧项目说明。
