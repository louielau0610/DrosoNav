# MaleCNS FusionNav

连接组约束的果蝇式导航与神经运动控制研究仓库。项目把 Janelia FlyEM **MaleCNS**（雄性果蝇完整中枢神经系统图谱）子图接到两类工作负载上：

- **工程侧** — `fusion/`、`neural/`、`ros2_ws/`、`gazebo/`：在 ROS 2 Jazzy + Gazebo Harmonic 中运行的控制器服务、独立安全闸门、接触/指令审计插件与验收观测器。
- **研究侧** — `research/dna_steering/`：DNa01/DNa02 双时间尺度转向、受约束神经运动原语（六足 S/P 招募）、多方法协调与稳定性/功能先验实验。每个批次都是「预注册协议 → 开发集选型 → 冻结 → 独立确认」，负结果与失败权重一律保留。

> **结论边界**：所有结果只适用于平面简化对象、离线网络与工程约定接口。项目没有三维平衡、没有完整 MPC、没有 Go2/实机验证，也不把工程实现解释为真实 DNa 生理机制。详见 [docs/project_overview.md](docs/project_overview.md) 与各模块 principles 文档。

## 当前结论摘要（2026-11-02）

| 线路 | 关键数字 | 判断 | 入口 |
|---|---|---|---|
| 稳定性 / 功能先验 / 平面四足 | 13 六足组 + 4 四足组 × 5 种子，85 拟合 / 69 600 预算更新；主确认 192 基础情境、864 配对场景、129 600 累计预算回合 | 原架构困难覆盖把慢伺服（`tau=.085`）通过率由 64.6% 提到五种子 100%，最差速度 MAE `.04561 → .02160`；完整当前状态的功能先验有独立学习/泛化增量，一般记忆同样有用；**接触特异招募未获支持** | [interpretation](research/dna_steering/results/coordination_stability_20261102_01/confirmation/interpretation.md) · [result](research/dna_steering/results/coordination_stability_20261102_01/confirmation/result.md) |
| 平面四足原则验证 | 四足四组 × 5 种子，各 360 更新 | 四足慢条件原网络 94.2%、C/A 100%；更慢条件仍明显退化。**不支持直接权重迁移或实机投入** | [quadruped](research/dna_steering/results/quadruped_principle_20261102_01/confirmation/interpretation.md) |
| 五种子复现与机制归因 | 10 方法 × 5 独立种子，50 拟合各 720 更新；552 配对场景 / 27 600 回合 | 全腿统一 `tau=.085` 高需求下 roles 61.3%（种子 11.7–100%）、generic 28%、C/A 48.7%；**未建立稳定独特优势**，主张收缩为功能坐标与一般状态反馈/记忆的条件性价值 | [interpretation](research/dna_steering/results/coordination_replication_20261102_01/confirmation/interpretation.md) |
| 神经运动原语 v2.2 | 6 模型 / 360 更新、64 测试世界 / 768 回合 | 同 170 参数下 roles_only 方向 MAE `.259/.283` 优于 generic_roles `.557/.572`，但 218 参数共同驱动模型更精确；功能坐标有短预算学习信号，**速度需求未造成有效原语重分配** | [interpretation](research/dna_steering/results/primitive_v22_20261101_01/confirmation/interpretation.md) |
| DNa01/DNa02 双时间尺度转向 | Phase 0–3 + 结构归约 + 20 动物真实数据初步验证 | 快支路有精度收益、慢支路在本架构内必要；**完整 Bio 稳定优于经典控制、竞争不可替代性均未获支持**（动物留出 NMSE `.9653` 对通用 `.9094`） | [phase 3](research/dna_steering/results/phase03_20261031_01/confirmation/result.md) · [structure/physiology](research/dna_steering/results/structure_physiology_20261031_01/result.md) |
| FlyNav v0.3 闭环导航 | 36 模型 / 73 728 更新、独立闭环 | 当前动态课程配方 **NO-GO**：Bio 课程到达率相对混合基线 −3.5 个百分点；保留 Standard 配方 | [docs/current_mainline.md](docs/current_mainline.md) · [完整报告](results/flynav_v03_dynamic_dagger_20261030_02/report.md) |

更早的 2026-10 批次（PFL3 / LC4 / LPLC1 / 历史状态可读性等）已归并为一份带证据等级的总集：[Experiment.md](Experiment.md)。

## 目录结构

| 路径 | 内容 |
|---|---|
| `fusion/` | 控制器服务、安全闸门、配置/租约、DWA 与几何、Gazebo 验收、实验任务与指标（`malecns-service` / `malecns-doctor` 入口） |
| `neural/` | LIF 后端与 C++ 核、连接组网络、路径积分、读出、在线学习、恢复/消融诊断等神经元侧模块 |
| `ros2_ws/` | ROS 2 包 `malecns_control`：世界仿真节点、机器人节点、地图与里程计节点、RViz 配置 |
| `gazebo/` | Gazebo 插件源码（`contact_audit`、`command_watchdog`）与世界/模型资产 |
| `connectome/` | MaleCNS 子图与质心数据、抓取脚本（3 000+ 神经元、65 374 条有向连接对） |
| `profiles/` | 服务、实验与原生绑定配置（JSON） |
| `analysis/` | 历史批次的离线分析脚本 |
| `experiments/` | 冻结实验资产（`frozen_v9`）与信号核对说明 |
| `vendor/` | 第三方参考实现与连接组缓存（`vendor/chen`） |
| `docs/` | 项目总览、当前主线、历史主线快照、模块实现/原理文档、独立报告（`docs/reports`） |
| `research/dna_steering/` | 主研究线：控制对象、神经原语、协调/复现/稳定性批次、协议与交接文档 |
| `results/` | 各实验批次的报告、图与汇总表（权重与逐回合轨迹仅保留在本地） |
| `handoff_20261102/` | 2026-11-02 生成的 dna_steering 迁移交接包（源码 + 协议 + 冻结权重 + 汇总表），原始 `HANDOFF.md` 未改动 |
| `docs/status_log.md` | 原 `README.md` 的逐日状态变更记录（历史状态，保留原文） |

## 快速开始

### 研究代码（Python 3.12 + PyTorch）

```bash
py -3.12 -m venv .venv-research
.venv-research/Scripts/activate          # Windows；Linux/macOS 用 source .venv-research/bin/activate
pip install -r research/dna_steering/requirements.txt
```

单元测试（每个模块都有独立的自检，不重跑历史性能实验）：

```bash
py -3.12 -m unittest research.dna_steering.test_stability -v
py -3.12 -m unittest research.dna_steering.test_replication research.dna_steering.test_coordination -v
```

复现最新稳定性批次（`init → train → freeze → confirm`，命令与预算见交接文档）：

```bash
py -3.12 -m research.dna_steering.stability_run init     research/dna_steering/results/coordination_stability_20261102_01
py -3.12 -m research.dna_steering.stability_run train    research/dna_steering/results/coordination_stability_20261102_01 --updates 720 --workers 6
py -3.12 -m research.dna_steering.stability_run freeze   research/dna_steering/results/coordination_stability_20261102_01
py -3.12 -m research.dna_steering.stability_run confirm  research/dna_steering/results/coordination_stability_20261102_01
py -3.12 -m research.dna_steering.stability_analysis report research/dna_steering/results/coordination_stability_20261102_01
```

协议、预算与停止条款：[stability_protocol.md](research/dna_steering/stability_protocol.md) · [stability_handoff.md](research/dna_steering/stability_handoff.md)。

### 服务 / 仿真栈（Ubuntu 24.04 + ROS 2 Jazzy + Gazebo Harmonic）

```bash
./bootstrap.sh                 # venv + requirements.lock + CMake 插件 + C++ 核，最后跑 malecns-doctor
./start.sh --log-dir /tmp/malecns_run
```

`start.sh` 只启动控制器与独立 gate，不发布载具指令、不进入硬件模式；`fusion.doctor` 校验依赖版本、ROS 导入、原生绑定与已编译插件。

## 研究主线（时间顺序）

1. **连接组闭环导航**（2026-10）：MalecNS 子图驱动的 Gazebo 闭环，与 DWA/simple 基线、打乱图零模型对照。
2. **DNa01/DNa02 双时间尺度转向**（2026-10-30 → 10-31）：统一转向对象上的 Bio / MLP / GRU / PID 对照，Phase 3 干预与结构归约、真实动物数据留出预测。
3. **神经运动原语 v2.1 → v2.2**（2026-11-01）：改为 S 缩步 / P 扩步的逐腿直接控制，去掉 PID 残差。
4. **协调阶段 → 五种子复现**（2026-11-02）：功能坐标、去符号、纯前馈、去局部反馈、局部/集中 C/A 的配对比较。
5. **稳定性 / 功能先验 / 平面四足**（2026-11-02）：可变腿数接口、困难覆盖数据池、预算内择模、冻结后独立确认与故障读出。

每条主线的「实现」与「原理」文档成对放在 [docs/modules/](docs/modules/)；批次级交接文档在 [research/dna_steering/](research/dna_steering/)。

## 结果与报告索引

- 模块实现/原理：[stability](docs/modules/stability_principles.md)、[replication](docs/modules/replication_principles.md)、[coordination](docs/modules/coordination_principles.md)、[recruitment](docs/modules/recruitment_principles.md)、[dna_steering](docs/modules/dna_steering_principles.md)
- 独立报告：[docs/reports/](docs/reports/)（FlyNav v0.3 系列 + DNa01/DNa02 研究与实施报告）
- 历史总集：[Experiment.md](Experiment.md)
- 迁移包：[handoff_20261102/README.md](handoff_20261102/README.md)（含 `ARTIFACTS_EXCLUDED.md` 与 `CHECKSUMS.sha256`）

## 未包含在本仓库的产物

为保持仓库可克隆，以下内容只保留在本地工作目录，README 与各 `completion.json` 中记录其路径：

| 类别 | 说明 |
|---|---|
| 模型权重 | `results/**/models/**`、`research/**/results/**/models/**` 下的 `.pt`（`handoff_20261102/` 内为交接用的冻结权重除外） |
| 逐回合轨迹 | `*.npz` / `*.npy` 轨迹、`results/**/trajectories/**`、teacher 查询与数据池 |
| 逐回合明细表 | 超过 512 KB 的 `metrics.csv` 等逐回合表（仓库保留汇总表与全部图） |
| 原始生物学数据 | `research/dna_steering/biology/elife_102230/`（eLife 102230 原始追踪数据，约 426 MB） |
| 虚拟环境与构建产物 | `.venv/`、`__pycache__/`、`*.so`、`*.o`、`gazebo/*/build/` |
| 第三方 R 包 | `malecns-master/`（natverse `malecns` 源码，GPL-3，请从上游获取） |

排除规则与生成脚本逻辑一致：按「源码 + 文档 + 报告图/汇总表」筛选，单个文件上限 6 MB（交接包 12 MB）。

## 数据与第三方组件

- **MaleCNS 数据集**：Janelia FlyEM Project Team 与 Drosophila Connectomics Group（Cambridge）联合发布，`male-cns:v1.0`。仓库内 `connectome/` 仅为选定类型子图与质心，不是完整 CNS。
- **natverse `malecns` R 包**：用于数据访问的上游依赖（GPL-3），未包含在本仓库。
- **eLife 102230**：DNa01/DNa02 相关公开追踪数据，需按原始许可自行下载。

## 许可

本仓库未附带开源许可证，默认保留所有权利；引用数据集与第三方代码时请遵循其各自许可。若需公开发布或再分发，请先补充 LICENSE。
