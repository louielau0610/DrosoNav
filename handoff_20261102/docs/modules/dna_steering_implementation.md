# dna_steering 实现索引

结构归约/生理初步验证版本 `dna-steering-structure-physiology-v1`；入口 `research/dna_steering/structure_physiology.md`。以下文件均为独立新增，历史控制核心未修改。

| 实现位置 | 职责 |
|---|---|
| research/dna_steering/reduction.py:20 `coefficients`、:32 `GenericFilter` | 含当前采样更新的精确离散系数、普通二阶差分控制器 |
| research/dna_steering/reduction.py:49 `competitive_readout`、:55 `main` | 静态竞争界限与旧开发场景/工程探针验证，不整定 |
| research/dna_steering/fetch_ephys.py:14 `read_url`、:20 `inventory` | 官方数据版本/文件 ID 清单，筛除摘要字段 |
| research/dna_steering/fetch_ephys.py:45 `download_file`、:65 `main` | 显式文件下载及清单 CLI |
| research/dna_steering/ephys_prefix.py:34 `element`、:42 `numeric_header` | MAT-v5 压缩/未压缩数值头与前缀解码 |
| research/dna_steering/ephys_prefix.py:58 `MatSource` | 官方公开字节范围、局部原始数据/缓存复用；大范围分段请求 |
| research/dna_steering/ephys_prefix.py:146 `extract_record`、:171 `main` | 作者20动物清单、固定120s前缀、样本/来源记录与失败保留 |
| research/dna_steering/physiology_pilot.py:27 `protocol` | 预测前固定处理、模型、动物分组验证和统计范围 |
| research/dna_steering/physiology_pilot.py:49 `normalized_voltage`、:69 `firing_rate` | 作者 MIT 算法的电压标准化/脉冲检出适配与固定放电率估计 |
| research/dna_steering/physiology_pilot.py:92 `preprocess` | 原始前缀→100Hz观测、基线校准、刺激排除、逐通道脉冲QC图 |
| research/dna_steering/physiology_pilot.py:153 `temporal_bases`、:157 `features` | 静态/形状约束/同阶通用模型共享输入与时间网格 |
| research/dna_steering/physiology_pilot.py:173 `sufficient_statistics`、:178 `fit_statistics`、:184 `score_statistics` | 按动物归一的MSE、正则化与二次型求值 |
| research/dna_steering/physiology_pilot.py:188 `nested_comparison` | 外层动物留出、内层动物留一选择，保留所有候选和实际预测 |
| research/dna_steering/physiology_pilot.py:246 `author_kernels` | 直接执行作者谱滤波函数，明确局部复现和延迟坐标校准 |
| research/dna_steering/physiology_pilot.py:293 `summarize`、:348 `main` | 动物配对描述统计、真实输出图、协议准备/排他开启 |
| research/dna_steering/structure_summary.py:20 `prediction_examples`、:38 `kernel_availability`、:75 `main` | 三个事先指定动物的实际预测图、非有限谱核保留/标记、全动物汇总、只读核心源码比较 |
| research/dna_steering/test_reduction.py:10 `ReductionTests`、test_physiology.py:15 `PhysiologyTests` | 精确归约、竞争界限、MAT提取、已知延迟和外层动物隔离检查 |

`biology/elife_102230/author_reference/` 是有来源/许可的上游代码副本；`prefix_120s/` 是原始数值前缀，不是库代码。数据版本、文件 ID 和实际样本数在各记录 JSON，后续运行可复用原始字节缓存。

Phase 3 版本 `dna-steering-phase03-v1`，与旧 Phase 2 源码并存；旧模块未修改。新增实现如下，路径均相对工程根目录。

| 实现位置 | 职责 |
|---|---|
| research/dna_steering/phase3_models.py:12 `active_bounds` | 等预算搜索的真实有效自由度及事先声明边界 |
| research/dna_steering/phase3_models.py:22 `pack`、:31 `unpack` | 消融有效参数与统一六参数表示互转 |
| research/dna_steering/phase3_models.py:44 `BioIntervention` | 直接去快/去慢/去竞争与时间响应算子交换 |
| research/dna_steering/phase3_models.py:77 `policy` | 各方法统一构造，批量 LQR 增益单独装入 |
| research/dna_steering/phase3_models.py:88 `PopulationObjective` | 48 候选批量真实前向，与原记录型对象/目标逐值对齐 |
| research/dna_steering/phase3_gru.py:14 `truncated_backward` | 保留 600 步前向，每 100 步截断植物与 GRU 图，不增加更新次数 |
| research/dna_steering/phase3_gru.py:48 `repair_gru` | 唯一固定修复配方、3 种子/100 更新、开发检查点保存 |
| research/dna_steering/run_phase3.py:30 `now`、:34 `snapshot`、:40 `phase2_bio` | 时区、源码记录、读取真实 Phase 2 参数 |
| research/dna_steering/run_phase3.py:46 `evaluate` | 共用 numpy 对象、全部指标与未收敛时间截断 |
| research/dna_steering/run_phase3.py:68 `develop`、:122 `repair` | 等预算机制实验先完成，再运行有限 GRU 修复 |
| research/dna_steering/run_phase3.py:128 `key`、:132 `freeze` | 固定开发选择顺序、权重/源码复制、生成冻结清单 |
| research/dna_steering/run_phase3.py:177 `independent_worlds` | 冻结后生成独立目标与新的 J/b/k 区间 |
| research/dna_steering/run_phase3.py:201 `confirm`、:225 `main` | 源码冻结核对、排他测试开启标记、一次评价 CLI |
| research/dna_steering/phase3_report.py:14 `aggregate`、:35 `paired_interval` | 全指标汇总、按场景 ID 对齐、任务族内基础世界 bootstrap |
| research/dna_steering/phase3_report.py:61 `plots`、:97 `main` | 已存结果图、主判据和短结果说明；不训练或选择模型 |
| research/dna_steering/test_phase3.py:14 `Phase3Tests` | 消融定义、批量评分一致、有效参数等价、截断训练损失、世界配对统计检查 |

调用顺序与全部复现命令见 `research/dna_steering/phase3.md`。`results/phase03_20261031_01/source` 是开始时源码，`frozen_source` 是选择冻结时实际源码，`confirmation` 是唯一测试输出。后者保持只读，不在该批修改参数或生成新确认。

当前版本 dna-steering-phase02-v1；以下路径相对工程根目录。可运行命令、配置范围与输出格式见 `research/dna_steering/README.md`。

| 实现位置 | 职责 |
|---|---|
| research/dna_steering/envs.py:6 `wrap` | (-π,π] 角度约定，正反跨界统一 |
| research/dna_steering/envs.py:12 `Config` | 时间步、时长、执行限制、轨迹速度、容差 |
| research/dna_steering/envs.py:21 `scenarios` | 仅开发任务与隐藏扰动/噪声生成，无最终测试入口 |
| research/dna_steering/envs.py:74 `HeadingPlant` | 状态、共同观测、限幅/限变化率/延迟执行与显式 Euler |
| research/dna_steering/envs.py:75 `__init__`、:83 `observe`、:88 `step` | 初始化队列、因果观测和实际对象更新 |
| research/dna_steering/controllers.py:18 `Controller` | PID、人工双低通、Bio 瞬态/持续与竞争；公共 act 接口 |
| research/dna_steering/controllers.py:19 `__init__`、:28 `act` | 每回合状态清零与三类控制律 |
| research/dna_steering/evaluate.py:7 `rollout` | 所有方法相同闭环顺序，保存每步观测、状态和动作 |
| research/dna_steering/evaluate.py:28 `objective` | 三方法共用整定目标 |
| research/dna_steering/evaluate.py:35 `settle_time` | 固定容差与尾部覆盖的稳定/恢复时间 |
| research/dna_steering/evaluate.py:42 `longest_true` | 连续饱和时长 |
| research/dna_steering/evaluate.py:47 `metrics` | 每世界 nIAE、超调/上升、稳定、动作与失败 |
| research/dna_steering/run_phase1.py:22 `save_json`、:26 `save_csv` | 可复核结果写入 |
| research/dna_steering/run_phase1.py:32 `plot_world` | 实测闭环与通路活动六面板图 |
| research/dna_steering/run_phase1.py:54 `main` | 有限整定/冻结参数重放、源码快照、候选历史与失败留存 |
| research/dna_steering/run_phase1.py:86 `loss` | 为每个真实闭环目标求值记录参数和计数 |
| research/dna_steering/biology/extract_malecns.py:15 `query`、:22 `write_csv`、:29 `main` | 小范围实时 Cypher 与原始响应；失败如实写出 |
| research/dna_steering/biology/map_annotations.py:11 `main` | 官方注释精确类型映射，单列同义命名冲突 |
| research/dna_steering/test_core.py:9 `ControlTests` | 方向、执行物理、种子/因果性和通路响应四项检查 |
| research/dna_steering/test_core.py:10、:20、:36、:51 | 依次为四项测试方法，含双向阶跃覆盖与最终幅值限制 |
| research/dna_steering/controllers.py `leadlag`、`lqr` | Phase 2 经典基线；LQR 只用标称 J/b/k，不读取隐藏参数或延迟 |
| research/dna_steering/evaluate.py `rollout_policy`、`objective_v2` | 任意策略对象的共同闭环与含阶跃超调惩罚的 Phase 2 目标 |
| research/dna_steering/torch_models.py `TorchBio`、`MLP`、`GRU` | 受限 Bio、5 输入 MLP/GRU 与可微植物镜像；结构与 Phase 1 Bio 一致 |
| research/dna_steering/torch_models.py `rollout`、`phase2_loss` | 批量 BPTT 前向、直通限幅/限速和共用训练目标 |
| research/dna_steering/run_phase2.py `main` | 训练世界整定/复用经典基线、同预算训练三种模型、开发集配对评估与冻结权重 |
| research/dna_steering/run_phase2.py `split_worlds`、`train_one` | 固定 4 个 12 世界小批的 BPTT 预算；每个 epoch 4 次 Adam 更新 |
| research/dna_steering/run_phase2.py `evaluate_policy`、`paired_table` | 统一评估计时、开发集配对差与 bootstrap 描述区间 |
| research/dna_steering/test_phase2.py `Phase2Tests` | torch/numpy 逐值一致、结构约束、未来信息不可见与梯度检查 |

`biology/` 的注释、manifest、原始查询状态为数据证据；`results/` 是生成产物，不是运行库。每批 `source/` 保存实际执行 Python 源文件。运行目录没有 Git 元数据，以显式版本名和源码副本代替提交编号。未更改旧 FlyNav 模块文档，因为其实现与行为未变；仅更新项目入口说明主线切换。

仓库旧约定提到 `docs/independent_function_reorientation.md` 和 `docs/frozen_routes.md`，本 checkout 未找到这两个文件；本轮采用实际存在的 current_mainline/project_overview 与用户新报告，未重建或假定缺失历史内容。
