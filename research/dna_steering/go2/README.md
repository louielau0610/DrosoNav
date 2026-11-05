# S/P与Go2：运行入口

新增独立[能力响应测量](../capability_navigation/README.md)：capability_probe已完成480分支，原目录不得重复；capability_analysis只重建本批派生分析，不运行物理或拟合。[真实命令与负结果](../capability_navigation/pilot_results.md)、[实现](../../../docs/modules/capability_navigation_implementation.md)。当前未建立可靠停车，未继续障碍比较；冻结E6/E5不修改。

最新阶段：[E7有限收尾报告](../e7_results.md)、[交接与视觉接口](../e7_handoff.md)、[成功命令](../e7_protocol.md)、[实现](../../../docs/modules/e7_implementation.md)。12672研究分支、384完整开发回合、6拟合头，未形成联合改进，已停止；1443301未打开、eta未启动。暂用冻结E6，保留E5速度参照。`e7_train collect/fit/evaluate`只写新目录，禁止重启已有批次；`e7_analysis --inputs <已有评价目录...> --out <新目录>`只读轨迹重建统计/图，不训练或运行物理。

E5历史阶段：[正式结果](../e5_results.md)、[交接](../e5_handoff.md)、[实现](../../../docs/modules/e5_implementation.md)。E5已完成，1243301确认冻结。`e5_run branches/fit/control`只能写新目录，已有批次不得重复。`python -m research.dna_steering.go2.e5_analysis --out <E5确认目录>`及`python -m research.dna_steering.go2.e5_study`只重建派生统计，不训练/运行物理。首轮结果支持决策学习和物理协调空间，未建立功能路由整体优势。

E4历史阶段：[首轮结果](../e4_results.md)、[交接](../e4_handoff.md)。E4-A/B完成，未进入完整TER适配或正式确认。`e4_run probe/history`只写新目录；`e4_history --train <目录> --dev <目录> --out <新目录>`做有限动作预测。`python -m research.dna_steering.go2.e4_analyze`只更新已有E4派生统计/图表，不运行物理或训练。已有批次不得重跑。

当前阶段已完成：见[E3恢复与适配正式结果](../e3_control_results.md)、[最终交接](../e3_control_handoff.md)。`e3_run`提供有限adapt/pilot/confirm，已有目录不得重复执行；1043301确认已打开冻结。`e3_study --out <确认目录>`只从既有轨迹重建研究统计，不运行物理。

E3新增 `e3_calibrate` 健康残差拟合入口和 `e3_run --calibration --balanced --world-seed` 开发比较。64+960回合已完成，见[相位校准结果](../e3_phase_results.md)；当前没有E3神经策略重训或正式确认。

E3最新研究入口：[协议](../e3_protocol.md)、[先导交接](../e3_handoff.md)。`python -m research.dna_steering.go2.e3_run pilot --out <新目录>`运行冻结模型开发比较，`analyze --out <已有E3目录>`只从轨迹更新指标。首轮72回合完成，恢复门控候选未通过；尚未训练或生成确认集。

[项目状态](../../../docs/project_overview.md)、[E2交接与结果](../e2_handoff.md)、[E1交接与结果](../e1_handoff.md)、[E0交接](../e0_handoff.md)、[基线结果](../transfer_report_20261103.md)、[辨识报告](../results/go2_sp_identification_20261103_01/report_zh.md)、[新架构规格](../temporal_recruitment_research_20261103.md)。

## 环境

项目根执行，Python3.12；本机.venv-go2可用。移机先git lfs pull获取模型和轨迹。

```powershell
py -3.12 -m venv .venv-go2
.\.venv-go2\Scripts\python.exe -m pip install -r requirements.txt
# 需要CUDA时使用本机已验证的构建
.\.venv-go2\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv-go2\Scripts\python.exe -m research.dna_steering.go2.run ik
```

MuJoCo物理使用CPU，Torch拟合可用CUDA；原机器RTX4060 Laptop8GB。设备支持和训练结果是不同事实。

## 最小运行

输出必须为新目录，不自动全部执行。

```powershell
.\.venv-go2\Scripts\python.exe -m research.dna_steering.go2.run basic research/dna_steering/results/go2_demo_new --duration 10
.\.venv-go2\Scripts\python.exe -m research.dna_steering.go2.replay research/dna_steering/results/go2_comparison_20261103_01 research/dna_steering/results/go2_replay_new
# 有渲染环境时可加 --video
```

## 实验入口

- **E2单腿效能辨识与跨腿招募支线已完成（独立研究支线，E1主线与确认集完全冻结）。** 优先读[E2交接](../e2_handoff.md)与[E2正式结果](../e2_results.md)。`results/go2_e2_adaptation_20261104_01`保存阶段1三维物理探针（80场景，1,200回合）、阶段2配对训练（7架构×5种子`3301–3305`共35模型）与阶段3独立确认集（`943301`，128场景，含3项TER因果机制消融與4种冻结E1对照）。只读重分析可执行：
  ```powershell
  .\.venv-go2\Scripts\python.exe -m research.dna_steering.go2.e2_run analyze --out research/dna_steering/results/go2_e2_adaptation_20261104_01
  ```
- **E1已完成（当前冻结主线基线）。** 读[E1交接与决策](../e1_handoff.md)与[E1正式结果](../e1_results.md)。`results/go2_e1_response_20261103_01`保存阶段0同域可达性（200回合）、30个正式拟合（6方法×5种子`2301–2305`）及全新冻结确认集（`843301`，7,200回合）。只读重分析可执行：
  ```powershell
  .\.venv-go2\Scripts\python.exe -m research.dna_steering.go2.e1_run analyze research/dna_steering/results/go2_e1_response_20261103_01
  ```
  不得在已有目录重跑`init`/`train`或使用已打开确认集`843301`选参。
- **独立支线`side_branch_yaw`已完成（严格隔离，未合入主线）。** 详见[支线报告](../side_branch_yaw/REPORT.md)，结果保存在`results/go2_side_branch_yaw_20261103_01`。
- **E0已完成。** 见[E0交接](../e0_handoff.md)，`e0_run`入口见[训练实现](../e0_implementation.md)。`results/go2_e0_20261103_01`保存35次正式拟合及冻结结果、图表和视频。不得重跑init/formal/finalize/confirm或以已打开测试集`743301`选参；只读重分析用analyze，既有固定案例重放用visualize。
- experiment：init/benchmark/bootstrap/search/confirm/report。9模型已完成，不在现有目录重复init或confirm。
- identification：init/pilot/run；identification_analysis只读分析，identification_replacement验证实际替代。既有52,656分支保留，默认不重跑。
- temporal_pilot：400次轻量效能拟合+126物理短分支；temporal_summary只读汇总。不是完整TER训练。

```powershell
.\.venv-go2\Scripts\python.exe -m research.dna_steering.go2.temporal_pilot research/dna_steering/results/go2_temporal_new
.\.venv-go2\Scripts\python.exe -m research.dna_steering.go2.temporal_summary research/dna_steering/results/go2_temporal_new
```

协议：[控制](protocol.md)、[辨识](identification_protocol.md)。实现：[控制](../../../docs/modules/go2_implementation.md)、[辨识](../../../docs/modules/sp_identification_implementation.md)、[TER](../../../docs/modules/temporal_recruitment_implementation.md)。

低层只接收S/P、相位和实际状态；目标速度/航向只进入高层。当前为低速平地仿真，无实机结论。普通递归、C/A、参考和QP是必要对照。网络独立于旧工程，提取前后输出与物理回合一致。

上游模型及BSD-3-Clause许可在assets，来源[MuJoCo Menagerie Go2](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_go2)。不向硬件发命令。
