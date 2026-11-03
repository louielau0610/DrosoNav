# S/P与Go2：运行入口

[项目状态](../../../docs/project_overview.md)、[基线结果](../transfer_report_20261103.md)、[辨识报告](../results/go2_sp_identification_20261103_01/report_zh.md)、[新架构规格](../temporal_recruitment_research_20261103.md)。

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
