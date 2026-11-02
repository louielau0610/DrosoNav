
# v2 神经运动原语：当前执行与后续交接

2026-11-01，`primitive-recruitment-v2.1`。本轮用户已授权实际实现与初步训练，取代v1的“只设计，交给Sol High执行”。旧交接保存在 [v1](recruitment_handoff_v1.md)，不要按旧PID残差方案启动训练。

## 当前实现

阅读 [新研究设计](recruitment_design.md)。主机制为S缩步、P扩步、共同学习驱动与逐腿状态依赖招募；模型直接控制六腿足端目标。低层只有节律/伺服，不承担航向任务。平面接触模型无高度/平衡，不是NeuroMechFly或实机。

源代码：`primitive_core.py`、`primitive_run.py`、`primitive_compose.py`、`primitive_analysis.py`。初始4项检查、补充1项真正无记忆检查通过。原开发输出 `results/primitive_v2_dev_20261101_01/`，消融修正输出 `results/primitive_v21_memory_fix_20261101_01/`，合并冻结/确认输出 **`results/primitive_v21_20261101_01/`**。读取其中实际协议、模型和结果判断状态。

**首轮已完成，以下是复现记录，不是要求再跑一遍。** [实际结果](results/primitive_v21_20261101_01/confirmation/result.md)、[机制判断与局限](results/primitive_v21_20261101_01/confirmation/interpretation.md)。20模型/1200更新，64独立测试世界/1664回合。开发预选no_filter（218参数）为后续工程候选；测试已打开。完整模型相对同容量人工网络方向误差改善，但有速度/工作折中；局部反馈收益未建立，不能宣称全机制优越或实机能力。

加载工程候选的示例（在工程根目录）：

```python
from pathlib import Path
import torch
from research.dna_steering.primitive_core import build
root = Path('research/dna_steering/results/primitive_v21_20261101_01')
model = build('no_filter', seed=301)
model.load_state_dict(torch.load(root/'no_filter_301_selected.pt', weights_only=True))
model.reset(batch_size)
with torch.no_grad():
    targets = model((global_observation, local_observation))
```

`batch_size`与观测由调用者提供；全局形状(N,7)、局部(N,6,5)，输出(N,6)米单位足端位置目标。不可直接接入旧5维偏航接口；没有实机适配器。

## 已使用的执行命令

工程根目录 `C:/Users/86138/Desktop/MaleCNS/malecns_fusion_nav/malecns_fusion_nav`：

```powershell
py -3.12 -m unittest research.dna_steering.test_primitives -v
py -3.12 -m research.dna_steering.primitive_run develop research/dna_steering/results/primitive_v2_dev_20261101_01 --updates 60
```

原训练9类×2种子，各60更新、每更新12世界。开发发现memoryless只去低通，仍读历史；原结果保留且改名no_filter，补做真正无历史版本，最终10类×2种子、1200更新。开发在0/20/40/60更新选择；全部初始/最后/选中权重保留。没有隐蔽教师、预训练PID底座或神经残差修正。

修正和测试前合并冻结命令：

```powershell
py -3.12 -m research.dna_steering.primitive_run develop research/dna_steering/results/primitive_v21_memory_fix_20261101_01 --updates 60 --methods memoryless
py -3.12 -m research.dna_steering.primitive_compose research/dna_steering/results/primitive_v2_dev_20261101_01 research/dna_steering/results/primitive_v21_memory_fix_20261101_01 research/dna_steering/results/primitive_v21_20261101_01
```

确认从当批源码副本运行（只在尚无confirmation目录时执行一次）：

```powershell
Set-Location C:/Users/86138/Desktop/MaleCNS/malecns_fusion_nav/malecns_fusion_nav/research/dna_steering/results/primitive_v21_20261101_01
py -3.12 -m source.primitive_run confirm .
```

纯报告/图生成可重复读取既有数据，不重开训练或确认：

```powershell
py -3.12 -m source.primitive_run report .
```

工程根目录生成图和中文报告：

```powershell
py -3.12 -m research.dna_steering.primitive_analysis research/dna_steering/results/primitive_v21_20261101_01
```

## 结果解释规则

首轮仅24训练/16开发/ID32+OOD32独立世界，两个优化种子。统一报告方向误差、速度误差、有效推进、横向运动、功代理、滑移和失败，不以停下来换取“节能”。世界配对区间条件于已拟合种子，描述性、未校正多重比较，不称论文级确认性证据。

generic_local与候选同容量/同解码；central更大且可用足位置。直接去S/去P与重新训练结果分开；全零只证明控制职责。相位解码在所有方法共用，当前结果不能证明其独特性。无局部反馈若更好，报告它，不将任意活动改变当成有效适应。

`confirmation/result.md`、`summary.csv`、`by_family.csv`、`by_seed.csv`、`paired.csv`、轨迹图/GIF和逐世界数据是实际交付。动画是保存的平面状态示意，不是真实机器人视频。

## Sol High 后续工作

1. 先读本轮实际结果与研究判断，避免重做已完成检查或重复本批训练。新算法或预算研究使用新结果目录；已打开测试不可用于调参。
2. 如果机制值得继续，做至少5种子、多个训练预算与世界数量；不得给候选独占额外算力。用同模板人工网络隔离功能坐标、共享权重、局部反馈与递归贡献。
3. 支撑故障来自时间表，本轮没有根据足位置计算地形可达性。若要研究落脚点选择，须使用明确地形几何/真实接触模型，并比较动作模板匹配的参考，不能添加只帮助候选的规则。
4. 优先迁移到NeuroMechFly或有测量依据的多足平台，增加相位错位/接触恢复干预；保持低层相同、目标输入权限相同。相位解码删除导致不走路不是有意义的公平对照。
5. 真实动力学参数自适应、无模型RL、完整连接组权重、真实能效均未实现，不得在后续报告中混称已完成。

新方向的价值由结果决定。如果仅证明能学会控制而特定约束无增益，就据实收束对应主张；不继续在已开测试上寻优。
