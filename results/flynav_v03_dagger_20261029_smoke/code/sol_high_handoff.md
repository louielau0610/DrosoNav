# 交接已执行：当前结果入口

2026-10-29，用户已要求继续实验；下列交接的正式预算已执行，并完成一次独立新场景的启动平衡续训。参见[工作区总报告](../../../../FLYNAV_V03_EXPERIMENT_REPORT_20261029.md)、[续训结果](../../results/flynav_v03_control_balance_20261029_01/report.md)与[原正式批](../../results/flynav_v03_dopamine_20261029_01/report.md)。当前没有可靠闭环或独特先验收益；后续优先DAgger。本页原“尚未执行”为启动前历史状态，保留备查。

# Sol High 执行交接

2026-10-29。用户最新分工：本轮完成核心代码、架构、复杂训练设计、研究决策；Sol High 负责其余执行。**本交接不要求重复 LC4 静态分析、固定 LPLC2 寻优或另开研究主线。**

工作目录：`C:/Users/86138/Desktop/MaleCNS/malecns_fusion_nav/malecns_fusion_nav`。
入口规格仍为上两级工作区的 `FLYNAV_V03_CODEX_MAINLINE_PROMPT.md`，以用户本次执行分工和多巴胺机制补充为最新范围。

## 先读这三份

1. [研究决策](dopamine_research_decision.md)：可以实现，效果未知；真实 LC4 与代用 MB 分开。
2. [多巴胺训练设计](dopamine_training_design.md)：时序、对照、预算、成功与失败的解释。
3. [架构](architecture.md)及[原梯度比较协议](protocol.md)：既有可运行比较实现。

## 已完成与未完成

| 内容 | 真实状态 |
|---|---|
| M0 主线切换 | AGENTS、README、current_mainline、overview 已更新；旧主线独立快照保留 |
| PyTorch 核心 | 三种 LC4 模式、可训练局部拮抗、风险/方向/动作头、10 类模型已实现 |
| 原始人工基线 | 原 LEARNED-spatial 预处理、两滤波器、目标函数与预测定义保留；小数据求解上限改为 3000 并记录收敛状态 |
| 非梯度核心 | `dopamine.py` 的局部资格迹/LTD、双调制通道、冻结/重放/保存恢复已实现，无反传 |
| 机器人 | 图像、动态障碍、目标、加速度、一拍延迟、扫掠接触、几何教师、轨迹日志可运行 |
| 必要检查 | 5 项初始检查、1 项方向置换修正检查、3 项多巴胺检查；另以实际轨迹验证重放等价及延迟信用分配 |
| 梯度训练 | 仅 40 组/80 视频、1 种子、2 epoch 冒烟；不是正式训练结论 |
| 多巴胺闭环 | 当前 smoke02：3 训练 episode、2 个独立测试场景，两臂共 4 个测试 episode |
| 正式统计 | 三种子大批、全控制矩阵、OOD、样本效率、完整比较及研究结论尚未运行 |

## 运行环境与命令

Python launcher `py -3` 指向 Python 3.12；全局 `python` 是系统别名，不可用来代替。已安装 CPU PyTorch 2.15.0+cpu，既有 NumPy/SciPy/Matplotlib 可用。没有修改生产 pyproject 的依赖声明。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:PYTHONIOENCODING='utf-8'
# 下面是复现入口；本轮相关检查已经执行，不必机械重跑无关历史套件。
py -3 -B -m unittest research.flynav_v03.test_v03 research.flynav_v03.test_dopamine -v

# 非梯度原型：用新目录。默认是在线 pilot，不等于完成等剂量机制对照。
py -3 -B -m research.flynav_v03.dopamine_run --out results/flynav_v03_dopamine_20261029_01
```

正式多巴胺运行需由执行层补齐**编排与分析**：对归档 KC/post/DA 和 episode 起点调用 `replay_controls`，分别保存五臂状态；用 `dopamine_run.rollout(..., plastic=False, explore=False)` 在共同独立场景评估，按 condition 和 stage 分开汇总。对照默认不覆盖原在线模型文件。图像条件化和同特征读出比较尚未被上述单命令自动执行，不要忽略。

梯度比较的各阶段可单独执行，上一条非零退出时停止后续阶段，不能像早期 smoke 一样继续消费缺失权重：

```powershell
py -3 -B -m research.flynav_v03.experiment --stage init --out results/flynav_v03_20261029_01
py -3 -B -m research.flynav_v03.experiment --stage extract --out results/flynav_v03_20261029_01
py -3 -B -m research.flynav_v03.experiment --stage risk --out results/flynav_v03_20261029_01
py -3 -B -m research.flynav_v03.experiment --stage collect --out results/flynav_v03_20261029_01
py -3 -B -m research.flynav_v03.experiment --stage policy --out results/flynav_v03_20261029_01
py -3 -B -m research.flynav_v03.evaluate --out results/flynav_v03_20261029_01
py -3 -B -m research.flynav_v03.experiment --stage quarter --out results/flynav_v03_20261029_01
py -3 -B -m research.flynav_v03.evaluate --quarter --out results/flynav_v03_20261029_01
```

不要复用 smoke 的 BioScrambled 检查点作为最终模型：开发时发现仅重排对称池的分支标签不是真正方向置换，已改为**池化前置换方向通道**并单独校验。正式目录必须从当前代码新提取。早期缓存不具备新增的 `exc_scrambled/inh_scrambled`，保留作开发历史即可。

## 第一批执行顺序与具体决策

先做图像线索条件化和等剂量重放，解释是否存在选择性和时序依赖；再用相同基础场景比较冻结策略。随后扩展至预定三种子与 OOD，最后开展同特征/同可变支持的人工小读出比较。完整 BC/几何教师用于工程能力参照，不能冒充同惩罚反馈比较。

若 paired 与 no-DA 一样变化，检查重置/基线/曝光泄漏；若各线索同时下降，检查 KC 重叠和剂量；若只因减速少碰撞，结合到达和停滞判失败。不要用测试集调参或挑种子；不要为了得到 BIO 胜出添加场景或全脑复杂度。参数校准只按训练设计规定的小预算进行。

`statistics.paired_scene_interval` 支持先场景内平均种子、再配对 bootstrap。调用前必须分开训练/测试、clean/OOD，CSV 行需有 `scene` 标识；`evaluate.py` 已输出该字段，多巴胺 pilot 可由每条 JSON 中 `scene.seed` 补齐。不能将每帧或各 OOD 变体当成独立样本。

## 已知实现边界

- 非梯度记忆为代用 256 KC / 两 MBON 通道；没有本地真实 PPL101/KC/MBON11 数据。不能写真实 MB 机制已复现。
- 脉冲、迹、增益及动作条件投影是工程选择；仅 LTD 可能饱和，默认无主动遗忘/正奖励。
- 同一全局惩罚广播给两通道，没有证明两个通道比一个标量更强。
- `LC4_sparse_tune` 已实现并验证梯度/支持/界限，尚无有效性训练成绩；不混入 gain 主比较参数预算。
- 原 LEARNED-spatial 离线风险模型为 183 参数、L-BFGS-B；策略是新的两滤波器适配器，不是原分类器直接开机器人。当前 `evaluate.py` 对该策略的警报来自单独神经适配头，阈值 .5 为工程值，不能报告为原分类器校准结果。
- 固定 16 步策略分块与 24 步滑窗风险估计是当前时间接口；原终点阈值未做闭环整段误报校准。
- 光流为小位移 LK，0.1 s 控制和大转角可产生缺失；必须报告实际覆盖，避免将缺失当安全。
- 当前动力学固定一拍延迟与九种动作；配置字段不是任意运动范围的完整通用接口。
- 现有 `path_efficiency_lower_bound` 不是精确 SPL，闭环几何时域误警指标是反事实恒速参照，不能将成功避开的威胁都算误报。

最终交付应是新结果目录、配置和来源大小/时间、完整权重、训练曲线、逐场景预测与轨迹、paired 对照、延迟和失败案例，而不是只扩写本交接。文档与代码同步。正式结论允许为阴性。
