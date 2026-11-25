# FlyNavCore 神经回路、训练与评测

[FlyNavCore](flynav_core.py#L585) 是维护入口。每拍从延迟对象检测、自运动和目标方向计算两个有符号指令。主策略由五个模块组成，部署含 905 个参数。显式递归状态为 `fast`、`adaptation`、`sustained`、`intent`、`track_keys` 和 `track_mem`。

| 模块 | 作用 |
|---|---|
| M1 感觉前端 | 64 列视网膜场与机身场编码距离、姿态、带符号运动流和预测占据。[SensoryFrontend](flynav_core.py#L38) |
| M2 方向竞争与持续意图 | 目标吸引、孔径与走廊净空、运动抑制及侧向意图共同形成方向分布。保留合向量和方向协方差。[DirectionalCompetition](flynav_core.py#L163) |
| M3 目标比较 | 对方向活动作双侧偏转比较，产生转向、共同前进增益与制动信号。[GoalComparator](fly_navigation.py) |
| M4 双侧运动回路 | 瞬态、适应与持续群体经释放门和推挽读出形成转向与纵动，主模型每侧 8 个单元。[BilateralMotor](flynav_core.py#L355) |
| M5 逐对象让行 | 按跟踪键保存接近、背景和让行记忆，依据横穿轨迹线与车体的位置关系撤回上游正向驱动。[TrackYieldModule](flynav_core.py#L497) |

[规范模型目录](models/flynav_core/)含 15 个定稿权重。主策略和两种容量的 GRU 各含 101、202、303 三个训练种子。4/16 单元容量消融和 egress、contours、coupled、domain 四个轮足适配权重均采用种子 101。结构消融复用同一个 8 单元主权重。默认主线导出选用 `flynav_core_s101.pt`。

## 训练与导出

以下命令均从仓库根目录运行。使用 Python 3.12，依赖安装方式见[快速开始](../README.md#快速开始)。[PPO 训练器](train_e2e.py)在五阶段课程中从零优化主模型及同感知 GRU，每个定稿主模型使用 2,129,920 次环境转移。训练专用 critic 接收障碍摘要。训练结果写到输出目录的 `trained_models/`。[训练代理与奖励](paper_proxy.py) · [课程与场景](paper_worlds.py) · [GRU 对照](gru_navigation.py)

```powershell
$py = '.\.venv-go2\Scripts\python.exe'
$model = 'channel_competition/models/flynav_core/flynav_core_s101.pt'
$out = 'runs/flynav_core'
& $py -m channel_competition.train_e2e --models flynav_core gru_matched gru_large --seeds 101 202 303 --device cuda --output "$out/training"
& $py -m channel_competition.policy_runtime --checkpoint $model --motor-only --output "$out/flynav_core.onnx"
```

[ONNX 导出与执行](policy_runtime.py)支持 ONNX Runtime 和 OpenVINO CPU。基准使用 `--backend openvino` 加载导出的图。部署图的输出为运动指令和下一拍递归状态。机制评测还导出内部活动供记录。

## 足式闭环与单核计时

[正式基准](paper_benchmark.py)从零时刻运行 MuJoCo。整车安全清场要求无实际接触、越界或过度倾斜。省略 `--controllers` 会对 heldout100 的全部主方法、种子及消融求值。新运行默认从规范目录读取模型。`--resume` 在场景、后端与模型目录一致时复用原始回合。

```powershell
& $py -m channel_competition.paper_benchmark --suite heldout100 --backend openvino --workers 6 --resume --output "$out/heldout100"
& $py -m channel_competition.paper_latency --models channel_competition/models/flynav_core --backend openvino --include-ablations --workers 1 --pin-performance-core --output "$out/cpu_latency.json"
```

先完成闭环评测，再单独[测量延迟](paper_latency.py)。计时跨 24 个 Pilot24 场景轮换方法顺序，在同一性能逻辑核上记录策略及含编码的完整决策。双侧 Wilcoxon 分别以 24 个场景均值、12 个镜像对均值配对。

## Go2-W 离线迁移

[轮足评测](eval_go2w_pure_neural.py)使用冻结的机身响应与四障碍采集记录。从仓库根目录执行下列第一条命令会将随包记录解压到 `runs/flynav_core/go2w_region_eval/`，运行历史冷启动、原边界噪声和单障碍回线。第二条命令从本地论文归档读取原始诊断，追加全部方法的因果穿越与阴影接管。输出写入新目录。

```powershell
& $py -m channel_competition.eval_go2w_pure_neural --methods flynav_core --checkpoint $model --backend openvino --output "$out/field_s101"
$raw = 'runs/paper_v3'
& $py -m channel_competition.eval_go2w_pure_neural --extend-round3 "$raw/round35/original/go2w_episodes.json" --backend openvino --output "$out/field"
```

因果穿越的 11 场使用当前闭环位姿的可见射线，清场线后至少留一车长加 0.31 m。接管的 8 个有效条件包含三个零时刻起点，另五个先按序输入真实历史帧。初始重叠单列。历史冷启动、短出口与噪声保留原判据。[逐方法结果与轨迹索引](evidence/flynav_core/table3_go2w_pure_neural.json)

## 正式统计与制图

[四份正式证据](evidence/flynav_core/)随仓库提供。以下复现命令使用本机归档的原始回合和轨迹，写入新的输出目录。足式表含 Wilson 区间、按种子及跨种子配对检验，以及按镜像基础布局进行的簇重抽。[统计入口](paper_statistics.py) · [图表入口](paper_figures.py)

```powershell
$raw = 'runs/paper_v3'
$evidence = 'channel_competition/evidence/flynav_core'
& $py -m channel_competition.paper_statistics --benchmark "$raw/heldout100/benchmark_summary.json" --go2w "$evidence/table3_go2w_pure_neural.json" --curves "$evidence/learning_curves.json" --transfer-reference "$evidence/table3_go2w_pure_neural.json" --latency "$raw/cpu_latency.json" --output "$out/evidence"
& $py -m channel_competition.paper_figures --evidence "$out/evidence" --benchmark "$raw/heldout100" --output "$out/figures"
```

## 冻结基线（只读对照）

v37 及区域读出、v38、经典规划器、现场标定与部署资产只供论文比较和回归。FlyNavCore 复用其稳定接口。[冻结清单](../AGENTS.md) · [现场接口](../common/README.md)

```powershell
& $py -m channel_competition.go2w_field_verify deployment/first_trial
```
