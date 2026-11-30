# DrosoNav 策略、训练与离线评估

[FlyNavCore](flynav_core.py) 将局部感知（M1，26 参数）、孔径竞争与运动否决（M2，17 参数 / 1 状态）、双侧目标比较（M3，7 参数）、镜像双侧运动回路（M4，849 参数 / 48 状态）与源定向承诺-后撤让行（M5，13 参数 / 32 状态）连接为可微策略。完整策略共 **912 个部署参数、6 个显式递归张量（81 个状态标量）**，在训练与推理间共享。

[模型目录](models/flynav_core/)保存：
- **912 参数定稿五种子权重**：`flynav_core_v2_s{101,202,303,404,505}.pt`（默认主线导出选用 `flynav_core_v2_s101.pt`）；
- **只读对照权重**：905 参数基础电路（`flynav_core_s{101..303}.pt`）、容量变体（`u4/u16`）与 Go2-W 历史离线适配权重。

在仓库根目录按[项目说明](../README.md)安装 Python 3.12 环境。以下命令导出 912 参数单拍策略并用 OpenVINO 完成 Pilot24 仿真：

```bash
python -m channel_competition.policy_runtime \
  --checkpoint channel_competition/models/flynav_core/flynav_core_v2_s101.pt \
  --motor-only --output runs/drosonav/export/policy.onnx
python -m channel_competition.paper_benchmark \
  --suite pilot24 --controllers flynav_core_v2_s101 \
  --workers 1 --backend openvino --output runs/drosonav/pilot24
```

[训练入口](train_e2e.py)支持 912 参数主策略（`flynav_core_v2`）及三项同预算重训消融（`flynav_core_v2_retrain_no_retreat_turn`、`flynav_core_v2_retrain_undirected_yield`、`flynav_core_v2_retrain_single_timescale`），采用 `--profile v2` 启用抗动作延迟与速度估计滞后域随机化及净空塑形。[评测入口](paper_benchmark.py)支持场景家族筛选、未见布局集与中断恢复；锁定 `blind300` 统计证据见 [evidence/flynav_core/v2_2_blind300/](evidence/flynav_core/v2_2_blind300/)。

[离线回放](go2w_shadow.py)在 `--profile field-flynav-core --checkpoint <pt>` 下读取 MID-360 / PandarXT-16 采集 JSONL，记录前进与偏航提议。[运动学评估](eval_go2w_pure_neural.py)从外部归档目录与执行器标定 JSON 读取输入（可用 `--help` 查看参数）。完整多基线（GRU / MaxPool-GRU / CfC / MPPI）与工作站调度队列保存在 `feat/drosonav-v2` 分支及对应 Release 中。
