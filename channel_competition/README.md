# DrosoNav 策略、训练与离线评估

[FlyNavCore](flynav_core.py) 将局部感知、通道选择、目标比较、快慢转向与逐对象让行连接为可微策略。八单元主策略的 905 个部署参数和六个递归张量在训练与推理间共享。主权重覆盖种子 101、202、303，容量变体及 Go2-W 适配策略见[模型目录](models/flynav_core/)。

在仓库根目录按[项目说明](../README.md)安装 Python 3.12 环境。以下命令导出单拍策略并用 OpenVINO 完成 Pilot24 仿真。

```bash
python -m channel_competition.policy_runtime --checkpoint channel_competition/models/flynav_core/flynav_core_s101.pt --motor-only --output runs/drosonav/export/policy.onnx
python -m channel_competition.paper_benchmark --suite pilot24 --controllers flynav_core_s101 --workers 1 --backend openvino --output runs/drosonav/pilot24
```

[训练入口](train_e2e.py)支持主模型、4/16 单元变体与同预算的单时间尺度及无向让行重训。[评测入口](paper_benchmark.py)支持场景家族筛选、独立的校准与验证布局、结构消融和恢复中断的运行。[统计入口](paper_statistics.py)按布局计算三种子主策略通过率区间及变体配对差值。

[离线回放](go2w_shadow.py)读取 MID-360 采集 JSONL，记录前进与偏航提议。[运动学评估](eval_go2w_pure_neural.py)从外部提供的归档目录、执行器标定 JSON 和单障碍帧目录读取输入。可用 `--help` 查看参数。历史实验所用输入由交接分支和工作站 Release 保存。
