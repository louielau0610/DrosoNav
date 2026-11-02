# 执行记录

2026-10-29。用户限定本轮只进行动态碰撞测试。首先写入 collision_protocol.md、collision_config.json 与源码；6项新检查通过后，正式批次运行一次，退出码0。未运行旧科学批次或全仓测试，未调整已有视觉/连接参数。

运行环境使用 Windows 的 `py -3` 指向 Python312；系统 `python` 是 WindowsApps 入口，项目 .venv 没有可用的 Scripts/python.exe。本轮未安装依赖，使用已有 NumPy、SciPy 和 Matplotlib；没有使用 scikit-learn。历史入口所列的 independent_function_reorientation.md 和 frozen_routes.md 在本副本中缺失，参考现有 AGENTS、当前计划、源码和保存报告，不补造其内容。

命令（在工程主线根目录，PowerShell）：

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
py -3 -B -m unittest research.flynav_v01.test_collision -v
py -3 -B -m research.flynav_v01.collision_test --out results/flynav_collision_20261029_01
```

测试内容：连续时间接触/擦边/远离/零速度、独立成组划分和标签、透视扩张与深度遮挡、AP并列分数与操作点、训练集预处理和未知状态、标签改变不影响模型特征。6项全部通过。未重复未修改核心的既有10+7项检查。

正式处理320条视频、4160帧，训练128/验证64/测试128；8个确定性逻辑回归均收敛。保存实际源码、协议、配置、场景、逐视频特征与预测、任务头、指标、500次配对bootstrap的摘要及组件时间。示例图已查看。报告开头的研究判断在本批结果产生后补充，不修改原始预测或重跑模型。

这个任务是离线视频风险判断。没有机器人控制、LPLC2真实抑制网络重建、全脑SNN或额外机制干预。
