# MaleCNS 工作约定

## 唯一维护主线

当前唯一维护主线是 [FlyNavCore](channel_competition/flynav_core.py)。定稿权重统一放在 [models/flynav_core](channel_competition/models/flynav_core/)，正式统计证据统一放在 [evidence/flynav_core](channel_competition/evidence/flynav_core/)。新开发、训练和论文评测从[模块说明](channel_competition/README.md)所列入口开展。策略仅使用因果观测。环境真值用于环境推进、训练奖励与评价。

## 只读冻结范围

禁止对 v37、v37_region、v38 和经典规划基线开展新开发。以下文件的算法、参数和验收资产保持冻结，主线可以调用既有接口。

- `channel_competition/` 下的 `bio_navigation.py`、`fly_navigation.py`、`spatial_navigation.py`、`object_motion.py`、`crossing_choice.py`、`passage_intent.py`、`passage_recovery.py`、`region_readout.py`、`circuit_v38.py`、`classical_navigation.py`、`train.py`、`simulate.py`。
- `channel_competition/models/` 下的 `v37.pt`、`region_readout.pt`、`response.json`、`dynamic_mppi_parameters.json`，以及 `channel_competition/data/`、`deployment/` 和保留的 v37 现场标定。[四障碍标定](channel_competition/evidence/go2w_v37_region_02.json) · [单障碍回线记录](channel_competition/evidence/go2w_v37_route_01.json)
- `python -m channel_competition.go2w_field_verify deployment/first_trial` 是冻结的离线验收协议。209 帧主决策与 9 帧区域决策的前进、偏航误差均须为零。

## Git、实验输出与现场操作

- 严禁自动执行 `git push`，包括分支、标签和强制推送。远程发布由用户决定并操作。
- Git 追踪树保留 FlyNavCore 工程、测试、定稿权重、正式证据及冻结基线的必要依赖。运行输出写入被忽略的 `runs/` 或 `results/`。本地 `runs/paper_v3/` 是论文原始记录归档。
- Windows 下每次只运行一个 PyTorch/MuJoCo 多进程评测池，`--workers` 最大为 6。区分足式 MuJoCo、轮足离线回放、运动学闭环和实车记录。实机动作需用户单独明确授权。
- 代码、配置、文档、日志和交付物中禁止写入任何哈希值。校验与实际风险相称。
