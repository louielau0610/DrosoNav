# DrosoNav 工作约定

本仓库的导航策略是 [DrosoNav](channel_competition/flynav_core.py)，Python 类名为 `FlyNavCore`。训练、MuJoCo 仿真、ONNX 导出和离线回放入口见[模块说明](channel_competition/README.md)。

- 控制器仅接收因果观测。环境真值用于仿真推进、训练奖励与评价。
- 定稿权重只读。独立训练和评测写入新的 `runs/` 子目录。
- 在验证集或 `calibration100` 上选参。锁定后在 `heldout100` 上评测一次。五家族内分别重采样十个基础布局，保留镜像和训练种子，重复 10,000 次。净空使用 50 个配对布局均值的双侧 Wilcoxon 检验。
- 每台机器同一时间只运行一个 MuJoCo / OpenVINO 评测池，最多六个 worker。单核延迟计时在训练与其他高负载任务结束后单独执行。
- 区分足式仿真、旧机 MID-360 离线回放和新机 PandarXT-16 静态测量。实机动作需要单独授权。
- 禁止自动执行 `git push`。代码、日志及交付材料中禁止计算或记录哈希值。
