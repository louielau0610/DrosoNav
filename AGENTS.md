# DrosoNav 工作约定

本仓库的导航策略是 **DrosoNav**（[flynav_core.py](channel_competition/flynav_core.py)，Python 类名为 `FlyNavCore`，完整部署含 **912 个参数、6 个显式递归张量 / 81 个状态标量**）。训练、MuJoCo 仿真、ONNX 导出和离线回放入口见[模块说明](channel_competition/README.md)。

- 控制器仅接收因果观测。环境真值用于仿真推进、训练奖励与评价。
- 定稿权重（`flynav_core_v2_s101..s505.pt` 及只读对照权重 `flynav_core_s101..s303.pt`）只读。独立训练和评测写入新的 `runs/` 子目录。
- 开发与门控在 `confirmatory200` / 验证集上完成；锁定后在未见 `blind300`（3 个全新布局种子、150 个基础布局 × 2 镜像 × 5 种子 = 1,500 场/方法）上一次性评测，采用五家族分层布局簇自助法（10,000 次重采样）与预注册 7 项 Holm 校正，净空采用 150 个配对布局均值的双侧 Wilcoxon 检验。
- 每台机器同一时间只运行一个 MuJoCo / OpenVINO 评测池，最多六个 worker。单核延迟计时在训练与其他高负载任务结束后单独执行。
- 区分足式仿真、旧机 MID-360 离线回放、新机 PandarXT-16 静态测量与真机闭环试验。实机运动需单独明确授权。
- 禁止自动执行 `git push`。代码、日志及交付材料中禁止计算或记录哈希值。
