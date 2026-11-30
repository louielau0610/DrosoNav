# DrosoNav · RSS 2027 Stage-1 定稿与统一进度汇总

更新日期：2026-11-30（北京时间）。本项目正式名称统一为 **DrosoNav**（源自果蝇属学名 *Drosophila*；PyTorch 核心类保留 `FlyNavCore` 以兼容全部已有权重）。当前全仓代码、定稿权重、终审证据与 RSS 2027 Stage-1 论文已全部统一至 **912 参数因子分解回路 + 锁定未见 `blind300` 终审**。

## 1. 当前总体状态

| 阶段 | 状态 | 核验结论 |
|---|---|---|
| Phase 0 环境与回归 | 已完成 | 85 项单元测试（含 14 项子测试）全过；Linux 独立回放 209 主决策 + 9 区域决策误差 `[0.0, 0.0]`；冻结与历史文件零改动 |
| Phase 1 开发门控（Gate 1） | 已完成 | `confirmatory200`（100 布局 × 3 种子 = 600 场）达到 **576/600（96.0%，207.7 mm 净空，`arc 48/48`、`cut_in 33/36`）**，14/14 门槛全项放行 |
| Phase 2 锁定盲测 `blind300` + 时延扫频 + 计时 | 已完成 | 8 方法 × 5 种子 = 40 份第 200 轮终点（3.28M 转移/种子）；`blind300`（150 独立布局、1,500 场/方法）**90.8% ± 1.0%**，全 3,000 场 **0 撞墙**；`0/100/200 ms` 闭环时延 **92.2% / 84.6% / 81.0%**；单核 Pilot24 中位 **1.02 ms** / P95 **1.47 ms** |
| Phase 3 RSS 2027 Stage-1 论文（5+1 页） | 已完成并双端同步 | `DrosoNav-paper` 与 Overleaf 同步：标题 `DrosoNav: Dynamic Legged Navigation with a 912-Parameter Drosophila-Inspired Circuit`，严格 **6 页（5 页正文 + 1 页参考文献）**、0 Error / 0 Warning / 0 Overfull、全篇统一斜体 *Drosophila* 与 `DrosoNav`（无版本号）、4 张重绘矢量图与 2 张主表全部由锁定 JSON 生成 |
| Phase 4 Go2-W 真机闭环 Pilot（路线 C） | 待执行（硬截止 12-02 22:00） | 在 PandarXT-16 Go2-W 上开展窄门 / 斜向横穿 / 后方追随三场景 12–15 次连续真机 Pilot 及同帧离线反事实对照；若 12-02 晚前未完成则保持现有零风险 Stage-1 终稿直接提交 |

## 2. 本轮升级核心突破（相对 2026-11-26 初版 905 参数结果）

1. **+7 参数换来代际跃升（905 → 912 部署参数，状态标量维持 81）**：
   - 在 `blind300` 上相对 905 参数基础电路（83.0% / 81.7 mm）提升 **`+7.8 pp`**（`p = 1e-4`），**全回合平均净空翻倍至 `165.2 mm`**（`p = 1.13e-18`，共通过配对 `+79.5 mm`），密集混合交通 `+21.9 pp`（62.8% → 84.7%），切入 `+19.6 pp`（53.7% → 73.3%）。
2. **锁定 7 项 Holm 压倒性击败 1.2k–31.7k 现代神经基线**：
   - `CfC+M2 (1.2k)` 77.4%、`GRU+M2 (1.2k)` 77.3%、`GRU+M2 large (30k)` 74.1%、`GRU+M2+MaxPool (32k)` 74.1%——全部落后 **13.4–16.7 pp**，锁定 Holm 全员 **`p = 0.0007`**（彻底消除原稿 4 项 Holm 仅 `p = 0.099` 的统计短板）。
3. **3D 闭环时延鲁棒性打通硬件瓶颈**：
   - 针对 Go2-W PandarXT-16 216–217 ms 实测延迟，在 3D MuJoCo 闭环时延扫频（500 场/方法）中实现 `0/100/200 ms` 全档第一（`92.2% / 84.6% / 81.0%`），在 `200 ms` 时领先 GRU/CfC `+9.6–12.8 pp`。
4. **因果解剖划定清晰科学边界**：
   - `No retreat/turn` 显著下跌 `-3.13 pp`（Holm `p = 0.013`，动态碰撞 `+40.2%`），`Undirected yield` 显著损失净空（`p = 0.0095`），而 `Single timescale` 在 `blind300` 上与完整回路无统计差异（91.6% vs 90.8%, `p = 0.398`），清晰证明性能来自**架构因子分解**而非盲目拟态。

## 3. 正式资产与复算入口

- 定稿 912 参数五种子权重：`channel_competition/models/flynav_core/flynav_core_v2_s{101..505}.pt`
- 锁定 `blind300` 终审证据：`channel_competition/evidence/flynav_core/v2_2_blind300/`
- 完整终审归档包：Release [drosonav-v2_2-blind300-final-2026-11-29](https://github.com/louielau0610/DrosoNav/releases/tag/drosonav-v2_2-blind300-final-2026-11-29)
- 论文源码与 Overleaf 协作库：[DrosoNav-paper](https://github.com/louielau0610/DrosoNav-paper)（一键重绘与编译：`scripts/render_rss.py` + `py -3 scripts/paper.py build`）
