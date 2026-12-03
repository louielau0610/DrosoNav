# DrosoNav RSS 2027 补充实验审查入口

本次比较以定稿的 912 参数 DrosoNav 为参照。新增方法统一归入 `supplementary_controlled_comparisons`。独立审查可以先核对协议与终点，再复核安全通过、净空和时延这三个不同指标。

| 审查内容 | 证据 |
|---|---|
| 结论、五种子差异和异常 | [总报告](PERFECT_SUMMARY.md) |
| 固定终点、布局、统计口径与原主确认结果 | [补充协议](supplement_protocol.json) · [冻结主结果及七项 Holm 校正](paper_primary.json) |
| 20 份 PPO 终点、15 份起点及验证 | [终点](t2_endpoints.json) · [随机初始化](t2_randinit_round0.json) · [BC 起点](t2_bc_only_startpoints.json) · [全轨迹学习曲线](learning_curves.json) · [pytest 日志](logs/pytest_final.log) · [完整性核验](final_validation.json) |
| 基线、簇自助法和配对净空检验 | [盲测与时延明细](t2_supplementary_blind300.json) · [开发集校准记录](planners/calibration.json) · [锁定参数](planners/locked.json) |
| 冻结消融与图 3 | [消融结果](t1_frozen_lesions_v2.json) · [机制案例与逐拍轨迹索引](t1_mechanism_cases_v2.json) · [图 3](paper/figures/fig_rss_mechanisms_combined.pdf) |
| 图 4、经典规划器与计算审计 | [Go2-W 25 个工况](t1_go2w_sensitivity_v2.json) · [时延扫描](t1_delay_extended.json) · [经典规划器](t1_classical_blind300.json) · [空载单核](t1_compute_v2.json) · [图 4](paper/figures/fig_rss_delay_transfer.pdf) |
| 实现和复核入口 | [冻结消融与案例选择](../../workstation/perfect_t1_analysis.py) · [训练与开发集锁参](../../workstation/perfect_tier2.py) · [统计实现](../../workstation/perfect_stats.py) · [新增单测](../../tests/test_perfect_supplement.py) |

审查时请保留四项影响结论的观测。

- 锁定 912p 在 blind300 通过 1,362/1,500。通过数最高的新增神经对照为 MaxPool GRU BC-only，1,259/1,500。补充比较使用未校正的经验 p 值。
- 五份 912p 在标称 Go2-W 运动学重放分别通过 11、6、4、6、2 场，每种子 11 场。标称 s101 的结果不能代表全部训练种子。
- 追加 PPO 后，小型 GRU 的 blind300 通过数从 1,106 升至 1,225，MaxPool GRU 则从 1,259 降至 804。归档保留全部固定末轮权重。
- 912p 的闭环单拍中位数为 1.019 ms，最大值为 70.676 ms。置换不变 GRU 的中位数为 0.855 ms。完整闭环和共享输入回放分别计时。

## 原始数据与重绘

[完整补充实验 Release](https://github.com/louielau0610/DrosoNav/releases/tag/drosonav-v2_2-rss-supplement-2026-12-03) 提供原始归档的 39 个连续字节分卷。文件名按三位数递增，精确字节数见[分卷清单](ARCHIVE_PARTS.json)。原主确认的输入可在[此前冻结的 blind300 Release](https://github.com/louielau0610/DrosoNav/releases/tag/drosonav-v2_2-blind300-final-2026-11-29)获取。部分原始回合元数据保留工作站绝对路径，拷贝后可用其中 `runs/drosonav_v2_2_perfect/` 后面的路径定位归档成员。

在空目录中使用有仓库读取权限的 GitHub 账号下载并还原原包。

```bash
gh release download drosonav-v2_2-rss-supplement-2026-12-03 --repo louielau0610/DrosoNav --pattern '*.tar.gz.part*'
cat DrosoNav-v2.2-RSS-Perfect-Supplement.tar.gz.part[0-9][0-9][0-9] > DrosoNav-v2.2-RSS-Perfect-Supplement.tar.gz
test "$(wc -c < DrosoNav-v2.2-RSS-Perfect-Supplement.tar.gz)" -eq 12972278521
tar -xzf DrosoNav-v2.2-RSS-Perfect-Supplement.tar.gz
python drosonav_v2_2_perfect/paper/scripts/render_rss.py
```

使用本分支的仓库检出副本时，也可直接运行 `python runs/drosonav_v2_2_perfect/paper/scripts/render_rss.py` 重绘四图两表。


## BC→PPO 标准微调学习率复现对照

两种 GRU 各自从同种子的既有 BC 权重出发。默认 PPO 的 Actor 基准学习率为 0.003，本次为 0.0003。本次前五轮按 0.2、0.4、0.6、0.8、1.0 倍热身，高 KL 触发的降温保留至后续轮次。Critic 沿用原余弦调度，所有终点固定为第 200 轮。每个终点均使用 3,276,800 个环境转移和 12,800 次 Adam 更新。学习率、热身和 KL 反馈在本次对照中同时改变。

历史 MaxPool s404、s505 首轮平均 KL 分别为 6.873、6.887，第二轮平均裁剪前梯度范数为 6.988、8.202。两者在第 8 轮首次验证均从 25/40 降为 0/40，实际用过的最高 Actor 学习率均为 0.003。

共核对 2,000 条逐轮优化记录。新调度下最高轮均 KL 为 0.02412，超过 0.04 并触发降温的轮次为 0。

| 架构 | PPO | blind300 | heldout100 | 相对 912p 的 Δ pp [95% CI] | 未校正经验 p | 配对净空 p |
|---|---|---|---|---|---|---|
| MaxPool 31,708p | 默认 | 804/1500 | 260/500 | -37.20 [-41.00, -33.27] | 9.999e-05 | 4.0501e-19 |
| MaxPool 31,708p | 微调 | 1318/1500 | 422/500 | -2.93 [-6.93, +1.13] | 0.15668 | 2.5412e-11 |
| GRU 1,219p | 默认 | 1225/1500 | 400/500 | -9.13 [-13.80, -4.33] | 9.999e-05 | 0.000136 |
| GRU 1,219p | 微调 | 1214/1500 | 398/500 | -9.87 [-14.53, -5.07] | 0.00019998 | 3.8514e-09 |


- `gru_m2_maxpool_large` 微调相对本架构默认 PPO 的通过率变化为 +34.27 pp，95% CI [+31.60, +37.00]，未校正双侧经验 p = 9.999e-05。
- `gru_m2_matched` 微调相对本架构默认 PPO 的通过率变化为 -0.73 pp，95% CI [-3.00, +1.33]，未校正双侧经验 p = 0.53275。


`gru_m2_maxpool_large` 的同种子 BC-only 起点为 1259/1,500，本次微调终点为 1318/1,500。
相对锁定 912p 的通过率差值区间跨零，本次比较无法确立总体通过率差异。

`gru_m2_matched` 的同种子 BC-only 起点为 1106/1,500，本次微调终点为 1214/1,500。

| 架构 | PPO | s101 /300 | s202 /300 | s303 /300 | s404 /300 | s505 /300 |
|---|---|---|---|---|---|---|
| MaxPool 31,708p | 默认 | 251 | 244 | 254 | 55 | 0 |
| MaxPool 31,708p | 微调 | 266 | 266 | 257 | 265 | 264 |
| GRU 1,219p | 默认 | 241 | 238 | 255 | 246 | 245 |
| GRU 1,219p | 微调 | 251 | 237 | 248 | 234 | 244 |


| 架构 | PPO | 偏移窄门 | 后追 | 折返弧线 | 密集交织 | 连续横穿 |
|---|---|---|---|---|---|---|
| MaxPool 31,708p | 默认 | 7/150 (4.7%) | 51/90 (56.7%) | 78/120 (65.0%) | 144/300 (48.0%) | 87/180 (48.3%) |
| MaxPool 31,708p | 微调 | 42/150 (28.0%) | 83/90 (92.2%) | 120/120 (100.0%) | 272/300 (90.7%) | 157/180 (87.2%) |
| GRU 1,219p | 默认 | 11/150 (7.3%) | 72/90 (80.0%) | 120/120 (100.0%) | 245/300 (81.7%) | 130/180 (72.2%) |
| GRU 1,219p | 微调 | 2/150 (1.3%) | 70/90 (77.8%) | 120/120 (100.0%) | 247/300 (82.3%) | 138/180 (76.7%) |


| 架构 | PPO | 0 ms /500 | 100 ms /500 | 200 ms /500 | 240 ms /500 | 300 ms /500 |
|---|---|---|---|---|---|---|
| MaxPool 31,708p | 默认 | 260 | 241 | 236 | 225 | 214 |
| MaxPool 31,708p | 微调 | 422 | 387 | 366 | 366 | 350 |
| GRU 1,219p | 默认 | 400 | 383 | 378 | 368 | 350 |
| GRU 1,219p | 微调 | 398 | 367 | 352 | 338 | 327 |


| MaxPool 种子 | PPO | 首轮 KL | 第 2 轮裁剪前梯度范数 | 第 8 轮 /40 | 第 200 轮 /40 |
|---|---|---|---|---|---|
| 404 | 默认 | 6.87285 | 6.988 | 0 | 4 |
| 404 | 微调 | 0.00551 | 2.217 | 29 | 29 |
| 505 | 默认 | 6.88671 | 8.202 | 0 | 0 |
| 505 | 微调 | 0.00492 | 2.457 | 23 | 31 |

[十份终模与原默认方法的逐种子平面验证曲线](bc_ppo_ft/planar_validation_curves.pdf)

逐布局统计和完整平面验证记录见[机器可读结果、逐种子曲线与全部失败计数](t2_bc_ppo_ft_blind300.json)。
