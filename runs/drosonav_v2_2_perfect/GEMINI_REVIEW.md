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

