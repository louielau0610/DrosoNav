# DrosoNav · RSS 2027 Stage-1 定稿汇总与交接

更新日期：2026-11-26（北京时间）。本项目正式名称统一为 **DrosoNav**（源自果蝇学名 *Drosophila*；PyTorch 核心类保留 `FlyNavCore` 以兼容全部已有权重）。

## 1. Stage-1 提交就绪状态

| 阶段 | 状态 | 核验结论 |
|---|---|---|
| Phase 0 环境与回归 | 已完成 | `workstation/rss-stage1-handoff` 75 项测试全过；Linux 独立回放 209 主决策 + 9 区域决策逐拍 `[0.0, 0.0]` |
| Phase 1 P1 队列训练 | 已完成 | 12 份终模（3 种子 × 4 组等预算对照）全部达到 130 轮 / 2,129,920 转移 / 8,320 更新 |
| Phase 2 Stage-1 论文 | 已完成（定稿） | IEEEtran 会议模板，**6 页（5 页正文 + 1 页参考文献）**，匿名、无页码、空作者元数据、0 错误 / 0 警告 / 0 overfull、全部字体嵌入 |
| Phase 3 P1 评测与计时 | 已完成 | 1,400 场 P1 heldout + 408 条空闲单核 Pilot24（60,786 拍），独立脚本 `checks/verify_p1.py --checkpoints` 复算 100% 一致 |
| Phase 4（Stage-2 计划） | 待执行 | 修复 C3BF-QP 松弛尺度与 ORCA 3D-LP、抗时延域随机化（0–250 ms）、扩容 `GRU+M2 (64)` 与 `Track-Attention+GRU+M2`、PandarXT-16 实机闭环 |

## 2. 本轮定稿核心升级要点

1. **名称全局统一为 `DrosoNav`**：修正论文标题、正文、表格、全部 4 张矢量图及仓库说明文档中的命名拼写，避免生物学词根混淆。
2. **重塑 RSS 顶会叙事结构**：去除正文堆砌数据，改为由物理悖论与机制洞见驱动；新增双面板 **Fig. 2**（左/上为 50 布局配对 95% 置信区间，下为 4 个关键子模式失效对比），直观揭示：
   - `GRU+M2`（78.0%）与 `CfC+M2`（79.0%）即使在共同通过回合也保持 `+105 / +78 mm` 更大净空，但在偏移窄门近乎完全超时停滞（`3/30`、`0/30` vs `DrosoNav 30/30`），在后方追击中因非方向性减速大量追尾（`1/18`、`8/18` vs `DrosoNav 17/18`）；
   - 无向让行重训（83.7%，唯一通过四项事后 Holm 校正 $p_{\text{adj}}=0.019$）虽修补了后追（`16/18`），却以密集混合交通崩塌 `-30 pp`（`33/60`，27 次碰撞）为代价；
   - 明确、诚实披露全部负结果与边界（`Linear PFL3` `273/300`、单关互抑 `273/300`、重训去瞬态读出 `264/300`、四项事后 Holm 校正结果、`GRU+M2`/`CfC+M2` 单核推理更快、以及离线回放与 PandarXT-16 在线闭环的差距）。
3. **版面与字体零瑕疵**：修复第 1 页公式 (1) 折行、消除第 5 页手动分页留白、为表 I 与图 2 重训行标注 `(retrained)`、统一表 III 小数位、防止第 6 页参考文献跨栏断开。

## 3. 独立复算命令

在解包后的 `DrosoNav-Stage1-Final-Package.zip` 目录中执行：

```bash
python checks/verify_p1.py --checkpoints
python paper/scripts/render_rss_p1.py --summary evidence/p1_summary.json --episodes-csv evidence/heldout_episodes.csv
python paper/scripts/render_rss_mechanism_heatmap.py --matrix evidence/mechanism_matrix.json --reference-csv evidence/heldout_episodes.csv
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

## 4. 下一步（Stage-2 工作站与实机路线）

- **抗时延域随机化（优先）**：在 `workstation/rss-stage1-handoff` 分支上训练 3 种子 `DrosoNav-DR` 与 `GRU-M2-DR`（注入 0–250 ms 观测/动作时延），评测 0/100/200/300 ms 退化曲线并验证 Go2-W `1.5×` 时延敏感度改善。
- **现代强基线补齐**：① 修复 `C3BF-QP` 屏障行/松弛罚尺度（`1e2–1e5`）与 `ORCA` 3D-LP 回退（仅在 `calibration100` 锁参）；② 增加验证集调参的 `GRU+M2-large (64)` 与置换不变 `Track-Attention + GRU+M2` 对照。
- **Go2-W（PandarXT-16）真机闭环**：将端到端管线 P95 延迟从 `217 ms` 压缩至 `<120 ms`，部署 `DrosoNav-DR` 完成窄门通行、动态行人横穿/折返与后方贴近追随三组真实物理在线闭环验证。
