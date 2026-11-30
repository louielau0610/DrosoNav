# DrosoNav 工作站与实机交接说明

> **进度更新（2026-11-30）**：912 参数 `DrosoNav`（`FlyNavCoreConfig(dynamic_v2=True)`）的 Gate 1（576/600 = 96.0%）、锁定盲测 `blind300`（8 方法 × 5 种子 = 40 终点，1,500 场/方法）、`0/100/200 ms` 3D 闭环时延扫频与单核 Pilot24 计时**已全部完成并经审计封版**（见 [STAGE1_SUMMARY.md](STAGE1_SUMMARY.md) 与 Release `drosonav-v2_2-blind300-final-2026-11-29`）。RSS 2027 Stage-1 6 页匿名稿已同步至 `DrosoNav-paper` 与 Overleaf。

---

## 1. 当前工作重点：Go2-W 真机闭环 Pilot（路线 C）

距离 RSS 2027 Stage-1 截稿（`2026-12-05 19:59 CST`）还有 5 天。本轮 Astra 与现场协作聚焦 **Go2-W PandarXT-16 极简真机闭环 Pilot**，硬截止线为 **`2026-12-02 22:00 CST`**（未跑顺即止损回退至现有零风险 Stage-1 终稿）：

1. **Phase 0（离线准备，不动真车）**：
   - 使用锁定 912 参数终模 `channel_competition/models/flynav_core/flynav_core_v2_s101.pt`，验证 `go2w_field_verify deployment/first_trial` 零误差与 85 项单元测试通过；
   - 补跑 912 参数核在旧 MID-360 25 工况运动学灵敏度扫描（`eval_go2w_sensitivity.py`）对比旧 905 参数核的时延表现；
   - 打包 Orin 部署包 `go2w_drosonav_912_xt16.tar.gz`（支持 `go2w_shadow.py --profile field-flynav-core`）。
2. **Phase 1（零运动静止影子联调）**：
   - 验证 PandarXT-16 实测流鲜度 `< 0.30 s`、策略单拍耗时 `< 2 ms`，手持纸箱在斜前方横穿（`w > 0`）与正后方贴近（`w ≈ 0`）下验证定向让行。
3. **Phase 2（仅在人工现场明确授权与急停就绪后执行，12–15 次连续试验）**：
   - `shifted_doorway`（4–5 次）、`oblique_crossing`（4–5 次）、`rear_pursuit`（4–5 次），全量连续记账，保存 `site.json`、`capture.jsonl`、`proposals.jsonl`、`drive.jsonl` 与 `outcome.json`。
4. **Phase 3（离线提取与回传）**：
   - 从真实 `capture.jsonl` 离线重算逐拍 `w / r / yield_turn`，并对 `S2/S3` 真实点云跑无风险的 `global_clamp` 影子反事实对照；
   - 输出 `hardware_pilot_summary.json`、`HARDWARE_PILOT_REPORT.md` 及代表性轨迹，上传 Release `drosonav-go2w-pilot-2026-12-02` 并在 Issue #2 通告。

---

## 2. 已归档的锁定训练与终审入口（供复现）

- 40 份终模训练与锁定 `blind300` 评测入口：[workstation/run_v2_queue.py](workstation/run_v2_queue.py)
- 完整终审与审计包 Release：[drosonav-v2_2-blind300-final-2026-11-29](https://github.com/louielau0610/DrosoNav/releases/tag/drosonav-v2_2-blind300-final-2026-11-29)
- 历史 905 参数基础电路交接分支与 Release：`workstation/rss-stage1-handoff` · `rss-stage1-final-2026-11-26`

## 3. 安全与冻结红线

- 严禁修改 `AGENTS.md` 规定的冻结基线与 `deployment/first_trial` 资产；
- 严禁自动执行 `git push`，严禁未经授权触发实机底盘运动；
- 代码、配置、文档、日志和交付物中禁止写入任何哈希值。
