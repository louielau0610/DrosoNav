# DrosoNav 工作站交接 · 2026-11-26

> **进度更新（2026-11-26 晚）**：Phase 0–3（P1 全部 12 份终模训练、1,400 场 heldout、60,786 拍单核计时及 RSS 2027 Stage-1 6 页匿名定稿）已全部完成并经独立复算验真，详见 [STAGE1_SUMMARY.md](STAGE1_SUMMARY.md) 与 Release ss-stage1-final-2026-11-26。工作站下一阶段任务为 **Phase 4（C3BF-QP/ORCA 修复、0–250 ms 抗时延域随机化、GRU+M2-large 与 Track-Attention 对照）**。

**接手后的第一项训练是 P1 的 `flynav_core_retrain_undirected_yield_s303`。** s101 和 s202 的最终权重已经保存，队列会跳过两者。GitHub 私有仓库的 `workstation/rss-stage1-handoff` 分支包含训练代码、15 个定稿策略、冻结回放、仿真资产、测试与审计脚本。同一版本的 Release 提供续跑包和独立论文包。[下载资产](https://github.com/louielau0610/DrosoNav/releases/tag/rss-workstation-2026-11-26)

## 1. 在 Linux / A100 工作站恢复

以下命令从有该私有仓库读取权限的账户执行。保留示例的两层仓库目录，论文制图脚本按这个相对布局查找实验数据。训练只需第一个压缩包。

```bash
mkdir -p ~/MaleCNS/malecns_fusion_nav
cd ~/MaleCNS/malecns_fusion_nav
gh repo clone louielau0610/DrosoNav malecns_fusion_nav -- --branch workstation/rss-stage1-handoff
cd malecns_fusion_nav
gh release download rss-workstation-2026-11-26 --pattern rss-workstation-resume.zip --dir ..
python3.12 workstation/restore.py ../rss-workstation-resume.zip
```

恢复程序在新检出目录中解包，并将 P1 的模型目录、冻结检查点、逐回合轨迹和汇总索引重定位到当前工作站。预期显示 **342 个已完成回合**。只需恢复一次。后续停机重启，直接激活环境并重新运行训练命令即可。

| 随续跑包恢复的内容 | 已核实状态 |
|---|---|
| 无方向让行重训，s101 | 第 130 轮定稿，heldout100 完成 100 场，通过 84 场 |
| 同方法，s202 | 第 130 轮定稿，heldout100 已落盘 42 场，尚余 58 场 |
| 同方法，s303 | 最近可读权重为 `round_000.pt`。恢复时从第 1 轮开始。中断前的第 1–5 轮日志单存为 `ppo_before_resume.jsonl` |
| 历史 P1 几何对照 | ORCA、C3BF-QP 各 100 场；恢复包保留逐回合 JSON、NPZ 和决策轨迹 |
| 冻结比较数据 | paper_v3 的 heldout100 汇总与清单、P0 消融汇总，以及 Stage-1 本机审计报告、矩阵、算力表、锁参记录及复算脚本 |

装好 Python 3.12 和工作站 NVIDIA 驱动后，从仓库根目录执行。以下 CUDA wheel 对应本机已验证的 PyTorch 构建，工作站 GPU 可用性由实际设备检查确认。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[paper,paper-cpu]' pytest
python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
python -m pytest -q
python -m channel_competition.go2w_field_verify deployment/first_trial
```

交付基准为 75 项测试通过。冻结离线回放应报告 209 个主决策、9 个区域决策，两组前进和偏航最大绝对误差均为 `[0.0, 0.0]`。工作站环境与本机环境独立安装。[依赖声明](pyproject.toml) · [冻结范围](AGENTS.md)

## 2. 恢复 P1 训练和评测

在持久终端中从仓库根目录执行：

```bash
python -m channel_competition.rss_p1_run train
```

队列遍历四种方法与 101、202、303 三个种子，按最终模型文件跳过已完成项，并用 `--resume` 加载该种子最新的轮次权重、Adam 状态和训练曲线。剩余十个端点依次为无方向让行 s303、`gru_m2_matched` 三种子、`flynav_core_retrain_single_timescale` 三种子、`cfc_m2_matched` 三种子。每种子正式预算为 130 轮、2,129,920 次环境转移和 8,320 次优化器更新。当前方法的进度在 `runs/rss_supplement/p1/train_<方法>_s<种子>.log`，最终权重在 `runs/rss_supplement/p1/trained_models/`。[训练队列](channel_competition/rss_p1_run.py) · [PPO 训练器](channel_competition/train_e2e.py)

十二份最终权重齐全后，依次运行：

```bash
python -m workstation.finish_p1 heldout
CPU=$(python -c 'import os; print(min(os.sched_getaffinity(0)))')
taskset -c "$CPU" python -m workstation.finish_p1 timing
```

第一条命令只启动一个 6-worker OpenVINO 评测池，复用已有 342 场。四种学习方法共需 1,200 场，首次恢复后还需新增 **1,058 场**；两种历史几何对照继续使用已有的 200 场。第二条命令将 Pilot24 的所有方法轮换绑定到同一逻辑 CPU，并记录实际绑核。示例取进程分配到的首个 CPU；异构 CPU 主机应将 `CPU` 设为已分配的性能核编号。单核计时使用与 P1 原始回合一致的几何实现。Stage-1 校准后的修复版有独立的结果表。Windows 工作站可直接运行第二条 Python 命令，由计时器选择性能核。[收口入口](workstation/finish_p1.py) · [单核计时](channel_competition/paper_latency.py)

收口后检查 `runs/rss_supplement/p1/p1_summary.json` 的 `status` 为 `complete`，并查看同目录的 `report.md` 和 `cpu_latency.json`。对照 P0 和 paper_v3 时保留五家族、50 个基础布局及其镜像配对。

## 3. 已有证据与下一步研究判断

| 问题 | 已有结果 | 写作或后续实验的依据 |
|---|---|---|
| 瞬态转向 | 三种子 Full 271/300，移除瞬态转向 262/300；差 −3.00 pp，95% 布局区间 [−5.67, −0.33] | 用 P1 的同预算重训区分冻结干预与重新学习后的表现 |
| PFL3 与 DNa01 | PFL3 线性化、单独关闭互抑各 273/300。去意图并关闭互抑 260/300；关闭自激的 s101 为 91/100 | 单独移除 PFL3、互抑均未观察到总体通过率下降；组合效应需看家族和种子 |
| 算力公平性 | 单核均值，DrosoNav 1.17 ms，MPPI 384 NumPy 102 ms、OpenVINO FP32 24.2 ms、TorchScript FP64 48.2 ms | FP32 得分和动作超出绝对误差门槛。数值通过的编译对照是 FP64；这里的延迟来自每法 360 拍的 Pilot24 共享观测窗口 |
| 几何基线 | 修复版 ORCA 54/100，历史版 48/100。修复版 C3BF-QP 全部 24,542 拍可解、94.17% 拍触发松弛，通过数仍为 18/100 | C3BF 超时从 58 降至 6，碰撞从 20 升至 73。后续标为新实验，仅在 calibration100 选参并重新锁定 |

恢复包中的 `runs/rss_supplement/local_audit/report.md` 是 Stage-1 读数入口。三份机器可读结果为 `mechanism_matrix.json`、`compute_fairness.json` 和 `baselines_fair.json`。原始清单 `file_inventory.txt` 描述本机完整审计归档。重新分析所有轨迹或重跑 MPPI 的归档状态对照时，还需要原机的大型轨迹目录。完整历史迁移包保存在原机 `D:\MaleCNS\migration_bundle\MaleCNS_workstation_essential.tar.gz`。独立复现或新增训练应另取输出目录；定稿权重、P0、已发表原始记录及既有审计结果继续只读。

## 4. 继续论文

```bash
gh release download rss-workstation-2026-11-26 --pattern rss-manuscript.zip --dir ../..
python -m zipfile -e ../../rss-manuscript.zip ../..
```

打开 `~/MaleCNS/paper_rss/main.tex`。独立包包含 LaTeX 源码、参考文献、现有 PDF、图表和生成脚本。下一步先把上述 Stage-1 结果写入机制和算力段落，P1 的重训结果等完整三种子后再更新。PandarXT-16 静态联调、历史 Go2-W 离线回放和足式 MuJoCo 分别报告；任何实机运动需另行授权。