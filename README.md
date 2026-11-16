# MaleCNS：hΔK/PFG 启发的双群体避障网络

当前唯一主线是 **双群体网络直接决定前进、后退与转向**。导航中没有公共规划器、人工路线排序、PFL／PI 导航控制、动作否决或人工终点接管。当前训练好的网络、必要感知、Go2-W 仿真底座、评价和录像入口均随仓库提供。

“完全生物避障”指生物启发网络掌握完整导航决策权。定位与障碍跟踪仍是普通工程感知，身体使用冻结的预训练轮足策略及电机 PD；这些模块不决定避障路线。当前结果来自 MuJoCo 仿真，不涉及实机控制。

后续工作服务于论文研究：先探索能力，再比较 GRU／MLP 并依据结果改进网络，明确优势后开展论文级验证。安全成功率、样本效率、遮挡后行为延续、泛化和决策连续性均可形成研究方向，不提前锁定主张或最终结构，不以完整重训、严格统计和全套消融阻塞探索。具体安排见 [论文研究计划](channel_competition/README.md#论文研究计划)。

**已完成多障碍算法修改与重新训练，默认权重已更新。** 新网络采用状态相关的对象注意力、矩形形状输入、保留感觉梯度的群体率和更完整的释放通路，并扩展为 0–4 对象训练。相同种子的两、三、四障碍任务均安全完成；24 个配对开发任务的安全完成由 6/24 提高到 19/24。带终点薄墙的旧动态任务及部分边界条件仍失败，尚未建立结构优势证据。详见 [算法结果与剩余问题](channel_competition/README.md#多障碍算法修复与新主线权重)。

**加大场景后的新发现：当前网络仍不能完成强制连续换向。** 冻结同一 v3 权重，新增 14 个长障碍／交替开口开发任务：小障碍参照 2/2 安全、加长障碍 1/2 安全；八个要求场内交替通过的任务全部越界，两例加实体侧墙后均接触并跌倒。见 [连续换向探索](channel_competition/README.md#连续换向场景加难)；不能把此前简单布局上的成功外推为连续绕障能力。

**2026-11-16 已定位并修复四项输入／训练问题，连续换向策略仍未解决。** 修正了长墙中心漏检、形状尺度截断、代理穿墙后的目标收益及长时域反传失稳，19 项相关测试通过。相同八例中，仅修复输入和继续训练 120 次的候选都为 2/8 安全完成；候选的实体碰撞增至 6/8，未替换默认权重。此前 19/24 结果来自当时的输入接口，不能冒称本轮复验。定位、失败录像和下一步算法问题见 [长墙与连续换向问题定位](channel_competition/README.md#长墙与连续换向问题定位)。

**后续决策链诊断已找到具体的高敏感位置。** 第二道障碍进入网络并影响动作；候选侧墙状态中，±5 cm 横向观测扰动足以让转向翻向，局部敏感度约 77% 来自注意力重分配。清空 H 或强开释放门未纠正方向。新代理批次中候选交替任务仅完成 1/64，不能由总体代理指标推断已学会连续通过。本轮未训练或改动运行行为，证据范围及下一步修改入口见 [连续换向决策链诊断](channel_competition/README.md#连续换向决策链诊断)。

**已执行下一轮感觉通路修改，但候选未通过导航复测。** 新增 v5 可学习有界查询与矩形角点编码，完成镜像双障碍专项训练和分任务记录。旧失败状态的局部转向敏感度从 9.22 降到 1.06 rad/s/m；直接迁移和再训练 120 次的候选均为 0/8 安全到达，训练后仍停滞、摆动且有 5 例安全违反，未替换默认 v3。局部敏感度下降不等于闭环改善；下一处重点是绕行探索与跨障碍学习信号。见 [感觉通路修改与专项训练](channel_competition/README.md#感觉通路修改与专项训练)。

## 运行

Python 3.12；Windows 可将 `python` 换为 `.venv-go2/Scripts/python.exe`。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m channel_competition.bio_experiment --cases-file channel_competition/evidence/adaptive_navigation_01_cases.json --output channel_competition/results/run_01 --workers 4
```

默认加载 [当前 v3 网络](channel_competition/models/navigation.pt)，上面的命令复现 24 个已查看的开发任务。省略 `--cases-file` 时，命令行仍保留 reviewed_case 与 independent 两例的历史入口；当前模型在这两例上仍失败。输出目录必须尚不存在，不依赖旧人工控制器或本机历史实验数据。

```bash
python -m common.go2w.simulation_video channel_competition/results/run_01/bio_direct_static_count_2_s86100.npz --output channel_competition/results/run_01/videos/two_objects.mp4
python -m common.go2w.simulation_video channel_competition/results/run_01/bio_direct_static_count_3_s86100.npz --output channel_competition/results/run_01/videos/three_objects.mp4
```

录像重放已记录的完整关节状态，末尾追加 1 s 静帧，不再次执行控制。

## 到达定义与此前整理回归

**位置误差 < 5 cm 且平移速度 < 0.04 m/s，满足一次即到达**；没有朝向、角速度、航向置信度或持续停稳要求。速度阈值是数值零速容差。真实到达与观测确认分别记录，观测首次满足条件便结束回合；安全评价另查接触、足迹净空和倾斜。

2026-11-15 此前清理旧分支时，使用当时的旧权重和感知接口完成 2 个物理回合：

| 案例 | 首次真实到达 | 观测确认／结束 | 最小足迹净空 | 接触／安全违反 |
| --- | ---: | ---: | ---: | --- |
| reviewed_case | 15.68 s | 16.00 s | 0.0716 m | 无／无 |
| independent | 15.72 s | 16.04 s | 0.1327 m | 无／无 |

两例的位姿、观测、速度、神经指令、障碍位置及完整关节录像状态与整理前逐值相同，最大差异均为 0。该次目录整理通过 8 项测试，未训练或更换模型，并检查过安装包资源。详见 [历史整理回归](channel_competition/evidence/mainline_regression.json)。后续算法改进的模型、各次校验和完整失败记录见上面的算法结果。

这是已看案例的工程回归，不是新的独立验证或生物优势证明。历史实验存在其他条件下的净空违反，两个案例不能代表全部场景可靠。

## 项目结构

| 位置 | 职责 |
| --- | --- |
| [channel_competition](channel_competition/README.md) | 双群体网络、训练、物理运行与独立评价；包含当前权重及响应标定 |
| [common](common/README.md) | 定位、航向估计、障碍跟踪、世界／接触、到达观察器、身体执行与录像 |
| [tests](tests) | 神经因果依赖、指令直通、训练梯度、保持／释放、感知时序与到达判定 |

旧人工控制器、旧分支源码、测试和项目说明已从当前主线删除。历史数据和不再使用的平台资产仅在本地被忽略的 `results/pre_neural_archive` 中保留，不进入包或运行依赖；已提交过的旧代码可从 Git 历史追溯。

继续训练入口与网络原理见 [网络说明](channel_competition/README.md)。只在本页、网络 README 和公共实现 README 维护当前文档，不再维护平行旧项目说明。
