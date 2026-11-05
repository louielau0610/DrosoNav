"""Describe the registered capability probe; no additional physics or fitting."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def table(frame):
    fmt = lambda v: "—" if pd.isna(v) else (f"{v:.5f}" if isinstance(v, float) else str(v))
    return "| "+" | ".join(frame.columns)+" |\n|"+"---|"*len(frame.columns)+"\n"+"\n".join(
        "| "+" | ".join(fmt(v) for v in row)+" |" for row in frame.itertuples(index=False,name=None))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    args = parser.parse_args()
    root = Path(args.input)
    frame = pd.read_csv(root/"measurements.csv")
    complete = json.loads((root/"complete.json").read_text())
    stop = frame[frame.command=="stop"].copy()
    stop["near_rest"] = stop.near_rest_time.notna().astype(int)
    failed = stop[stop.near_rest==0]
    failed.to_csv(root/"stop_not_reached.csv",index=False)
    groups = ["method","condition"]
    stop_summary = stop.groupby(groups).agg(n=("source","size"),near_rest=("near_rest","sum"),
        speed_1p6_2=("fault_end_speed","mean"),speed_3p6_4=("released_end_speed","mean"),
        max_forward_4s=("max_forward_4s","mean"),response_onset=("response_onset","mean")).reset_index()
    turn_summary = frame[frame.command.isin(["left","right"])].groupby(groups+["command"]).agg(
        n=("source","size"),yaw_2s=("yaw_2s","mean"),arc_radius_1_2=("arc_radius_fault","mean"),
        response_onset=("response_onset","mean")).reset_index()
    seed_summary = frame.groupby(["method","seed","speed_target","condition","command"]).mean(numeric_only=True).reset_index()
    stop_summary.to_csv(root/"stop_summary.csv",index=False)
    turn_summary.to_csv(root/"turn_summary.csv",index=False)
    seed_summary.to_csv(root/"by_seed_speed_condition.csv",index=False)
    base = frame[frame.condition=="healthy"]
    paired = frame[frame.condition!="healthy"].merge(base,on=["source","command"],suffixes=("","_healthy"))
    for field in ("yaw_2s","forward_2s","max_forward_4s","fault_end_speed","released_end_speed"):
        paired[field+"_change"] = paired[field]-paired[field+"_healthy"]
    paired[["source","method","seed","speed_target","condition","command"]+
           [c for c in paired if c.endswith("_change")]].to_csv(root/"paired_changes.csv",index=False)
    conditions = ["healthy","prop_loss_0","prop_loss_2","brake_loss_0","brake_loss_2"]
    colors = dict(zip(conditions,["black","tab:blue","tab:cyan","tab:red","tab:orange"]))
    fig, axes = plt.subplots(3,2,figsize=(12,10),sharex=True)
    for row, method in enumerate(("closed_action","e5_current","heuristic")):
        sources = frame[frame.method==method].source.unique()
        for column, command in enumerate(("stop","left")):
            ax = axes[row,column]
            for condition in conditions:
                series=[]
                for source in sources:
                    with np.load(root/"raw"/source/f"{condition}_{command}.npz") as z:
                        states=z["after"]
                        values=(np.linalg.norm(states[:,6:8],axis=1) if command=="stop"
                                else np.unwrap(np.r_[z["before"][0,5],states[:,5]])[1:]-z["before"][0,5])
                        series.append(values)
                        t=z["time"]-3.
                values=np.asarray(series)
                ax.plot(t,values.mean(axis=0),color=colors[condition],label=condition)
                ax.fill_between(t,values.min(axis=0),values.max(axis=0),alpha=.08,color=colors[condition])
            ax.axvline(2.,color="gray",linestyle="--")
            if command=="stop": ax.axhline(.03,color="gray",linestyle=":")
            else: ax.axhline(.5,color="gray",linestyle=":")
            ax.set_title(f"{method}: {command}")
            ax.set_ylabel("Planar speed (m/s)" if command=="stop" else "Yaw change (rad)")
            ax.grid(alpha=.2)
            if row==2: ax.set_xlabel("Seconds after command; fault release at 2 s")
    axes[0,1].legend(fontsize=8,loc="lower right")
    fig.suptitle("Frozen controller response: mean and observed range over 8 source states (not CI)")
    fig.tight_layout()
    fig.savefig(root/"responses.png",dpi=160)
    plt.close(fig)
    text = f'''# 已执行预实验：冻结控制器的运动响应

2026-11-05。结论：当前接口可减速和转向，但零速度目标未建立可靠停车；没有验证 H1 的安全动作差异、H2 的最后安全时刻或 H3 的导航收益。依照运行前停止边界，本轮没有继续障碍比较。

## 真实命令与来源

仓库根目录执行；Python 为 `.venv-go2/Scripts/python.exe`。协议见 [运行前登记](pilot_protocol.md)。

```powershell
.\\.venv-go2\\Scripts\\python.exe -m research.dna_steering.go2.capability_probe --out research/dna_steering/capability_navigation/results/response_20261105_01 --workers 4
.\\.venv-go2\\Scripts\\python.exe -m research.dna_steering.go2.capability_analysis --input research/dna_steering/capability_navigation/results/response_20261105_01
```

新目录 `results/response_20261105_01/`；三个冻结执行方法，两个模型/干线来源3601、3602，映射E5 3501、3502和干线3301、3302。两速度目标0.14/0.20 m/s、两初相0/0.5是确定性网格；没有随机生成世界或使用旧确认场景。24源状态，每状态20配对分支。所有源状态仅在相同方法内部精确配对；不同控制器的源状态会不同，不能把跨控制器表解释为严格同状态的优劣检验。

实际完成 {complete['sources']} 源、{complete['branches']} 分支、{complete['simulated_seconds']:.2f} 模拟秒（含24秒站立、72秒健康起步），物理批次墙钟 {complete['wall_seconds']:.3f} 秒，4 CPU worker，无训练、无GPU。{complete['falls']} 条分支跌倒。分析时间未单独计时。

## 完整数据与计量

[全部480行测量](results/response_20261105_01/measurements.csv)、[逐来源/速度/条件](results/response_20261105_01/by_seed_speed_condition.csv)、[相对同源健康分支变化](results/response_20261105_01/paired_changes.csv)、[全部未达近静止条件的分支](results/response_20261105_01/stop_not_reached.csv)、[实际预算](results/response_20261105_01/complete.json)。原始轨迹在 `raw/<method>_<seed>_v<speed>_p<phase>/`：source.npz、initial.npz 和20个 condition_command.npz，全部保存；故障腿0/2分别为FL/FR。

每条轨迹 time 为执行后终点，before/observation/raw/target对应 time−0.02；after/filtered 对应该终点。body顺序 xyz、roll/pitch/yaw、机体系vx/vy/vz、机体系角速度。源与分支保留全部样本，无下采样。初始qpos/qvel逐支相等检查通过；复制沿用既有完整MuJoCo data及actor记忆接口。故障日程仅在环境生效。

“近静止”按机体系xy速度范数≤0.03 m/s连续10个20ms采样周期判定；不是碰撞安全阈值，也不是已验证的不变停车状态。机体系xy范数在机身倾斜时不严格等于世界水平速度，后续安全计量应同时使用世界轨迹占据。共120个零速度分支，达标 {int(stop.near_rest.sum())}，未达标 {len(failed)}；E6为0/40、E5为6/40、heuristic为3/40。短暂达标集中在推进损伤期；解除后仍有运动，不能解读为可靠停车。表中的4秒最大前向侵入距离不是制动距离。

时间指标回溯记录连续达标窗口的首样本：response_onset需再等4个采样间隔（0.08秒）才能确认，near_rest_time需再等9个间隔（0.18秒）；不能当成实时算法在窗口起点已经知道达标。near_rest_distance只计到该窗口起点，不含确认期和之后的漂移。响应起始使用同能力继续分支作离线反事实参照，该参照不提供给部署策略。

## 零速度命令：全部方法和条件

speed_1p6_2 / speed_3p6_4 是故障末/解除末0.4秒平均平面速度（m/s）；max_forward_4s 是相对命令时刻的最大前向投影（m）；response_onset 是相对同能力继续直行分支可检测响应起始（秒）。每行8状态，n不是独立随机试验数。

{table(stop_summary)}

E6健康零速分支4秒最大前向位移均值约0.159 m，前腿S通道损伤约0.268 m；这说明相同零速目标的实际侵入范围改变，尚不能说明障碍场景中最优动作改变。功能名brake_loss只表示S活动乘以剩余功能比例；它也改变步幅/推进，不能解释成真实制动器损坏。

## 转向：全部方法和条件

固定目标航向变化±0.50 rad，非角速度命令。yaw_2s 为2秒yaw变化（rad）；arc_radius_1_2 为1至2秒轨迹长度除以航向变化绝对值（m），不是最小转弯半径，目标接近时yaw率自然降低。response_onset以相对继续分支yaw率差超过0.05 rad/s持续0.10秒定义。

{table(turn_summary)}

![所有方法均值及观测范围](results/response_20261105_01/responses.png)

浅色带是8个确定性源状态的范围，不是置信区间。原始响应有步态振荡；末帧低于阈值与连续近静止不等价。图中右列只画预先固定的左转，右转全部数值和原始轨迹仍保存，没有按效果选择样例。

## 失败、限制和停止决定

零跌倒只支持本批短时姿态稳定。停止条件未满足是本批主要失败，不能用成功子集的0.56/0.58秒均值遮盖。source阶段没有障碍；没有碰撞率、到达率、不可恢复碰撞状态、预测器精度或规划器排名。

两来源、两速度和两初相不代表全部步态/故障，未测后腿、多腿、极限转向、持续yaw-rate、真实传感时延；零速超出原常速训练范围。两秒损伤后解除限制了持续故障停车推断。阈值响应时间混合身体惯性、控制反馈和滤波，不是硬件传输时延。没有对480分支或时间步做独立样本统计，也没有形成确认性区间。

已停止依赖停车保证的避障验证。下一轮先在冻结执行层上界定可靠的低速/保持占据范围，或验证一个明确的高层停步接口；若需要改控制层，应作为单独工程任务而非重启E7优化。随后才用新几何场景检查安全可行集合及动作代价差异。
'''
    (root.parents[1]/"pilot_results.md").write_text(text,encoding="utf-8")
    print(f"descriptive report saved; {len(frame)} branches; {len(failed)} stop criteria failures")


if __name__ == "__main__":
    main()
