# MaleCNS · v37 神经避障

v37 根据目标方向、机身运动和逐对象障碍观测，直接输出纵向速度与偏航角速度。足式 Go2 用于 MuJoCo 训练验证。Go2-W 通过 MID-360 和里程计运行导航，单障碍配置负责绕行后回线，四静态障碍区域配置另加载一份训练过的动作读出。[导航权重](channel_competition/models/v37.pt) · [区域读出权重](channel_competition/models/region_readout.pt) · [足式机身策略](common/go2/sources.json)

## 从干净检出开始

使用 Python 3.12。在仓库根目录运行以下命令，核对单障碍采集中的 209 次 v37 决策和四障碍采集片段中的 9 次区域决策。

```sh
python -m pip install -e .
python -m channel_competition.go2w_field_verify deployment/first_trial
python -m unittest discover -s tests
```

## 运行入口

最新冻结实验比较了何时结束让行。普通逐对象滤波器在七个共同前缀上复现了原版首次持续前进的时刻，误差均在 0.1 秒内。切断新证据后出现两次横穿接触，一次提前启动，另一次首次启动时间相同、折返时减速不足。[解除让行与再次减速](channel_competition/README.md#解除让行与再次减速) · [上轮的单次让行记忆交换](channel_competition/README.md#横穿对象的让行记忆何时影响动作)

冻结 v37 的机制研究发现，局部方向竞争会削弱纠偏驱动，纵向响应还取决于平均方向。有界合向量在两个镜像竞争通道中改变了转向和车体运动。普通函数近似了局部读出；解除其强度衰减后，两个既有静止障碍超时仍然出现。[方向群体、动作通路与配对结果](channel_competition/README.md#局部方向群体怎样影响转向与纵向运动) · [此前的释放门实验](channel_competition/README.md#冻结回路的机制实验)

| 用途 | 命令 |
| --- | --- |
| 足式四墙避障 | `python -m channel_competition.simulate --output runs/four-walls` |
| 足式静动交错 | `python -m channel_competition.simulate --case channel_competition/data/crossing.json --output runs/crossing` |
| 复现 v37 最后一轮读出训练 | `python -m channel_competition.train --output runs/readout-fit` |
| 生成 Go2-W 安装包 | `python deployment/build.py --output dist/go2w-v37` |

实验命令使用新的输出目录。上述两例属于已见开发条件，选定权重分别在 27.56 秒和 44.84 秒无实际接触通过。Go2-W 回线结果来自实机检测驱动的运动学重放，首次实车运动使用的是 v21。[网络与训练数据](channel_competition/README.md) · [现场接入与部署](common/README.md) · [回线重放结果](channel_competition/evidence/go2w_v37_route_01.json)

Go2-W 四静态障碍修复版 `go2w_v37_region_02` 已归档。同一次实机采集重建的 11 个有效起点，原增益标定版通过 6 个，修复版通过 11 个。另一个起点已与估计轮廓重叠。实车复测仍待进行。[逐条件结果](channel_competition/evidence/go2w_v37_region_02.json) · [复跑与续训材料](channel_competition/README.md#四静态障碍区域读出) · [现场配置](common/README.md#四障碍区域配置)
