# MaleCNS · v37 神经避障

v37 根据目标方向、机身运动和逐对象障碍观测，直接输出纵向速度与偏航角速度。足式 Go2 用于 MuJoCo 训练验证，Go2-W 通过 MID-360 和里程计运行单静止障碍绕行与回线任务。导航网络和足式机身的运动策略各有一份权重。[导航权重](channel_competition/models/v37.pt) · [机身策略与来源](common/go2/sources.json)

## 从干净检出开始

使用 Python 3.12。在仓库根目录运行以下命令，检查网络能否重现首次 Go2-W 采集记录上的 209 次 v37 决策。

```sh
python -m pip install -e .
python -m channel_competition.go2w_field_verify deployment/first_trial
python -m unittest discover -s tests
```

## 运行入口

| 用途 | 命令 |
| --- | --- |
| 足式四墙避障 | `python -m channel_competition.simulate --output runs/four-walls` |
| 足式静动交错 | `python -m channel_competition.simulate --case channel_competition/data/crossing.json --output runs/crossing` |
| 复现 v37 最后一轮读出训练 | `python -m channel_competition.train --output runs/readout-fit` |
| 生成 Go2-W 安装包 | `python deployment/build.py --output dist/go2w-v37` |

实验命令使用新的输出目录。上述两例属于已见开发条件，选定权重分别在 27.56 秒和 44.84 秒无实际接触通过。Go2-W 回线结果来自实机检测驱动的运动学重放，首次实车运动使用的是 v21。[网络与训练数据](channel_competition/README.md) · [现场接入与部署](common/README.md) · [回线重放结果](channel_competition/evidence/go2w_v37_route_01.json)
