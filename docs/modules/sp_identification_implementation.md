# Go2 S/P动力学辨识实现索引

路径前缀research/dna_steering/go2/。原control.py/run.py/experiment.py与共享神经核心未修改；新增模块复用其中的Go2Plant、冻结es16模型及policy_activity。

| 定义起始位置 | 实际职责 |
|---|---|
| identification.py:33 save、:37 settings、:42 apply_environment | 新目录记录；电机tau/真实足滑动摩擦的独立实验参数 |
| identification.py:50 demand、:54 profiles | 658101系列新速度/方向任务及初相位，不复用旧已开测试 |
| identification.py:60 snapshot、:69 restore | 完整MjData与实际电机/低层/递归状态的配对复制与恢复 |
| identification.py:77 Observer、:79 __init__、:85 read | scratch被动前向、初始固定yaw坐标、每足力/全COM力矩/实际关节与足端测量 |
| identification.py:113 source_run | 真实暖机和6.4秒冻结闭环，保存原始高层活动磁带和两个时间窗状态 |
| identification.py:138 branch | 有界20ms脉冲或400ms偏置；tape与feedback两种延续，首周期2ms分辨率 |
| identification.py:158 directions、:169 bundle | 八单列及十跨腿组合；正负/基线完整时间序列NPZ及条件JSON |
| identification.py:195 archive_source、:203 job | 原闭环/完整integration状态归档；每模型/种子固定实验任务及必要续跑校验 |
| identification.py:236 initialize、:260 main | 新目录/协议/源码/数据schema（逐字段坐标说明）；init/pilot/run CLI和最多三物理工作进程 |
| identification_analysis.py:18 effect、:30 task_vector、:34 phase_label | 速度、平均加速度、每足力矩等读出；名义支撑半径统一任务尺度；计划相位类别 |
| identification_analysis.py:44 task_cost、:48 parse、:53 analyze | 只读原始分支，计算局部矩阵、边界标记、时间互补性与有界替代计划 |
| identification_analysis.py:171 summarize、:281 report_tables、:405 main | 相位/接触/矩阵/原语图、方向余弦、实际转角、环境和跨腿耦合、局部线性失效及CLI |
| identification_analysis.py:231 plot_actuation | 用保存的实际关节角重建身体坐标足位，展示目标—关节/电机—实际反力矩传递 |
| identification_analysis.py:257 replacement_report | 替代实际误差、失败案例及无界/有界可行范围差异，只读已存矩阵和轨迹 |
| identification_replacement.py:12 run、:60 main | 按固定计划重新生成相同真实起点，实际验证其它三腿替代；保存预测与实测残差/轨迹 |

raw/*.npz的frames维为锚点×延续模式×分支×时间×156测量通道；schema.json给出通道切片，JSON给出分支顺序/任务/环境。sources保存原闭环、活动磁带、完整mjSTATE_INTEGRATION及低层/递归状态；analysis为只读派生CSV/JSON/PNG；replacement为有界替代实际验证。原始和派生文件都位于新结果目录。

replacement的轴是预定目标×模式×三分支（弱FL基线、弱FL原脉冲、其它腿替代）×时间×156通道。field_frames明确区分起点yaw坐标的运动/力、世界足位、身体坐标足目标和关节坐标；不可直接将世界足位与身体目标相减。实际身体足位图使用保存的关节角经原模型运动学重建。分析依赖SciPy1.17.1，本机已存在，干净环境可安装identification_requirements.txt；不改变历史控制器依赖记录。

运行环境沿用.venv-go2，不新增仿真后端。主辨识需要原生MuJoCo CPU多分支；本任务不训练神经网络，不需要CUDA更新。实验命令与研究结果入口应见结果目录report_zh.md。设计边界见[原理](sp_identification_principles.md)，执行前协议见[协议](../../research/dna_steering/go2/identification_protocol.md)。
