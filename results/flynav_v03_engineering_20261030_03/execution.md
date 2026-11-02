# 工程运行与复现

## 最终实现

`research/flynav_v03/engineer_vision.py`：10Hz四层Farneback、双向一致性、角速度补偿、图像暗球检测与因果跟踪。`.22m`尺寸先验和暗球外观是任务先验；没有读取真实障碍大小、位置或速度。

`engineer_candidates.py`：从视觉轨迹与合法机器人状态计算27条候选的运动学特征；`engineer_model.py`：Small/Bio共享48维GRU，学习危险与进展并输出动作。Bio额外分支使用真实LC4→DN读出，公共通路保持一致。`engineer_run.py`训练和推理调用同一观测处理，无在线教师或安全接管。

最终r0是每模型从头训练1600更新之后的首轮，不是旧BC。六个模型均有实际非零参数变化，权重、更新数、随机种子与逐步日志位于checkpoints、logs。

## 实际开发迭代

- `_01`：120专家世界/9852帧，Small/Bio各700步；24世界短训闭环仍只有12.5%到达，未当作成功。
- `_02`：240专家世界/19458帧＋240学生混合控制DAgger世界/19383帧，共38841帧。直接模仿特权动作与代价的预测策略仍不够好；Small种子41在24开发世界经DAgger后29.2%到达/62.5%碰撞，保留失败权重。
- `_03`：复用上述真实状态池，训练监督改为同观测视觉候选的危险分类与进展回归，原特权标签保留参照。三种子×Small/Bio，每模型1600步、合计9600步。输入、状态池、抽样与更新预算匹配。
- 非神经视觉预测基线用于开发检查：60世界90.0%到达、3.3%碰撞、6.7%超时。最终神经评分模型是在这类物理候选特征上学习，不宣称从图像端到端学出了物理模型。
- 先完成60新开发世界评价，冻结selected后才打开120新确认世界。旧BC在相同新世界实际运行，开发阶段种子41旧BC记录复用`_02`相同世界评价，未混用旧正式测试。

开发中修复了JSON数值序列化、路径拼接和日志参数变化统计中的变量覆盖问题；失败启动未记为完成模型。一次1200步开发训练在保存前失败，重新执行并完成1600步，未伪造失败作业的检查点。最终9600指六个交付模型的完成更新，不是所有开发尝试的总计算量。

## 复现最终固定池训练

从真实工程根目录运行，要求原连接组和历史前端资产仍可访问。固定池位于`results/flynav_v03_engineering_20261030_02/data`；复制不会产生额外训练世界或教师查询。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:PYTHONIOENCODING='utf-8'
py -3 -m pip install -r research/flynav_v03/requirements_engineering.txt
py -3 -B -m unittest research.flynav_v03.engineer_tests -v
py -3 -B -m research.flynav_v03.engineer_run init --out results/flynav_v03_engineering_reproduce
Copy-Item -LiteralPath results/flynav_v03_engineering_20261030_02/data -Destination results/flynav_v03_engineering_reproduce -Recurse -Force
py -3 -B -m research.flynav_v03.engineer_run train --out results/flynav_v03_engineering_reproduce --round 0 --updates 1600 --seeds 41 42 43
py -3 -B -m research.flynav_v03.engineer_run dev --out results/flynav_v03_engineering_reproduce --round 0 --count 60 --seeds 41 42 43 --old
py -3 -B -m research.flynav_v03.engineer_run freeze --out results/flynav_v03_engineering_reproduce --seeds 41 42 43
py -3 -B -m research.flynav_v03.engineer_run test --out results/flynav_v03_engineering_reproduce --round 0 --count 120 --seeds 41 42 43 --old
py -3 -B -m research.flynav_v03.engineer_report --out results/flynav_v03_engineering_reproduce
```

这是同一冻结基准的复现，不能当作新确认；新的工程调参批次必须分配新的开发和确认世界。

## 功能检查

已通过4像素移动、多尺度方向与覆盖、教师/控制状态接口、停车保持，以及纯旋转补偿检查。后续完整闭环直接检验神经动作与真实延迟、加速度、碰撞、到达和超时；未重跑历史LC4静态研究。

最终确认的实际完成状态以state.json、confirmation_summary.csv及report.md为准；确认开启后不再修改模型或选择参数。CSV/图直接来自真实轨迹，包含失败。全局统计独立单位为基础世界，不将三个种子或相邻帧当独立世界。

已实际完成1440确认回合、118901环境步，确认墙钟971.1秒（约16.2分钟），学生在线教师查询/接管0。Bio与Small均通过本轮工程门槛；后处理仅调整动态路线示例的展示条件和报告，不修改任何模型、前端或动作选择。训练曲线与最终路线图已查看，1440条唯一评价记录、联合终点、步数、六份权重与新报告链接核对通过。models/下提供便于加载的六份最终权重及model_manifest.json。
