# 独立诊断执行记录

2026-10-30。唯一目标是审查现有学习系统与机制归因条件，没有开始新的训练或闭环批次。

## 输入与范围

- 输入：`../flynav_v03_dynamic_dagger_20261030_02`正式报告、源码快照、每轮检查点、训练池与采集轨迹、验证及评价原记录；旧原专家池只读。
- 用户指定两份带副本名文档未定位，正式目录同主题原件已完整阅读；报告保留这一材料限制。
- 审计范围先记录于[scope.md](scope.md)，后补充既有案例的同图像对拒绝原因与终端接触对象分析。只读补充不产生新闭环成绩。
- 现用dynamic_run、dynamic_world、dagger_train、dagger_collect、features、model、world、dynamic_report与正式code副本逐字节一致。未改训练、前端、动作、教师或统计实现。

## 实际完成的计算

1. 聚合4320条验证记录，生成36组×5轮=180行；匹配144个分轮损失、73728条实际更新日志。按24世界配对，1000次重采样检查选中轮次；逐世界留一及两个规则敏感性均只读，不写回selected。
2. 读取1080份原采集轨迹和对应npz，校验按有效帧展平的标签顺序与真实查询顺序一致；分析103680新标签、启动支持、光流有效性、按episode内时间定位的已有碰撞前窗口。
3. 加载实际Bio/Small Curriculum三个种子的r0/r4，对全部已有训练池推理。共12个检查点、138240个有效标签位置预测；不是新增138240独立样本，不含新的参数拟合。
4. 按原种子、原池顺序重放采样器的1179648个共同抽样事件；原实验四架构共享同一采样序列，总计对应4718592训练抽样事件。仅索引/标签重放，没有执行优化器。保存每阶段不同标签支持和最大重复。
5. 从原状态重建固定三案例，214个ready帧的实际原策略动作全部一致；在这些状态离线调用教师214次，仅作解释，不进入训练或当时策略。另对同214图像对计算原光流的拒绝条件，未改变阈值。
6. 读取Bio Curriculum全部291条主测试碰撞轨迹（正确解析r0引用），按终点几何接触分类160静态、128含移动、3端点不重叠而未知。没有把端点未知填成移动或静态。
7. 三个Bio Curriculum selected与对应r0各32张量逐一相等。关键源码符号行号、报告数字与输出表做一次一致性检查。

新优化步数0；新增环境交互步数0；新增独立测试世界0。相同轨迹重渲染、保存状态上的教师标注和采样索引重放不计为新实验成绩。本轮未测新的因果干预效果，也没有生成被拒权重的主测试结果。

执行中读取CSV时发现UTF-8签名字段、接触统计最初未筛选main行，以及附表的PowerShell中文编码问题，均在本诊断目录内修正；正式原始数据未改。最终代码按utf-8-sig读取CSV、接触函数仅main，附表中文已更正。中断的接触统计未写出不完整结论。

## 可复现命令

从真实工程根目录`malecns_fusion_nav/malecns_fusion_nav`运行：

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:PYTHONIOENCODING='utf-8'
py -3 -B results/flynav_v03_diagnosis_20261030_01/audit.py selection collection checkpoints cases perception contacts actual_sampling
```

依赖原正式结果、原专家npz及已有连接组/前端资产。此命令只重算当前审计目录的CSV/JSON，不训练、不调用环境step、不改原实验。`report.md`是根据这些证据撰写的研究判断，不是自动产出的因果证明。

## 产物与代码定位

- [report.md](report.md)：完整中文报告、因果链、根因优先级、最多三个后续方案与go/no-go。
- [checkpoint_appendix.md](checkpoint_appendix.md)：全部架构/方案/种子r0–r4验证及损失。
- `audit.py`：selection聚合/选择敏感性；collection只读状态覆盖；checkpoints实际权重离线推理；cases确定性原轨迹观察还原；perception原LK拒绝条件；contacts原接触物体；actual_sampling原随机序列重放。
- CSV/JSON是报告每节链接的中间证据。没有合并到旧正式结果，旧结论继续按原协议解释。

代码入口起始行：`audit.py:28 selection`、`:66 collection`、`:128 checkpoints`、`:150 cases`、`:182 perception`、`:207 contacts`、`:220 actual_sampling`。辅助读写为`:14 read`、`:17 rows`、`:21 save`；职责局限于本次离线审计，不是新的研究训练API。

本轮仅增加分析产物并同步研究入口；正式网络和训练API未变，所以不重跑旧模型测试、LC4静态分析或固定LPLC2实验。
