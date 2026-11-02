# 正式批执行记录

2026-10-29，用户读取交接后明确要求推进实验，取代上一轮“只交核心、执行另交”的范围。本批按 `research/flynav_v03/formal_protocol.md` 执行，默认参数一次，未按测试成绩修改结构或搜索参数。

## 已执行与修正

- 独立新目录；历史静态 LC4、固定 LPLC2 与冒烟批保持原样。
- 完成12对训练区图像、三种子、六臂的条件化。初版新增 backward 对照只追加前置脉冲、未清除原配对脉冲，实际剂量错误；核查剂量后纠正。`conditioning/results_initial.csv` 原样保留，只有36条 backward 记录重算，保存 `results_backward_corrected.csv`，最终合并为 `results.csv`。paired 等其他五臂没有重跑或调参。
- 在线接触训练每种子120场景，记录实际执行命令的资格迹、终止接触脉冲和全部轨迹。第30场景与最终权重单独保存。状态以 training.csv 与 models/ 的实际文件为准。
- 每种子从相同归档共活动构建五臂控制；直接验证 paired 重现在线最终权重，以及 time_shifted 逐侧累计剂量相等。具体通过情况写入 replay_checks.json。
- LC4ScrambledReplay/MOMENTReplay 仅替换输入前四维重编码 KC，使用相同源动作、post和调制；明确属于固定源轨迹的表征干预。
- MatchedGradient 用相同 KC/动作支持、相同源接触事件的2秒折扣回报，32轮Adam；它共享数据和256可变系数，但时间信用分配、目标和重放次数不同。

## 复现命令

在正式工程根目录设置 OPENBLAS_NUM_THREADS=1、OMP_NUM_THREADS=1、PYTHONIOENCODING=utf-8，分别运行：

```
py -3 -B -m research.flynav_v03.formal --stage init --out results/<new_directory>
py -3 -B -m research.flynav_v03.formal --stage conditioning --out results/<new_directory>
py -3 -B -m research.flynav_v03.formal --stage train --out results/<new_directory>
py -3 -B -m research.flynav_v03.formal --stage evaluate --out results/<new_directory>
```

当前修正版 conditioning 直接产生正确 backward；上面的历史更正记录用于解释本次原始数组。前一步失败就停止后续阶段，不消费缺失权重继续运行。

## 时间与统计口径

两个CPU单线程作业并行推进神经批和多巴胺批；墙钟与逐帧时延包含主机竞争。渲染不进入 camera-array-to-command 时延，完整episode墙钟另列。三训练种子先在场景内平均，按独立基础场景配对bootstrap；重复控制轨迹不增加独立样本数。

正式评价与结论以最终 report.md、episodes.csv、summary.csv 和 comparisons.csv 为准，过程日志不提前宣告有效性。
