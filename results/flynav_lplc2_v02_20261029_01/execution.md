# LPLC2 v0.2 执行与复现

2026-10-29，工程主线根目录。用户本次明确要求完整设计、实现和实验，取代上一轮仅测试范围。保留旧结果、LC4核/权重、视觉前端和投影；无全库下载、静态重跑、机器人控制。

## 实际阶段

1. 使用原论文开放全文核对LPLC2方向组织、反向抑制与非线性整合。浏览工具连接失败，Nature页面返回客户端挑战；转用Europe PMC的公开全文接口，确认文章PMC7457385。核读后只保留原理摘要、DOI/PMC链接，没有把下载的全文留在项目中。
2. 写入v02_config.json、v02_protocol.md和L0/L1/L2实现。运行初始6项新检查，全部通过；另外单独通过单机制回放等价和全局整流交互语义，共8项不同检查。共同支持规则补充后，只重跑相关匹配检查一次；未重复旧静态或核心测试。
3. 一次提取700组/1400条视频/35000帧，保存初始源码code/、特征features.npz和初始协议。旧128条测试视频只读重新渲染/编码作新模型参考，未运行旧训练脚本或修改旧结果。
4. 在测试指标产生前，发现global-rect消融的交互项仍含局部整流，修正为最后统一ReLU。仅重算该消融，初始数组不改；评价读取features_for_evaluation.npz及old_reference_features_for_evaluation.npz。修正源码在rectification_revision/。该带符号交互消融是操作移置试验，不是生物模型。其他机制输出没有重算。
5. 首次评价前固定主要/次要比较及跨局部机制共同支持规则；初始协议保存protocol_at_extraction.md，实际协议为根目录v02_protocol.md；实际评价源码在evaluation_code/。执行3视图×18模型×3种子共162配置，其中153次权重拟合、9个无神经权重训练的TTC配置。所有拟合正常收敛。未用测试挑结构或预算。
6. 1000次按独立测试组配对bootstrap。旧测试使用new-natural拟合模型和阈值，不重新拟合。保存全部分组终点预测及所有新/旧测试前缀分数。
7. 每类预定首个测试组的两条视频，共20条视频、480个有分数帧，对10个主模型做独立像素到分数回放，共4800帧次。使用第一训练种子；末帧分数与缓存一致。时延包括前端、分支、汇总、头，排除渲染/通信/启动建池。所有模型仍支付未裁剪VideoDualPath封装的成本。
8. 仅从保存结果生成报告/图。初次失败图标题边缘被裁，已调整布局重绘；没有重新训练或推理。共同覆盖320视频的分解是事后描述，只读取已保存预测，不替代全样本主终点。报告核心结论为本批结果产生后的人工研究解释。

## 命令

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:PYTHONIOENCODING='utf-8'
py -3 -B -m unittest research.flynav_v01.test_v02 -v
py -3 -B -m research.flynav_v01.v02_benchmark --stage extract --out results/flynav_lplc2_v02_20261029_01
py -3 -B -m research.flynav_v01.v02_correct_global --out results/flynav_lplc2_v02_20261029_01
py -3 -B -m research.flynav_v01.v02_benchmark --stage evaluate --out results/flynav_lplc2_v02_20261029_01
py -3 -B -m research.flynav_v01.v02_latency --out results/flynav_lplc2_v02_20261029_01
py -3 -B -m research.flynav_v01.v02_report --out results/flynav_lplc2_v02_20261029_01
```

已有目录拒绝再次extract；复现用新目录。上面的统一测试命令便于复现，本次实际执行为初始6项一次通过、之后2项各一次通过及一次相关匹配修正检查；未在最后机械重跑全套。代码/协议有阶段快照，应结合本记录区别初始消融与修正版。最终交付源码在delivery_code/，原快照保留。

## 主要文件

- scenes.json、old_reference_scenes.json：轨迹、分组、标签、接触时间。
- features_for_evaluation.npz：实际评价特征；features.npz：保留的初始提取。
- models/：162个模型/视图/种子状态及阈值。
- predictions.csv：全部模型的训练/验证/测试及旧测试终点预测。
- prefix_predictions.npz、warning.csv：测试前缀分数、捕获/提前量与负例任一报警。
- metrics.csv、summary.csv、comparisons.csv：三视图/旧参考、按条件和按组区间。
- availability.csv、availability_balance.csv：实际有效性及匹配平衡。
- complexity.csv、structural_complexity.csv、component_timing.npy、latency_frames.csv、latency.csv：学习规模、固定结构和实测时间。
- common_coverage_posthoc.csv：共同覆盖的事后描述；failures.csv及PNG：失败案例。

结论以report.md为准：L2整体优于L0，尚无局部抑制不可替代证据，人工空间模型更强；不自动进入闭环或追加追求阳性试验。

交付计数核对：1400条视频/700组，162个模型状态，1836条指标记录，233712条逐视频预测，36条配对比较，4800条实测帧时延。报告所引用的本地文件均存在；图已查看。没有在最后重新运行模型。
