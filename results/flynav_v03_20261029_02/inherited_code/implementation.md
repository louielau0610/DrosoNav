# 双通路核心：实现索引

## LPLC2-inspired v0.2 新增模块

本轮用户授权完整设计、700组新基准、三种子比较和消融。设计见[v02_design.md](v02_design.md)，实际预定方案见[v02_protocol.md](v02_protocol.md)。旧LC4及视觉核心未修改。下表路径均相对于`research/flynav_v01/`。

| 文件与起始行 | 责任 |
|---|---|
| `lplc2_v02.py:8 direction_channels`；`:15 LocalOpponent`；`:16 __init__` | 四方向场；固定局部臂、两段区域与稀疏兴奋/抑制池 |
| `lplc2_v02.py:51 reset`；`:55 pool`；`:59 filter` | 独立序列状态、缺失保持、有效支持上的均值与因果滤波 |
| `lplc2_v02.py:66 branch_score`；`:80 step`；`:107 step_selected` | L1/L2及机制消融；独立单模型时延回放 |
| `lplc2_v02.py:126 coarse_channels`；`:139 geometric_ttc`；`:156 ttc_bank` | 人工空间滤波输入与局部仿射TTC对照 |
| `v02_scenes.py:7 make_counterfactuals`；`:49 frames` | 700组成对轨迹、初始图像匹配、独立接触真值；复用原物理渲染 |
| `v02_learning.py:7 summary_prefix`；`:18 preprocess`；`:26 transform` | 因果汇总和训练统计 |
| `v02_learning.py:30 fit_linear`；`:50 predict_linear`；`:54 fit_spatial`；`:96 predict_spatial` | 三种子固定容量逻辑头和两滤波器人工模型 |
| `v02_benchmark.py:45 extract_one`；`:88 extract` | 共同图像提取、批前快照、旧测试只读参考 |
| `v02_benchmark.py:34 jsonable`；`:41 save_json` | NumPy状态到可复现JSON的转换和保存 |
| `v02_benchmark.py:134 make_view`；`:174 model_inputs`；`:197 distribution_rows` | natural/matched/perturbed干预、模型输入和有效性记录 |
| `v02_benchmark.py:207 predict_model`；`:213 evaluate`；`:296 bootstrap` | 训练/验证/测试边界，完整预测、前缀预警及按组配对区间 |
| `v02_correct_global.py:15 run` | 仅重算全局整流消融，保留初始数组，输出评价用修正版 |
| `v02_latency.py:19 restore`；`:24 run` | 预定20视频实际回放，像素到分数与缓存末分数核对 |
| `v02_report.py:26 run` | 仅用保存指标生成研究报告、图、失败案例与复杂度索引 |
| `test_v02.py:18 V02Checks` | 8项新机制/几何/匹配/梯度/回放检查；实际执行见批次execution.md |

命令均在工程根执行，PowerShell设置`OPENBLAS_NUM_THREADS=1`、`OMP_NUM_THREADS=1`、`PYTHONIOENCODING=utf-8`。先运行`py -3 -B -m research.flynav_v01.v02_benchmark --stage extract --out <新目录>`，再运行`py -3 -B -m research.flynav_v01.v02_correct_global --out <目录>`，然后对同一目录运行`v02_benchmark --stage evaluate`，最后运行`v02_latency --out <目录>`、`v02_report --out <目录>`（后三个同样加`py -3 -B -m research.flynav_v01.`前缀）。结果目录不覆盖历史批次。提取源码快照在`code/`，全局整流修正源码在`rectification_revision/`，评价前实际源码在`evaluation_code/`；实际协议保存在根目录，初始协议另存protocol_at_extraction.md。

## 动态碰撞测试新增实现（2026-10-29）

入口：`py -3 -B -m research.flynav_v01.collision_test --out <新结果目录>`。本批为`results/flynav_collision_20261029_01`；目录拒绝覆盖。协议`collision_protocol.md`和配置`collision_config.json`在结果前固定。未修改原有特征核心。

| 文件与起始行 | 职责 |
|---|---|
| `collision_scenes.py:5 contact_time`；`:19 label_scene` | 连续时间球体接触、任意物体接触标签 |
| `collision_scenes.py:26 make_scenes`；`:63 render_scene` | 成组场景及固定划分；相机光线与球/背景求交、深度遮挡、因果图像 |
| `collision_test.py:31 finite_mean`；`:39 direct_features` | 保留未知的均值；共同图像光流的12维直接基线 |
| `collision_test.py:52 summarize`；`:61 extract_scene` | 末帧/均值/有效性汇总；图像驱动各对照及MASK-only，记录提取时间 |
| `collision_test.py:113 fit_head`；`:138 predict` | 训练集填补/标准化及固定L2逻辑回归；独立预测 |
| `collision_test.py:143 average_precision`；`:155 choose_threshold`；`:167 metrics` | 并列分数AP、验证集操作点、覆盖与系统指标 |
| `collision_test.py:179 save_csv`；`:186 run` | 保存结果；运行前快照、固定批次、成组bootstrap与报告/示例图 |
| `test_collision.py:19 CollisionChecks` | 6项针对性测试，已通过；不重复既有核心测试 |

上述文件均位于`research/flynav_v01/`。逐视频输出见`features.npz`、`predictions.csv`，训练参数见`heads.json`，复杂度与组件时间分别见`complexity.csv`、`timing.csv`。结果解释见[报告](../../results/flynav_collision_20261029_01/report.md)，6项检查及正式单次执行见[执行记录](../../results/flynav_collision_20261029_01/execution.md)。

2026-10-29。工作目录为工程主线根。代码位于 `research/flynav_v01/`；没有导入生产控制器或旧实验运行入口。使用现有NumPy、SciPy及Matplotlib；共同图像阶段没有新增安装依赖。

## 实现位置

| 仓库相对路径与起始行 | 责任 |
|---|---|
| `research/flynav_v01/data.py:10`，`LC4SideData` | 同侧身份、柱轴、K/q、计数、BIO/历史SMOOTH及观看向量可用标记 |
| `research/flynav_v01/data.py:23`，`load_lc4` | 从正式b_01读取；按hex1/hex2连接grid元数据，检查轴与基本归一化；不拟合、不下载 |
| `research/flynav_v01/network.py:9`，`lc4_readout` | K乘法及BIO/SMOOTH/MOMENT/CONSTANT两特征读出 |
| `research/flynav_v01/network.py:35`，`RadialOpponent`；`:41`，`__init__` | 构造预定中心的单位径向模板及环形支持，记录窗口是否完整落在图像内 |
| `research/flynav_v01/network.py:67`，`RadialOpponent.forward` | 正负证据和拮抗输出、覆盖信息；空支持保留NaN/invalid |
| `research/flynav_v01/network.py:89`，`DualPathNetwork`；`:91`，`__init__` | 保存左右LC4数据和径向模板bank |
| `research/flynav_v01/network.py:95`，`DualPathNetwork.forward` | 拼接4+M特征，返回名字/有效性/active_mask和分支诊断；支持单分支消融 |
| `research/flynav_v01/diagnose.py:23`，`run` | 拒绝覆盖；先保存配置、源码、来源记录，再生成6种合成输入诊断、360条特征、CSV/PNG/报告 |

`diagnostic_config.json`固定实现诊断参数，不包含正式碰撞任务。`__init__.py`只声明范围，无初始化副作用。

## 测试位置

入口为 `py -3 -B -m unittest research.flynav_v01.test_core -v`。本轮一次运行10项，全部通过。通过包含“已知失败模式被正确记录”，不表示所有运动条件都能正确分类。

| `research/flynav_v01/test_core.py` 起始行 | 检查内容 |
|---|---|
| `:15`，`motion_fields` | 独立构造单位径向、反向、切向和平移场 |
| `:25`，`CoreChecks`；`:27`，`setUpClass`；`:30`，`bank` | 单次加载正式数据及诊断模板 |
| `:33`，`test_real_source_axes_and_missing_metadata` | 126个身份、左右轴及缺失观看向量 |
| `:41`，`test_impulse_and_uniform_lc4` | 单柱作用、均匀输入的DN相同响应、零输入空间矩 |
| `:52`，`test_linear_chain_is_exactly_replaceable` | LC4链与有效柱滤波器相等 |
| `:58`，`test_saved_smooth_and_mean_plus_moment` | 归档SMOOTH、均匀权重、保幅度MOMENT定义 |
| `:67`，`test_radial_motion_and_opponency` | 解析运动响应、去抑制变化及速度缩放 |
| `:77`，`test_multiple_centers_preserve_spatial_channels` | 多中心输出不提前汇总成全图标量 |
| `:83`，`test_asymmetric_visibility_exposes_false_positive` | 半侧可见平移的正输出，作为限制保留 |
| `:90`，`test_missing_flow_is_not_zero_evidence` | 无有效流是未知，不能伪装成无逼近 |
| `:99`，`test_fusion_and_branch_ablations` | 消融不改变另一分支，输出维度及有效性 |
| `:115`，`test_invalid_column_input_is_rejected` | 非有限或负柱活动不进入模型 |

## 输入输出契约

`load_lc4(source_root)`接收正式`b_01`，另依赖其父目录的`independent_grid_L.csv`与`independent_grid_R.csv`。来源完整路径见本轮manifest；不将cell q当像素坐标。

`DualPathNetwork.forward(columns, flow, valid_mask=None, variant='BIO', ablation='both')`中，`columns['L'/'R']`分别为867/875个非负柱信号；`flow`为H×W×2，顺序fx/fy，单位像素/秒。调用方负责从帧间位移换算单位。`valid_mask`表示光流有效性，不是生物观看向量标记。

`features`长度4+M，依次为左侧两特征、右侧两特征、M个径向分数。`valid`保留原始证据可用性；`active_mask`标记本消融启用的特征，屏蔽的0不是观测阴性。下游检查`valid[active_mask]`。`support_fraction`为图像内模板可用比例；`complete_support`还要求整个窗口在图像内。

原DualPathNetwork核心无状态；新VideoDualPath的编码器保存上一帧与掩码，需要跨场景reset。dt明确为两帧间秒数。没有额外膜时间滤波。

## 共同视频阶段实现

| 仓库相对路径与起始行 | 责任 |
|---|---|
| `research/flynav_v01/vision.py:6`，`VisualEncoder`；`:7`，`__init__` | 固定图像形状、局部窗口及质量阈值 |
| `research/flynav_v01/vision.py:17`，`reset` | 清空上一帧与掩码 |
| `research/flynav_v01/vision.py:21`，`step` | 两帧局部最小二乘流、单位换算、纹理/残差/位移/边界筛选及正扩张率 |
| `research/flynav_v01/projection.py:5`，`ColumnProjector`；`:6`，`__init__` | 按q建立显式双侧条带工程坐标 |
| `research/flynav_v01/projection.py:20`，`project` | 垂直均值、水平插值、有效支持归一化及覆盖比例 |
| `research/flynav_v01/pipeline.py:9`，`VideoDualPath`；`:10`，`__init__` | 装配共同编码器、投影及原双通路核心 |
| `research/flynav_v01/pipeline.py:17`，`reset`；`:20`，`step` | 因果图像入口；内部占位计算后将受缺失影响的活动/特征恢复为未知 |
| `research/flynav_v01/video_diagnostics.py:24`，`image_cases` | 固定种子的8种二维纹理序列，解析流独立返回供评价 |
| `research/flynav_v01/video_diagnostics.py:58`，`finite_mean` | 仅汇总已知数值，全未知保留None |
| `research/flynav_v01/video_diagnostics.py:63`，`plot_saved` | 从已存数组画图，无编码器或网络运算 |
| `research/flynav_v01/video_diagnostics.py:96`，`run` | 新目录保存配置/源码/来源，运行图像输入诊断并导出结果 |

`video_config.json`记录首版工程配置；详细公式、有效性及投影假设见[共同视频设计](shared_video_design.md)。当前13维输出为4个LC4侧读出加固定9中心径向分数。

## 共同视频测试与产物

`test_video.py:18`的texture提供独立合成纹理，`:23`的VideoChecks为测试类，`:25`的setUpClass加载正式数据，`:28`的encoder构造被测编码器。7项测试分别位于`:31`（单位与reset）、`:49`（低纹理/变暗）、`:62`（缺失边界）、`:71`（投影方向/常量/未知）、`:85`（共享帧与直接核心一致）、`:98`（整侧缺失不为零）、`:108`（图像/dt入口）。一次运行全部通过；没有重复已通过且未修改的旧核心测试。

结果在[flynav_shared_video_20261029_01](../../results/flynav_shared_video_20261029_01/report.md)：8序列×3帧对=24条图像指标，24×13=312条特征；diagnostic_arrays.npz保存图像、掩码、仅用于评估的真实流及末帧输出。NaN保留未知，CSV中对应为空。当前结果未训练模型或产生碰撞标签。

图仅做过一次颜色修正：从保存数组重绘未知区域，初版图和执行源码保留，修正版及绘图修订源码另存。最初CLI文件位置问题发生于执行前，科学诊断只执行一次。新代码位置及报告链接已核对。

## 实际产物

结果在 [results/flynav_dual_path_core_20261029_01/](../../results/flynav_dual_path_core_20261029_01/)，含config、manifest、源码副本、motion_responses.csv、features.csv、图和[报告](../../results/flynav_dual_path_core_20261029_01/report.md)。6条件×4读出×3消融×5特征，共360条记录。图已查看。

复现时保持归档源码在同样的 `research/flynav_v01/` 包布局中运行README命令，并使用新输出目录；`code/`是源码记录，不是可原地启动的独立包。没有采集生物数据、拟合权重、训练任务头或计算机器人指标。
