# MaleCNS 身份核实与连接准入

2026-10-30 从[官方公开下载入口](https://male-cns.janelia.org/download/)取得 v1.0 原始注释文件（14,483,314 字节），保存于本目录。精确匹配 `type` 得到下列身份：

| 原始类型 | bodyId | somaSide | instance |
|---|---:|---|---|
| DNa01 | 10442 | L | DNa01(VES006)_L |
| DNa01 | 10760 | R | DNa01(VES006)_R |
| DNa02 | 523769 | L | DNa02_L |
| DNa02 | 10360 | R | DNa02_R |

完整 42 个 DNa01/DNa02/DNa03/PFL2/PFL3 标注见 [manifest](official_mapping_20261030/connectome_manifest.csv)。`somaSide` 是胞体侧别，不自动等于轴突投射侧或行为方向。官方文件中的 DNa02 `statusLabel` 为 Prelim Roughly traced，DNa01 为 Roughly traced；二者 `status` 为 Traced。身份可按官方类型定位，但不能由此假定全部连接已完整重建。

特别注意命名冲突：11563、512071 的官方类型是 `DNae001`，旧 `hemibrainType` 却为 `DNa01`；已输出 [alias_ambiguities.csv](official_mapping_20261030/alias_ambiguities.csv)。不能把这些细胞并入官方 DNa01/VES006 对，更不能未经匹配宣称它们就是电生理中同一遗传靶标。跨性别/跨图谱生理对应仍需形态及遗传证据。

一次小范围 neuPrint 请求返回 **HTTP 401**，原查询与失败见 [query_status.json](query_20261030_01/query_status.json) 和 [queries.json](query_20261030_01/queries.json)。因此本轮没有独立提取完整一阶邻接、二阶 PFL 路径或带可信度递质表；官方注释文件本身不含递质数据，manifest 中标记 unknown。

仓库 `connectome/malecns_subgraph.json` 存有相同四个 ID 及局部边，但属于旧的选型子图，本轮不将它当作新提取的完整邻接或生理靶标确认。未生成虚构的子图、突触权重或符号。

**唯一数据阻断是新邻接接口需认证。实际替代已执行：官方公开注释核实身份，控制实验保持 Level A 文献机制，不导入任何 MaleCNS 权重。** 后续可用有效 neuPrint 访问重跑提取器至新的输出目录，或单独解析公开连接数据；当前不下载全量大表、不做连接组拓扑消融。
