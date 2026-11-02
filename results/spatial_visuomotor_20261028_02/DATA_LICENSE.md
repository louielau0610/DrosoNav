# 数据来源与许可

- `a1_public/` 的原生突触、柱标签和官方注释来自 Janelia FlyEM MaleCNS v1.0，[官方许可说明](https://male-cns.janelia.org/download/)为 CC BY 4.0；数据贡献者包括 HHMI Janelia、Cambridge、MRC LMB、Google Research 及其合作团队。LC4→DN 权重沿用项目的同版本缓存。
- Arthur Zhao 的 [Eyemap Archive](https://github.com/artxz/eyemap-archive) 数据采用 CC BY-SA 4.0，代码采用 MIT；原许可保存在 `sources/eyemap_archive_LICENSE`。本批复制的观看表，以及以其格点对应为依据生成的 `author_viewing_map_*`、`independent_grid_*`、`column_coordinates.csv` 和坐标定义，保留来源并按 CC BY-SA 4.0 分享。修改包括列名区分、来源标记和独立定向格点归一化；不声称重建了作者私有生成管线。
- `sources/` 中的 neuView、visual-system、visualpathways 和 connectome_interpreter 文件只作方法参考，未运行其完整管线；各自许可证随来源保存。Neuroglancer 格式说明的原许可证亦随附。
- 核心计算、刺激和结果的解释范围见 `report.md`。数据许可不改变本项目其它历史源码的许可。
