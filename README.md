# S/P神经运动原语：三维Go2研究

唯一基线是DNa02/DNg13功能分工启发的S/P原语，运行于自由基座、12关节与接触动力学的MuJoCo Go2仿真。

当前问题是如何依据相位、实际执行效果与身体状态协调有界原语招募。已有控制比较、作用辨识及TER最小机制原型；完整TER闭环训练尚未完成。

按需阅读：

- [项目概览](docs/project_overview.md)
- [Go2运行与复现](research/dna_steering/go2/README.md)
- [S/P动力学报告](research/dna_steering/results/go2_sp_identification_20261103_01/report_zh.md)
- [新架构研究与数学规格](research/dna_steering/temporal_recruitment_research_20261103.md)
- [一手文献](research/dna_steering/temporal_recruitment_sources_20261103.md)

Python3.12；MuJoCo物理使用CPU，Torch训练可用CUDA。克隆需要Git LFS获取模型与轨迹：

```powershell
git lfs install
git clone https://github.com/louielau0610/malecns-fusion-nav.git
cd malecns-fusion-nav
git lfs pull
py -3.12 -m venv .venv-go2
.\.venv-go2\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-go2\Scripts\python.exe -m research.dna_steering.go2.run ik
```

旧方向仅有一份[冻结摘要](docs/frozen_directions.md)，默认无需阅读；当前工作树不包含旧项目执行代码或完整旧报告。
