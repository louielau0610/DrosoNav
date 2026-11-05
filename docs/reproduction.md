# 环境与按需复现

本指南用于准备当前能力导航主线的阅读、冻结执行器和已有预实验分析环境。研究入口见[当前主线](current_mainline.md)与[能力导航目录](../research/dna_steering/capability_navigation/README.md)。

**浏览已有报告、汇总表和图片不需要下载模型或原始轨迹，也不需要运行 Python。** 准备运行环境时，使用 Python 3.12；仓库的 `pyproject.toml` 固定了依赖版本。

## 1. 克隆时跳过 LFS 自动下载

先安装 Git 和 Git LFS，并确保当前 Git 账户能够访问此私有仓库。以下命令保留普通 Git 文件及 LFS 指针，后续再按需获取对应资源，避免克隆时下载全部历史实验轨迹。

### Windows：PowerShell

```powershell
git lfs install
$env:GIT_LFS_SKIP_SMUDGE = "1"
git clone https://github.com/louielau0610/malecns-fusion-nav.git
Remove-Item Env:GIT_LFS_SKIP_SMUDGE
Set-Location malecns-fusion-nav
```

### Linux 或 macOS

```bash
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/louielau0610/malecns-fusion-nav.git
cd malecns-fusion-nav
```

下面的命令都从仓库根目录执行。通过网页下载的源码压缩包没有 Git 仓库信息，不能用于 `git lfs pull`；下载助手的 `--list` 功能仍可使用。

## 2. 创建 Python 3.12 环境

### Windows：PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

### Linux 或 macOS

```bash
python3.12 -m venv .venv
./.venv/bin/python -m pip install -e .
```

无需激活环境，直接调用对应解释器即可。`pip install -e .` 安装项目及其固定依赖；不需要另外重复安装 `requirements.txt`。下载助手只使用 Python 标准库，因此查看清单和获取 LFS 文件也可以在安装科学计算依赖之前进行。

当前冻结执行器虽然使用 NumPy 前向计算，源码导入仍经过 `e0_models.py`、`e2_models.py` 和适配模块，因此保留 PyTorch 依赖。`e1_train.py`、`e2_train.py` 中的共享常量也被运行模块导入；这些导入本身不会启动训练。

## 3. 先查看清单，再按需下载

下载助手为 [scripts/fetch_mainline_assets.py](../scripts/fetch_mainline_assets.py)。默认配置是 `runtime`。

| 配置 | 精确范围 | 文件数 | 何时需要 |
|---|---|---:|---|
| `runtime` | 两来源的 E6 决策头、E5 决策头和 E3 干线 | 6 | 当前登记来源 3601、3602 的冻结执行环境 |
| `runtime-all` | 同三类模型的完整五来源 | 15 | 后续明确需要使用已有五来源时 |
| `pilot-analysis` | 当前响应预实验中分析器读取的 `stop`、`left` 轨迹 | 240 | 明确决定重新分析或重画已有预实验时 |

`--list` 每行输出一个精确路径，不运行 Git、不访问网络、不读取原始轨迹。实际下载通过参数列表调用 `git lfs pull`，使用明确的 `--include` 清单及空的 `--exclude`，最多每批 64 个路径，以兼容 Windows 命令行长度。助手不会启动探针、训练或分析，也不会下载其他历史批次。

### Windows：PowerShell

```powershell
.\.venv\Scripts\python.exe scripts/fetch_mainline_assets.py --profile runtime --list
.\.venv\Scripts\python.exe scripts/fetch_mainline_assets.py --profile runtime
```

### Linux 或 macOS

```bash
./.venv/bin/python scripts/fetch_mainline_assets.py --profile runtime --list
./.venv/bin/python scripts/fetch_mainline_assets.py --profile runtime
```

需要其他配置时，将上面两条命令中的 `runtime` 一并替换为 `runtime-all` 或 `pilot-analysis`。只阅读结果时，到浏览报告这一步即可；不必运行下载命令。后续更新仓库时如仍需保持按需下载，可对 `git pull` 同样设置 `GIT_LFS_SKIP_SMUDGE=1`。

## 4. 冻结执行器为何需要这六个模型

当前响应探针使用 `closed_action`、`e5_current` 和 `heuristic` 三种方法。其固定来源映射为：

| 探针来源 | E6 决策头 | E5 `current` 决策头 | E3 `functional_ff_adapted` 干线 |
|---|---|---|---|
| 3601 | `3601.npz` | `3501.npz` | `3301/adapted.npz` |
| 3602 | `3602.npz` | `3502.npz` | `3302/adapted.npz` |

三类模型的目录分别是：

```text
research/dna_steering/results/go2_e6_frozen_study_20261104_01/models/closed_action/
research/dna_steering/results/go2_e5_frozen_study_20261104_01/models/current/
research/dna_steering/results/go2_e3_recovery_adaptation_study_20261104_01/models/functional_ff_adapted/
```

E6 的现有构造器会先加载 E5 决策头，再替换为 E6 权重，因此 E5 文件仍是运行依赖。E3 的 `adapted.npz` 已包含完整干线权重；以上三个方法不读取 E2 的 `closed_12.npz`。来源 3603–3605 按相同规则对应 E5 3503–3505、E3 3303–3305。

以下资源是普通 Git 文件，正常克隆已经包含，下载助手无需另外处理：

- 相位校准：`research/dna_steering/results/go2_e3_phase_calibration_20261104_01/calibration.json`。
- 物理模型：`research/dna_steering/go2/assets/go2.xml`。
- 可视化网格：`research/dna_steering/go2/assets/assets/*.obj`，以及同目录树内的许可证和来源说明。

这些文件仍需保留。非可视化物理运行会移除视觉网格定义，渲染和重放则会使用网格资源。模型清单的依据是 `capability_probe.py`、`e6_control.py`、`e5_control.py`、`e3_adaptation.py` 和 `e4_probe.py` 中的实际加载链。

## 5. 重新分析已有预实验

当前预实验位于：

```text
research/dna_steering/capability_navigation/results/response_20261105_01/
```

`capability_analysis.py` 读取普通 Git 文件 `measurements.csv`、`complete.json`，以及 24 个来源、5 种条件下的 `stop`、`left` 两类轨迹，共 240 个 `.npz`。`pilot-analysis` 配置只下载这 240 个轨迹文件，不包含 `source.npz`、`initial.npz`、右转或继续前行轨迹，也不需要运行模型。

**重新分析是一次显式写入操作。** 分析器会在输入目录写出汇总表和 `responses.png`，并把报告写到输入目录上两级的 `pilot_results.md`。直接把原始结果目录传给它，会覆盖当前研究产物。

需要重新分析时，先明确该操作的目的，并将已有预实验目录复制到独立工作位置，同时复制 [pilot_protocol.md](../research/dna_steering/capability_navigation/pilot_protocol.md)，保持以下层级；原始目录及报告保持原样：

```text
<独立工作目录>/pilot_protocol.md
<独立工作目录>/results/response_20261105_01/
```

然后显式运行分析命令，将 `<独立工作目录>` 替换为该副本的真实路径：

```bash
python -m research.dna_steering.go2.capability_analysis --input "<独立工作目录>/results/response_20261105_01"
```

这里的 `python` 使用第 2 节创建的环境解释器。报告将写入该独立工作目录中的 `pilot_results.md`，派生表和图片写入副本。报告模板中“全部轨迹保留”描述原始研究归档，而非保证该副本的所有 LFS 文件均已下载。若只使用 `pilot-analysis` 配置，副本中仅 `stop` 和 `left` 的 240 个轨迹已获取；其他轨迹可能仍是 LFS 指针，无法直接读取。若需查看其他轨迹，应另行下载所需文件后再复制。不要对原始证据目录直接执行此命令；下载完成本身也不代表已经重新分析或复现实验。

## 6. 实验执行边界

环境安装、资源下载与实际物理实验是独立步骤。本指南不触发已有批次重跑，不打开旧封存确认集，也不启动 E7 或其他训练。当前推进顺序仍为执行与停车/保持范围界定（R0）、能力变化的决策价值（R1）、满足条件后的在线推断（R2）。实际新实验按主线协议另行登记，使用新目录，保留已有证据与失败样本。
