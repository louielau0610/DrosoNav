#!/usr/bin/env python3
"""按明确文件清单下载当前主线的 Git LFS 资源；不执行实验或分析。"""

import argparse
from itertools import product
from pathlib import Path
import subprocess
import sys


RESULTS = "research/dna_steering/results"
PILOT = "research/dna_steering/capability_navigation/results/response_20261105_01"
PROFILES = ("runtime", "runtime-all", "pilot-analysis")
# 精确路径较长；分批使 Windows 的命令行长度也保持在限制以内。
BATCH_SIZE = 64


def asset_paths(profile):
    """返回固定登记来源对应的路径，不扫描目录或读取原始数据。"""
    if profile in ("runtime", "runtime-all"):
        count = 2 if profile == "runtime" else 5
        return (
            [
                f"{RESULTS}/go2_e6_frozen_study_20261104_01/"
                f"models/closed_action/{3601 + index}.npz"
                for index in range(count)
            ]
            + [
                f"{RESULTS}/go2_e5_frozen_study_20261104_01/"
                f"models/current/{3501 + index}.npz"
                for index in range(count)
            ]
            + [
                f"{RESULTS}/go2_e3_recovery_adaptation_study_20261104_01/"
                f"models/functional_ff_adapted/{3301 + index}/adapted.npz"
                for index in range(count)
            ]
        )

    # 与 capability_probe.py 的来源命名及 capability_analysis.py 的读取范围一致。
    sources = product(
        ("closed_action", "e5_current", "heuristic"),
        (3601, 3602),
        (0.14, 0.20),
        (0.0, 0.5),
    )
    conditions = ("healthy", "prop_loss_0", "prop_loss_2", "brake_loss_0", "brake_loss_2")
    return [
        f"{PILOT}/raw/{method}_{seed}_v{speed:.2f}_p{phase:.1f}/{condition}_{command}.npz"
        for method, seed, speed, phase in sources
        for condition in conditions
        for command in ("stop", "left")
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        choices=PROFILES,
        default="runtime",
        help="runtime：两来源模型；runtime-all：五来源模型；pilot-analysis：当前预实验分析轨迹",
    )
    parser.add_argument(
        "--list", action="store_true", help="仅逐行展示文件清单，不运行 Git、不访问网络"
    )
    args = parser.parse_args()
    paths = asset_paths(args.profile)
    if args.list:
        print("\n".join(paths))
        return 0

    repo_root = Path(__file__).resolve().parents[1]
    if not (repo_root / ".git").exists():
        parser.error("下载需要通过 git clone 获得的仓库；仅查看清单可使用 --list。")

    batches = [paths[start : start + BATCH_SIZE] for start in range(0, len(paths), BATCH_SIZE)]
    for index, batch in enumerate(batches, start=1):
        print(f"下载 {args.profile}：第 {index}/{len(batches)} 批，{len(batch)} 个文件。", flush=True)
        command = ["git", "lfs", "pull", f"--include={','.join(batch)}", "--exclude="]
        try:
            subprocess.run(command, cwd=repo_root, check=True)
        except FileNotFoundError:
            print("未找到 Git。请安装 Git 和 Git LFS 后重试。", file=sys.stderr)
            return 1
        except subprocess.CalledProcessError as error:
            print("Git LFS 下载未完成；处理上方错误后可重新运行同一命令。", file=sys.stderr)
            return error.returncode

    print(f"已完成 {args.profile}：{len(paths)} 个指定文件；未运行实验或分析。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
