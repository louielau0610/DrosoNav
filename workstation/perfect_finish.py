"""Validate raw results, report all controls, and archive the verified supplement."""
import difflib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import numpy as np

from workstation.perfect_common import CLASSICAL, FROZEN, ROOT, SEEDS, launch, read, write
from workstation.perfect_tier2 import BC_ONLY, GROUP, NEURAL, MODERN, TRAINED, check_endpoint

ARCHIVE="DrosoNav-v2.2-RSS-Perfect-Supplement.tar.gz"


def interval(values):
    return f"[{values[0]:.2f}, {values[1]:.2f}]"


def section(lines,title,headers,rows):
    lines.extend(["",f"## {title}","","| "+" | ".join(headers)+" |","|"+"---|"*len(headers)])
    lines.extend("| "+" | ".join(map(str,row))+" |" for row in rows)


def strict_file(path):
    def number(s):
        value=float(s)
        if not math.isfinite(value):
            raise ValueError(f"{path} contains {s}")
        return value
    def reject(item):
        raise ValueError(f"{path} contains {item}")
    with path.open(encoding="utf-8") as f:
        if path.suffix==".json":
            json.load(f,parse_float=number,parse_constant=reject)
        else:
            for line in f:
                json.loads(line,parse_float=number,parse_constant=reject)


def validate_startpoints():
    import torch
    from channel_competition.train_e2e import BC_PPO, RANDINIT, new_model
    def weights(path):
        return torch.load(path,map_location="cpu",weights_only=True)
    def same(a,b):
        return a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a)
    records=[]
    for seed in SEEDS:
        for method in (RANDINIT+"_round0",*BC_ONLY):
            path=ROOT/"trained_models"/f"{method}_s{seed}.pt"
            payload=weights(path)
            t=payload["training"]
            if (t["method"],t["seed"],payload["round_index"],t["optimizer_steps"],t["comparison_group"])!=(method,seed,0,0,GROUP):
                raise ValueError(path)
            if method in BC_ONLY:
                base=method.removesuffix("_bc_only")
                folder=ROOT/"bc"/method/f"seed_{seed}"
                best=min(read(folder/"curve.json"),key=lambda r:r["validation_action_mse"])
                if best["epoch"]!=t["validation_best_epoch"] or not same(payload["model"],weights(folder/"best.pt")):
                    raise ValueError(f"BC selection mismatch: {path}")
                if (t["demonstrations"],t["planar_validation_transitions"])!=(245760,81920):
                    raise ValueError(t)
                trained=base+"_bc_ppo"
            else:
                torch.manual_seed(seed)
                if not same(payload["model"],new_model(RANDINIT).state_dict()):
                    raise ValueError(f"Initial random seed mismatch: {path}")
                trained=RANDINIT
            initial=weights(ROOT/"train"/trained/f"seed_{seed}"/"round_000.pt")
            if not same(initial["model"],payload["model"]):
                raise ValueError(f"PPO starting weights mismatch: {trained}/{seed}")
            records.append(str(path))
    return records


def validate():
    counts={}
    preflight=(ROOT/"logs/pytest_baseline.log").stat().st_mtime_ns
    frozen_count=0
    for path in FROZEN.rglob("*"):
        if path.is_file():
            frozen_count+=1
            if path.stat().st_mtime_ns>=preflight:
                raise ValueError(f"Protected archive file modified since preflight: {path}")
    for method in ("flynav_core","flynav_core_v2"):
        directory=Path("channel_competition/models/flynav_core")
        for path in directory.glob(method+"_s*.pt"):
            if path.stat().st_mtime_ns>=preflight:
                raise ValueError(f"Protected reference modified since preflight: {path}")
    for file in ROOT.rglob("manifest.json"):
        manifest=read(file)
        if "controllers" not in manifest:
            continue
        folder=file.parent
        summary=read(folder/"benchmark_summary.json")
        expected={(m,c["spec"]["name"]) for m in manifest["controllers"] for c in manifest["cases"]}
        rows=summary["episodes"]
        actual={(r["preset"],r["case"]) for r in rows}
        if actual!=expected or len(rows)!=len(expected):
            raise ValueError(f"Coverage differs in {folder}")
        for m,c in expected:
            path=folder/m/c/"paper_episode.json"
            r=read(path)
            if (r["preset"],r["case"])!=(m,c) or not all(Path(r[k]).is_file() for k in ("neural_trace","source")):
                raise ValueError(path)
        counts[str(folder.relative_to(ROOT))]=len(rows)
    planner_lock=ROOT/"planners/locked.json"
    settings=read(planner_lock)
    calibration=read(ROOT/"planners/calibration.json")
    for method,grid in settings["grid"].items():
        results=calibration[method]
        if [r["parameters"] for r in results]!=grid or any(r["n"]!=200 for r in results):
            raise ValueError(f"Incomplete development calibration: {method}")
        winner=max(results,key=lambda r:(r["passed"],-r["failure_flags"]["collision"],r["mean_min_clearance_m"]))
        if winner["parameters"]!=settings["selected"][method]:
            raise ValueError(f"Calibration choice mismatch: {method}")
        for manifest in (ROOT/"t2"/method).glob("layout_*/manifest.json"):
            plan=read(manifest)
            if plan["planner_tuning"][method]!=winner["parameters"] or manifest.stat().st_mtime_ns<planner_lock.stat().st_mtime_ns:
                raise ValueError(f"Unverified planner lock: {manifest}")
    t2=read(ROOT/"t2_supplementary_blind300.json")
    if t2["comparison_group"]!=GROUP or set(t2["blind300"])!=set((*NEURAL,*MODERN)):
        raise ValueError("Incomplete Tier 2 cohort")
    for method,data in t2["blind300"].items():
        assert data["paired"]["n_base_layouts"]==150
        assert data["all"]["n"]==(300 if method in MODERN else 1500)
        assert len(data["family"])==5 and len(data["pattern"])==9
    for s in SEEDS:
        for method in TRAINED:
            check_endpoint(method,s)
    scan=read(ROOT/"t1_go2w_sensitivity_v2.json")["conditions"]
    assert len(scan)==25 and all(v[f"flynav_core_v2_s{s}"]["n"]==11 for v in scan.values() for s in SEEDS)
    n=0
    for pattern in ("*.json","*.jsonl"):
        for f in ROOT.rglob(pattern):
            if f!=ROOT/"final_validation.json":
                strict_file(f)
                n+=1
    return dict(strict_json_files=n+1,frozen_archive_files_checked_by_mtime=frozen_count,verified_initial_policies=validate_startpoints(),benchmark_episodes=counts,verified_round_200_endpoints=len(TRAINED)*len(SEEDS))


def primary():
    audit=read(FROZEN/"final_audit/confirmation_audit.json")
    write(ROOT/"paper_primary.json",dict(outcomes=audit["blind_outcomes"],locked_holm=audit["locked_holm"],
          source="runs/drosonav_v2_2/final_audit/confirmation_audit.json"))


def report():
    s=read(ROOT/"t1_go2w_sensitivity_v2.json")["conditions"]
    t=read(ROOT/"t2_supplementary_blind300.json")
    lines=["# DrosoNav RSS 2027 补充实验","", "分支 `feat/drosonav-rss-supplement`。结果标签 `supplementary_controlled_comparisons`。",
           "", "blind300 按五家族分层重采样 150 个基础布局，保留镜像和种子的配对关系。95% 区间和双侧经验 p 使用 10,000 次重采样与 RNG 101。净空检验使用逐布局全回合均值。新比较的 p 值均为未校正值，原始七项 Holm 检验见 paper_primary.json。"]
    names=["flynav_core_s101",*[f"flynav_core_v2_s{x}" for x in SEEDS]]
    section(lines,"Go2-W 四障碍运动学穿越",["方法","标称通过 /11","标称最小 / 中位 / P05 净空 (mm)","25 工况通过 /275"],[
        (k,s["nominal"][k]["passed"]," / ".join(f"{1000*s['nominal'][k][key]:.1f}" for key in
                                      ("min_gap_m","median_min_gap_m","p05_min_gap_m")),sum(v[k]["passed"] for v in s.values())) for k in names])
    lines.extend(["","五份 912p 终点在标称工况依次通过 11、6、4、6、2 场。单一训练种子的轮足表现不能代表全部终点。25 个工况共享配对的穿越几何，工况合计是描述性计数。"])
    section(lines,"Go2-W 全部扰动",["工况",*names],[(k,*[v[m]["passed"] for m in names]) for k,v in s.items()])
    delays=read(ROOT/"t1_delay_extended.json")["added_command_delay_ms"]
    dt=t["heldout100_added_delay_steps"]
    combined={int(ms):dict(v,**dt[str(int(ms)//20)]) for ms,v in delays.items()}
    keys=list(combined[0])
    section(lines,"heldout100 附加指令时延",["方法",*[str(ms)+" ms，通过数/场数 [95% CI, %]" for ms in sorted(combined)]],[
        (k,*[f"{d[k]['passed']}/{d[k]['n']} {interval(d[k]['ci95_pct'])}" if k in d else "—" for _,d in sorted(combined.items())]) for k in keys])
    cl=read(ROOT/"t1_classical_blind300.json")["methods"]
    section(lines,"blind300 既有规划器",["规划器","通过 /300","碰撞","超时","全回合均值净空 (mm)"],
            [(m,d["all"]["passed"],d["all"]["failure_flags"]["collision"],d["all"]["failure_flags"]["timeout"],
              f"{1000*d['all']['mean_min_clearance_m']:.1f}") for m,d in cl.items()])
    les=read(ROOT/"t1_frozen_lesions_v2.json")["lesions"]
    section(lines,"912p 冻结病灶",["方法","通过 /500","Δ pp [95% CI]","双侧经验 p","配对净空 p"],
            [(m,d["all"]["passed"],f"{d['paired']['diff_pp']:+.2f} {interval(d['paired']['ci95_pp'])}",
              f"{d['paired']['p_empirical']:.4g}",f"{d['paired']['clearance_wilcoxon']['p']:.4g}") for m,d in les.items()])
    section(lines,"三项行为子模式的通过率差值",["冻结病灶","偏置孔径 (pp)","折返弧线 (pp)","后方追随 (pp)"],[
        (m,*[f"{d['pattern'][k]['paired']['diff_pp']:+.1f}" for k in ("shifted_apertures","arc","rear")])
        for m,d in les.items()])
    for m in ("v2_no_pfl3","v2_no_mutual_inhib","v2_no_self_excit"):
        d=les[m]["paired"]
        lines.extend(["",f"`{m}` 的总通过率差值为 {d['diff_pp']:+.1f} pp，95% 区间为 {interval(d['ci95_pp'])} pp。"])
    cases=read(ROOT/"t1_mechanism_cases_v2.json")["selected"]
    for pattern,case in cases.items():
        desc="复现原图对照" if case["historical_contrast_reproduced"] else "使用预定顺序选取的替代布局"
        outcomes="、".join(f"{m} {'通过' if result['safe_completed'] else '碰撞' if result['collision'] else '未通过'}" for m,result in case["methods"].items())
        lines.extend(["",f"- {pattern} 使用 {case['case']}，{desc}。{outcomes}。"])
    rr=t["randinit_round0"]
    section(lines,"随机初始化的 heldout100 起点",["种子","安全通过 /100"],[(k,d["passed"]) for k,d in rr["preset"].items()])
    lines.extend(["",f"五种子起点合计 {rr['all']['passed']}/500。固定初始化分布和种子后直接测量。"])
    section(lines,"补充终点与经典安全控制",["方法","blind300 通过","heldout100 通过","Δ pp [95% CI]","经验 p","净空 p","碰撞 / 超时"],
            [(m,f"{d['all']['passed']}/{d['all']['n']}",f"{t['heldout100'][m]['all']['passed']}/{t['heldout100'][m]['all']['n']}",
              f"{d['paired']['diff_pp']:+.2f} {interval(d['paired']['ci95_pp'])}",f"{d['paired']['p_empirical']:.4g}",
              f"{d['paired']['clearance_wilcoxon']['p']:.4g}",f"{d['all']['failure_flags']['collision']} / {d['all']['failure_flags']['timeout']}")
             for m,d in t["blind300"].items()])
    lines.extend(["",f"轨迹集合基线使用与 GRU+M2+MaxPool 相同的 M1/M2 空间与孔径前端，部署参数共 {t['blind300']['track_attn_gru_m2']['all']['deployment_parameters']:,}。", "BC-only 的预算为每种子 245,760 个平面专家训练转移，另有 81,920 个独立平面验证转移。BC+PPO 在此基础上另加完整的 200 轮 PPO。规划器候选及开发集锁参见 planners/calibration.json 和 planners/locked.json。"])
    starts=t["bc_only_startpoints"]
    section(lines,"行为克隆与后续 PPO",["架构","五种子 BC 验证动作 MSE 范围","heldout100，BC → BC+PPO","blind300，BC → BC+PPO"],[
        (m.removesuffix("_bc_only"),"–".join(f"{func(v['planar_validation_action_mse'] for v in st['by_seed'].values()):.4f}" for func in (min,max)),
         f"{st['heldout100']['passed']} → {t['heldout100'][m.removesuffix('_only')+'_ppo']['all']['passed']} / 500",
         f"{st['blind300']['passed']} → {t['blind300'][m.removesuffix('_only')+'_ppo']['all']['passed']} / 1,500")
        for m,st in starts.items()])
    endpoints=read(ROOT/"t2_endpoints.json")
    collapsed=[e for e in endpoints if e["peak_validation"]==0]
    for e in collapsed:
        lines.extend(["",f"`{e['method']}` 种子 {e['seed']} 在所有平面验证点的安全通过数均为零。其第 200 轮权重已纳入 3D 评测。"])
    section(lines,"平面训练验证通过率",["方法 / 种子","第 0 轮","最高","第 200 轮","末 5 个验证点范围"],[
        (f"{e['method']} / {e['seed']}",*[f"{100*e[k]:.1f}%" for k in ("first_validation","peak_validation","final_validation")],
         interval([100*f([r["pass_rate"] for r in read(ROOT/"train"/e["method"]/f"seed_{e['seed']}"/"learning_curve.json")[-5:]]) for f in (min,max)])+"%") for e in endpoints])
    counts=read(ROOT/"t1_compute_v2.json")
    c=counts["counts"]
    lines.extend(["",f"912p 网络每拍 {c['total_under_scalar_convention']:,} 个核算操作，其中矩阵运算 {c['matrix_flops']:,} FLOPs。参数 {c['parameter_bytes']:,} B，buffer {c['buffer_bytes']:,} B，状态 {c['state_bytes']} B。"])
    section(lines,"Pilot24 同核共享输入",["方法","拍数","均值 (ms)","P95 (ms)","12 对布局 Wilcoxon p"],
            [(m,d["n"],f"{d['mean_ms']:.3f}",f"{d['p95_ms']:.3f}",f"{d['paired_12_mirror_wilcoxon']['p']:.4g}") for m,d in counts["shared"].items()])
    section(lines,"Pilot24 闭环完整决策",["方法","拍数","中位 / P95 / P99 / 最大值 (ms)"],[
        (m,d["complete_decision"]["n"]," / ".join(f"{d['complete_decision'][k]:.3f}" for k in ("median_ms","p95_ms","p99_ms","max_ms"))) for m,d in counts["pilot24"].items()])
    native=counts["pilot24"]["flynav_core_v2"]["complete_decision"]
    attention=counts["pilot24"]["track_attn_gru_m2"]["complete_decision"]
    lines.extend(["",f"912p 的闭环 P99 为 {native['p99_ms']:.3f} ms，最大值为 {native['max_ms']:.3f} ms。"
                  f"置换不变 GRU 的中位数为 {attention['median_ms']:.3f} ms，912p 为 {native['median_ms']:.3f} ms。最大时延的成因未作归因实验。",
                  "", "共享输入来自 Pilot24 的 24 个镜像场景，每场 3 段连续 5 拍，共 72 段、360 拍。"])
    lines.extend(["","经典 MPPI 闭环通过率来自冻结的 NumPy 控制器。OpenVINO FP32 与 TorchScript FP64 的延迟来自共享输入回放。","Go2-W 为历史 MID-360 重建上的运动学闭环。MuJoCo 的 240 和 300 ms 是附加指令延迟。Pilot24 的完整决策时延与上述附加延迟分别测量。",
                  "",(ROOT/"logs/pytest_final.log").read_text().strip().splitlines()[-1],"",
                  "解压后运行包内 paper/scripts/render_rss.py 即可重绘全部四图两表。要接入现有论文，将本目录置于论文的 runs/ 下并应用 render_rss.patch，然后运行论文的 scripts/render_rss.py。paper/figure_inputs 含图 1、图 2 使用的冻结统计摘录，图 3、图 4 使用本轮实测。"])
    (ROOT/"PERFECT_SUMMARY.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def render():
    primary()
    shutil.copyfile(Path(__file__).with_name("perfect_render.py"),ROOT/"render_rss_supplement.py")
    # Include the exact frozen statistics consumed by the existing overview and forest plot.
    primary_data=read(ROOT/"paper_primary.json")
    inputs=ROOT/"paper/figure_inputs"
    source=FROZEN/"v2_summary.json"
    contrasts=read(source)["blind300"]["inference"]["contrasts_vs_ref"]
    write(inputs/"v2_summary.json",dict(source=str(source),blind300=dict(inference=dict(contrasts_vs_ref=contrasts))))
    write(inputs/"confirmation_audit.json",dict(source=primary_data["source"],locked_holm=primary_data["locked_holm"]))
    methods={}
    for name,d in primary_data["outcomes"].items():
        methods[name]=dict(mean_pct=100*d["all"]["passed"]/d["all"]["n"],
                           by_pattern={key:dict(rate_pct=100*row["passed"]/row["n"]) for key,row in d["pattern"].items()})
    write(inputs/"derived_metrics.json",dict(source=primary_data["source"],blind300_methods=methods))
    original=Path(__file__).resolve().parents[3]/"DrosoNav-paper/scripts/render_rss.py"
    script=original.read_text(encoding="utf-8-sig").splitlines(keepends=True)
    start=script.index('    setup_style()\n',script.index('if __name__ == "__main__":\n'))
    replacement=['    import sys\n','    name = "drosonav_v2_2_perfect"\n',
                 '    candidates = (PAPER / "runs" / name, PAPER / name, PAPER.parent, REPO / "runs" / name)\n',
                 '    supplement = next(p for p in candidates if (p / "paper_primary.json").is_file())\n',
                 '    EVID_V2 = supplement / "paper" / "figure_inputs"\n',
                 '    sys.path.insert(0, str(supplement))\n','    from render_rss_supplement import render_supplement\n',
                 '    setup_style()\n','    render_fig1_overview()\n','    render_fig2_blind300()\n',
                 '    render_supplement(supplement, FIG_OUT, TAB_OUT)\n']
    patched=script[:start]+replacement
    patch=difflib.unified_diff(script,patched,fromfile="a/scripts/render_rss.py",tofile="b/scripts/render_rss.py")
    patchfile=ROOT/"render_rss.patch"
    patchfile.write_text("".join(patch))
    with patchfile.open("rb") as body:
        subprocess.run(["patch","--dry-run","-p1"],cwd=original.parents[1],stdin=body,check=True)
    entry=ROOT/"paper/scripts/render_rss.py"
    entry.parent.mkdir(parents=True,exist_ok=True)
    entry.write_text("".join(patched),encoding="utf-8")
    subprocess.run([sys.executable,str(entry)],check=True)
    expected=["fig_rss_overview","print/fig_rss_overview","fig_rss_blind300_contrasts",
              "fig_rss_mechanisms_combined","fig_rss_delay_transfer"]
    for name in expected:
        path=ROOT/"paper/figures"/(name+".pdf")
        if path.read_bytes()[:4]!=b"%PDF":
            raise ValueError(path)
    for name in ("table1_rss","table_compute"):
        if not (ROOT/"paper/tables"/(name+".tex")).is_file():
            raise ValueError(name)


def archive():
    path=ROOT/ARCHIVE
    pending=path.with_suffix(".pending")
    def include(p):
        if p in (path,pending) or not p.is_file():
            return False
        if p.suffix in (".lock",".pending"):
            return False
        if p.suffix==".pt":
            return p.parent==ROOT/"trained_models" or (p.parent.parent==ROOT/"bc" and p.name.startswith("stage_"))
        return True
    files=[f for f in sorted(ROOT.rglob("*")) if include(f)]
    with tarfile.open(pending,"w:gz",compresslevel=2) as bundle:
        for f in files:
            bundle.add(f,arcname=Path(ROOT.name)/f.relative_to(ROOT),recursive=False)
    with tarfile.open(pending,"r|gz") as bundle:
        for member,expected in zip(bundle,files,strict=True):
            if member.size!=expected.stat().st_size or member.name!=(Path(ROOT.name)/expected.relative_to(ROOT)).as_posix():
                raise ValueError(f"Archive validation failed for {expected}")
    pending.replace(path)


def main():
    launch("pytest",["-q","-p","no:cacheprovider"],"pytest_final")
    render()
    report()
    write(ROOT/"final_validation.json",validate())
    for name in ("paper_primary.json", "final_validation.json"):
        strict_file(ROOT/name)
    # Preserve the exact changed sources alongside the output and the paper hook.
    dest=ROOT/"source"
    paths=[*Path("workstation").glob("perfect*.py"),Path("workstation/run_perfect.sh"),
           Path("workstation/run_perfect_phase1.sh"),Path("tests/test_perfect_supplement.py")]
    paths.extend(Path("channel_competition")/(n+".py") for n in ("bio_simulation","gru_navigation",
                 "modern_baselines","paper_benchmark","policy_runtime","rss_compute_audit","train_e2e"))
    for path in paths:
        (dest/path.parent).mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,dest/path)
    archive()


if __name__=="__main__":
    main()
