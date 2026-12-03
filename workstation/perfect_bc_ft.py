"""Paired BC-to-PPO learning-rate experiment on the frozen Tier 2 starting policies."""
import json
from pathlib import Path

from workstation.perfect_common import ROOT, read
from workstation.perfect_tier2 import lock

RUN = ROOT / "bc_ppo_ft"
LARGE = "gru_m2_maxpool_large"
SMALL = "gru_m2_matched"
BASES = (LARGE, SMALL)


def diagnose():
    history = {}
    for seed in (404, 505):
        folder = ROOT / "train" / (LARGE + "_bc_ppo") / f"seed_{seed}"
        rounds = [json.loads(line) for line in (folder/"ppo.jsonl").read_text().splitlines()]
        curve = read(folder/"learning_curve.json")
        assert [r["round"] for r in rounds] == list(range(1, 201))
        grad = next((a, b) for a,b in zip(rounds, rounds[1:])
                    if b["preclip_grad_norm"] >= 2 * a["preclip_grad_norm"])
        first_drop = next(c for c in curve if c["pass_rate"] <= curve[0]["pass_rate"] / 2)
        history[str(seed)] = dict(source=str(folder),
            first_kl_above_feedback_threshold=next(r for r in rounds if r["approx_kl"] > .04),
            first_gradient_doubling=dict(previous=grad[0], current=grad[1]),
            first_gradient_above_clip=next(r for r in rounds if r["preclip_grad_norm"] > 1),
            peak_kl=max(rounds,key=lambda r:r["approx_kl"]),
            peak_preclip_gradient=max(rounds,key=lambda r:r["preclip_grad_norm"]),
            highest_actor_lr_used=max(r["actor_lr"] for r in rounds),
            initial_and_first_drop=[{k:v[k] for k in ("round","passed","n","pass_rate","timeouts","contacts")}
                                    for v in (curve[0], first_drop)],
            validation_curve=[dict(round=c["round"],passed=c["passed"],n=c["n"]) for c in curve])
    record=dict(seeds=history, kl_threshold=.04, gradient_spike="First round at least twice the preceding round's mean preclip norm.",
                validation_drop="First observed validation at or below half the BC starting passage rate. Validation every eight rounds.",
                scope="Round means over 64 minibatch updates. The retrospective records identify timing, not an isolated cause.")
    lock(RUN/"historical_diagnosis.json",record)
    return record


def prepare():
    import gzip
    import torch
    from workstation.perfect_common import BLIND, HELD, SEEDS
    from workstation.perfect_tier2 import GROUP, OUT

    diagnose()
    lock(RUN/"protocol.json", dict(group=GROUP, methods=[b+"_bc_ppo_ft" for b in BASES], seeds=list(SEEDS),
         profile="v2", round=200, steps=3276800, updates=12800, learned_log_std_start=-1.5,
         actor_lr_base=.0003, critic_lr_base=.001, actor_warmup="Rounds 1..5 multiply actor base by round/5 and current KL scale",
         decay="Critic uses original 200-round cosine throughout. Actor resumes the original cosine on round 6, ending at 0.12.",
         kl_feedback="After each round above 0.04 multiply the scale by 0.8, with floor 0.12 and ceiling 1. No low-KL increases.",
         blind=list(BLIND), heldout=HELD, workers=6, delay_steps=[0,5,10,12,15], bootstrap_draws=10000,
         bootstrap_seed=101, selection="Fixed round 200 for all ten runs; all weights locked before 3D evaluation."))
    for base in BASES:
        for seed in SEEDS:
            start = torch.load(OUT/f"{base}_bc_only_s{seed}.pt",map_location="cpu",weights_only=True)
            assert torch.all(start["model"]["log_std"] == -1.5)
            assert (start["training"]["method"],start["training"]["seed"]) == (base+"_bc_only",seed)

    # Keep size and modification time of every pre-existing file outside the new experiment.
    ledger = RUN/"protected_files.tsv.gz"
    if not ledger.exists():
        import os
        staged = ledger.with_suffix(".pending")
        with gzip.open(staged, "wt", encoding="utf-8") as out:
            for directory,dirs,files in os.walk(ROOT):
                if directory == str(ROOT):
                    dirs.remove(RUN.name)
                for name in files:
                    path = Path(directory)/name
                    st = path.stat()
                    out.write(f"{path.relative_to(ROOT)}\t{st.st_size}\t{st.st_mtime_ns}\n")
        staged.replace(ledger)
    for name in ("PERFECT_SUMMARY.md","GEMINI_REVIEW.md"):
        prefix = RUN/(name+".before")
        if not prefix.exists():
            prefix.write_bytes((ROOT/name).read_bytes())


def endpoint(method, seed):
    import math
    import torch
    from workstation.perfect_tier2 import OUT, check_endpoint

    result = check_endpoint(method, seed, training_root=RUN)
    filename=f"{method}_s{seed}.pt"
    folder=RUN/"train"/method/f"seed_{seed}"
    def load(path):
        return torch.load(path,map_location="cpu",weights_only=True)
    def identical(a,b):
        return a.keys()==b.keys() and all(torch.isfinite(x).all() and torch.equal(x,b[k]) for k,x in a.items())
    final=load(folder/"round_200.pt")
    deployed=load(OUT/filename)
    selected=load(folder/"selected.pt")
    assert identical(final["model"],selected["model"]) and identical(final["model"],deployed["model"])
    assert deployed["training"]==selected["training"] and final["round_index"]==selected["round_index"]==200
    base=method.removesuffix("_bc_ppo_ft")
    start=OUT/f"{base}_bc_only_s{seed}.pt"
    assert selected["training"]["initial_checkpoint"]==str(start)
    assert identical(load(start)["model"],load(folder/"round_000.pt")["model"])
    trace=[json.loads(line) for line in (folder/"ppo.jsonl").read_text().splitlines()]
    scale=1.
    for row in trace:
        i=row["round"]
        cosine=.12+.88*(1+math.cos(math.pi*(i-1)/199))/2
        expected=.0003*(i/5 if i<=5 else cosine)*scale
        for actual,target in ((row["actor_lr"],expected),(row["critic_lr"],.001*cosine),(row["kl_scale_used"],scale)):
            assert math.isclose(actual,target,rel_tol=1e-12)
        assert 0 < row["actor_lr"] <= .0003
        if row["approx_kl"]>.04:
            scale=max(.12,scale*.8)
    result.update(startpoint=str(start),checkpoint=str(folder/"round_200.pt"),selected=str(folder/"selected.pt"),
                  tensor_equality_and_finiteness=True,initial_tensor_equality=True,verified_logged_rounds=len(trace),
                  verified_lr_rounds=len(trace),last_kl_scale=scale,peak_applied_actor_lr=max(x["actor_lr"] for x in trace),
                  validation_curve=[{k:r[k] for k in ("round","n","passed","pass_rate","contacts","timeouts","boundary")}
                                    for r in read(folder/"learning_curve.json")])
    return result


def train():
    from workstation.perfect_common import SEEDS, launch
    from workstation.perfect_tier2 import OUT

    prepare()
    results=[]
    for base in BASES:
        method=base+"_bc_ppo_ft"
        for seed in SEEDS:
            name=f"{method}_s{seed}.pt"
            product=RUN/"trained_models"/name
            if not product.is_file():
                launch("channel_competition.train_e2e",["--output",RUN,"--models",method,"--seeds",seed,
                       "--device","cuda","--profile","v2","--rounds",40,"--action-delay-max",1,"--resume",
                       "--initial-policy",OUT/f"{base}_bc_only_s{seed}.pt"],f"ppo_{method}_s{seed}")
            target=OUT/name
            if not target.exists():
                target.hardlink_to(product)
            results.append(endpoint(method,seed))
            print("Verified fixed endpoint",method,seed,flush=True)
    lock(RUN/"endpoints.json",results)


def evaluate():
    from workstation.perfect_common import SEEDS, BLIND, HELD, FROZEN, seeded, write
    from workstation.perfect_stats import detailed, pass_ci, paired, buckets, load_suite
    from workstation.perfect_tier2 import GROUP, suite

    methods=[base+"_bc_ppo_ft" for base in BASES]
    # Recheck the complete cohort before opening any new 3D protocol.
    lock(RUN/"endpoints.json",[endpoint(method,seed) for method in methods for seed in SEEDS])
    names=[p for m in methods for p in seeded(m)]
    def run_condition(folder,layout,tick=0):
        rows=suite("bc_ppo_ft/eval/"+folder,layout,names,tick)
        groups={m:[r for r in rows if r["preset"] in seeded(m)] for m in methods}
        assert all(len(group)==500 for group in groups.values())
        return groups
    def describe(rows):
        return dict(**detailed(rows),absolute=pass_ci(rows))

    layouts={seed:run_condition(f"layout_{seed}",seed) for seed in (*BLIND,HELD)}
    held={m:describe(layouts[HELD][m]) for m in methods}
    delay={0:held}
    for tick in (5,10,12,15):
        group=run_condition(f"delay_{tick}",HELD,tick)
        delay[tick]={m:describe(rows) for m,rows in group.items()}

    ref_name="flynav_core_v2"
    ref=[r for s in BLIND for r in load_suite(FROZEN/"eval_blind300"/f"layout_{s}",s,seeded(ref_name))]
    assert len(ref)==1500 and sum(r["safe_completed"] for r in ref)==1362
    blind={}
    frozen=read(ROOT/"t2_supplementary_blind300.json")
    defaults={}
    for m in methods:
        old=m.removesuffix("_ft")
        rows=[r for s in BLIND for r in layouts[s][m]]
        oldrows=[r for s in BLIND for r in load_suite(ROOT/"t2"/old/f"layout_{s}",s,seeded(old))]
        old_stats=frozen["blind300"][old]
        assert detailed(oldrows)["all"]==old_stats["all"]
        blind[m]=dict(**describe(rows),paired=paired(rows,ref),paired_vs_default=paired(rows,oldrows))
        for field in ("family","pattern"):
            ref_groups=buckets(ref,field)
            for key,group in buckets(rows,field).items():
                blind[m][field][key]["paired"]=paired(group,ref_groups[key])
        defaults[old]=dict(blind300=old_stats,heldout100=frozen["heldout100"][old],
                           heldout100_added_delay_steps={d:vals[old] for d,vals in frozen["heldout100_added_delay_steps"].items()})
    write(RUN/"metrics.json",dict(comparison_group=GROUP,reference=dict(method=ref_name,**describe(ref)),
          blind300=blind,heldout100=held,heldout100_added_delay_steps=delay,
          delay_ms_by_step={d:d*20 for d in delay},bootstrap_draws=10000,bootstrap_seed=101,
          default_comparators=defaults,default_source=str(ROOT/"t2_supplementary_blind300.json")))


def protected_files():
    import gzip
    n=0
    with gzip.open(RUN/"protected_files.tsv.gz","rt",encoding="utf-8") as f:
        for line in f:
            name,size,stamp=line.rstrip("\n").rsplit("\t",2)
            path=ROOT/name
            if name in ("PERFECT_SUMMARY.md","GEMINI_REVIEW.md"):
                assert path.read_bytes().startswith((RUN/(name+".before")).read_bytes())
            else:
                st=path.stat()
                if (st.st_size,st.st_mtime_ns)!=(int(size),int(stamp)):
                    raise ValueError(f"Historical file changed: {path}")
            n+=1
    return n


def table(header,rows):
    return ["", "| "+" | ".join(header)+" |","|"+"---|"*len(header),
            *["| "+" | ".join(map(str,row))+" |" for row in rows],""]


def optimizer_traces():
    from workstation.perfect_common import SEEDS
    traces={}
    for base in BASES:
        for suffix,root in (("_bc_ppo",ROOT),("_bc_ppo_ft",RUN)):
            method=base+suffix
            traces[method]={}
            for seed in SEEDS:
                folder=root/"train"/method/f"seed_{seed}"
                rows=[json.loads(line) for line in (folder/"ppo.jsonl").read_text().splitlines()]
                first_two=[{k:r[k] for k in ("round","actor_lr","approx_kl","preclip_grad_norm")} for r in rows[:2]]
                curve=read(folder/"learning_curve.json")
                traces[method][str(seed)]=dict(first_two_rounds=first_two,
                    rounds_above_kl_threshold=sum(r["approx_kl"]>.04 for r in rows),
                    peak_kl=max(r["approx_kl"] for r in rows),highest_actor_lr_used=max(r["actor_lr"] for r in rows),
                    validation_curve=[dict(round=r["round"],passed=r["passed"],n=r["n"]) for r in curve])
    return traces


def plot_curves(traces):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from workstation.perfect_common import SEEDS

    fig,axes=plt.subplots(2,5,figsize=(10.8,4.2),sharex=True,sharey=True,layout="constrained")
    for i,base in enumerate(BASES):
        for j,seed in enumerate(SEEDS):
            ax=axes[i,j]
            for suffix,label,color,style in (("_bc_ppo","Default BC+PPO","#797979","--"),
                                             ("_bc_ppo_ft","Fine-tuned BC+PPO","#006a71","-")):
                curve=traces[base+suffix][str(seed)]["validation_curve"]
                ax.plot([r["round"] for r in curve],[100*r["passed"]/r["n"] for r in curve],
                        label=label,color=color,ls=style,lw=1.5)
            if i==0:
                ax.set_title(f"Seed {seed}",fontsize=10)
            if j==0:
                ax.set_ylabel(("MaxPool (31,708p)" if i==0 else "GRU (1,219p)")+"\nSafe passage (%)")
            ax.set(xticks=[0,100,200],yticks=[0,25,50,75,100],ylim=(-3,103))
            ax.grid(axis="y",alpha=.2)
            ax.spines[["right","top"]].set_visible(False)
    axes[0,0].legend(loc="lower left",fontsize=6,frameon=False)
    fig.supxlabel("PPO round")
    fig.savefig(RUN/"planar_validation_curves.pdf")
    plt.close(fig)


def report_sections(result):
    from workstation.perfect_common import SEEDS
    heading="## BC→PPO 标准微调学习率复现对照"
    intro=[heading,"",
           "两种 GRU 各自从同种子的既有 BC 权重出发。默认 PPO 的 Actor 基准学习率为 0.003，本次为 0.0003。"
           "本次前五轮按 0.2、0.4、0.6、0.8、1.0 倍热身，高 KL 触发的降温保留至后续轮次。"
           "Critic 沿用原余弦调度，所有终点固定为第 200 轮。每个终点均使用 3,276,800 个环境转移和 12,800 次 Adam 更新。学习率、热身和 KL 反馈在本次对照中同时改变。",
           "", "历史 MaxPool s404、s505 首轮平均 KL 分别为 6.873、6.887，第二轮平均裁剪前梯度范数为 6.988、8.202。"
           "两者在第 8 轮首次验证均从 25/40 降为 0/40，实际用过的最高 Actor 学习率均为 0.003。"]
    def count(record):
        return f"{record['passed']}/{record['n']}"
    rates=[]
    seeds=[]
    modes=[]
    delays=[]
    for base in BASES:
        old=base+"_bc_ppo"
        new=old+"_ft"
        arch="MaxPool 31,708p" if base==LARGE else "GRU 1,219p"
        default=result["default_comparators"][old]
        for name,method,blind,held in (("默认",old,default["blind300"],default["heldout100"]),
                                      ("微调",new,result["blind300"][new],result["heldout100"][new])):
            pair=blind["paired"]
            lo,hi=pair["ci95_pp"]
            rates.append([arch,name,count(blind["all"]),count(held["all"]),
                          f"{pair['diff_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]",f"{pair['p_empirical']:.5g}",
                          f"{pair['clearance_wilcoxon']['p']:.5g}"])
            seeds.append([arch,name,*[blind["preset"][f"{method}_s{s}"]["passed"] for s in SEEDS]])
            modes.append([arch,name,*[f"{count(blind['pattern'][p])} ({100*blind['pattern'][p]['pass_rate']:.1f}%)"
                         for p in ("shifted_apertures","rear","arc","interleaved","continuous_crossing")]])
            delays.append([arch,name,*[(result["heldout100_added_delay_steps"][str(d)][new]["all"] if
                         name=="微调" else default["heldout100_added_delay_steps"][str(d)])["passed"] for d in (0,5,10,12,15)]])
    diagnostics=[d for name,seeds_data in result["optimizer_diagnostics"].items() if name.endswith("_ft")
                 for d in seeds_data.values()]
    intro.extend(["",f"共核对 2,000 条逐轮优化记录。新调度下最高轮均 KL 为 {max(d['peak_kl'] for d in diagnostics):.5f}，"
                  f"超过 0.04 并触发降温的轮次为 {sum(d['rounds_above_kl_threshold'] for d in diagnostics)}。"])
    shared=intro+table(["架构","PPO","blind300","heldout100","相对 912p 的 Δ pp [95% CI]","未校正经验 p","配对净空 p"],rates)
    contrasts=[]
    for base in BASES:
        m=base+"_bc_ppo_ft"
        pair=result["blind300"][m]["paired_vs_default"]
        lo,hi=pair["ci95_pp"]
        contrasts.append(f"- `{base}` 微调相对本架构默认 PPO 的通过率变化为 {pair['diff_pp']:+.2f} pp，"
                         f"95% CI [{lo:+.2f}, {hi:+.2f}]，未校正双侧经验 p = {pair['p_empirical']:.5g}。")
    shared+=["",*contrasts,""]
    previous=read(ROOT/"t2_supplementary_blind300.json")
    for base in BASES:
        start=previous["blind300"][base+"_bc_only"]["all"]["passed"]
        measured=result["blind300"][base+"_bc_ppo_ft"]
        total=measured["all"]["passed"]
        shared+=["",f"`{base}` 的同种子 BC-only 起点为 {start}/1,500，本次微调终点为 {total}/1,500。"]
        lo,hi=measured["paired"]["ci95_pp"]
        if lo<=0<=hi:
            shared+=["相对锁定 912p 的通过率差值区间跨零，本次比较无法确立总体通过率差异。"]
    shared+=table(["架构","PPO",*[f"s{s} /300" for s in SEEDS]],seeds)
    shared+=table(["架构","PPO","偏移窄门","后追","折返弧线","密集交织","连续横穿"],modes)
    shared+=table(["架构","PPO",*[f"{ms} ms /500" for ms in (0,100,200,240,300)]],delays)
    link="[机器可读结果、逐种子曲线与全部失败计数](t2_bc_ppo_ft_blind300.json)"
    diagnostic=[]
    for seed in (404,505):
        for suffix,label in (("_bc_ppo","默认"),("_bc_ppo_ft","微调")):
            item=result["optimizer_diagnostics"][LARGE+suffix][str(seed)]
            first,second=item["first_two_rounds"]
            curve=item["validation_curve"]
            diagnostic.append([seed,label,f"{first['approx_kl']:.5f}",f"{second['preclip_grad_norm']:.3f}",
                               curve[1]["passed"],curve[-1]["passed"]])
    shared+=table(["MaxPool 种子","PPO","首轮 KL","第 2 轮裁剪前梯度范数","第 8 轮 /40","第 200 轮 /40"],diagnostic)
    shared+=["[十份终模与原默认方法的逐种子平面验证曲线](bc_ppo_ft/planar_validation_curves.pdf)",""]
    short="\n".join(shared+["逐布局统计和完整平面验证记录见"+link+"。",""])
    lines=shared+["### 各种子平面验证轨迹","","每格为该轮在同一组 40 场平面验证中的通过数。"]
    for base in BASES:
        batch=[r for r in result["endpoints"] if r["method"]==base+"_bc_ppo_ft"]
        lines+=["",f"**{base}**"]
        curves=[r["validation_curve"] for r in batch]
        assert [r["seed"] for r in batch]==list(SEEDS)
        lines+=table(["轮次",*[f"s{s}" for s in SEEDS]],[[points[0]["round"],*[p["passed"] for p in points]]
                                                        for points in zip(*curves,strict=True)])
    lines+=["完整结果见"+link+"。",""]
    return {"PERFECT_SUMMARY.md":"\n".join(lines),"GEMINI_REVIEW.md":short}


def append_section(name,section):
    import os
    path=ROOT/name
    base=(RUN/(name+".before")).read_bytes()
    desired=base+b"\n"+section.encode("utf-8")
    current=path.read_bytes()
    if not current.startswith(base) or not desired.startswith(current):
        raise ValueError(f"Report has an independent edit: {path}")
    if len(current)<len(desired):
        with path.open("ab") as f:
            f.write(desired[len(current):])
            f.flush()
            os.fsync(f.fileno())


def finish():
    from workstation.perfect_common import SEEDS, write
    from workstation.perfect_finish import strict_file

    verified=[endpoint(base+"_bc_ppo_ft",seed) for base in BASES for seed in SEEDS]
    assert verified==read(RUN/"endpoints.json")
    metrics=read(RUN/"metrics.json")
    coverage={}
    for manifest in sorted((RUN/"eval").glob("*/manifest.json")):
        plan=read(manifest)
        folder=manifest.parent
        rows=read(folder/"benchmark_summary.json")["episodes"]
        expected={(m,c["spec"]["name"]) for c in plan["cases"] for m in plan["controllers"]}
        assert len(expected)==len(rows)==1000 and {(r["preset"],r["case"]) for r in rows}==expected
        for row in rows:
            ep=folder/row["preset"]/row["case"]/"paper_episode.json"
            assert read(ep)==row and Path(row["source"]).is_file() and Path(row["neural_trace"]).is_file()
        coverage[folder.name]=len(rows)
    assert len(coverage)==8 and sum(coverage.values())==8000
    for m,report in metrics["blind300"].items():
        assert report["all"]["n"]==1500 and report["paired"]["n_base_layouts"]==150
        assert len(report["family"])==5 and len(report["pattern"])==9 and len(report["preset"])==5
        assert all(v["n"]==300 for v in report["preset"].values())
        for data in metrics["heldout100_added_delay_steps"].values():
            assert data[m]["all"]["n"]==500 and data[m]["absolute"]["n_base_layouts"]==50
    files=sorted([*RUN.rglob("*.json"),*RUN.rglob("*.jsonl")])
    for f in files:
        strict_file(f)
    test=(RUN/"pytest_final.log").read_text().strip().splitlines()[-1]
    assert " passed" in test and " failed" not in test
    traces=optimizer_traces()
    plot_curves(traces)
    result=dict(**metrics,protocol=read(RUN/"protocol.json"),historical_diagnosis=diagnose(),endpoints=verified,
                optimizer_diagnostics=traces,planar_curve_figure="bc_ppo_ft/planar_validation_curves.pdf",
                verification=dict(benchmark_coverage=coverage,unique_new_3d_episodes=sum(coverage.values()),
                                  strict_json_files_including_result=len(files)+1,pytest=test,
                                  preexisting_files_checked=protected_files()))
    path=ROOT/"t2_bc_ppo_ft_blind300.json"
    write(path,result)
    strict_file(path)
    for name,section in report_sections(result).items():
        append_section(name,section)
    assert protected_files()==result["verification"]["preexisting_files_checked"]
    print("Finished",path,flush=True)


if __name__=="__main__":
    import sys
    {"prepare":prepare,"train":train,"evaluate":evaluate,"finish":finish}[sys.argv[1]]()
