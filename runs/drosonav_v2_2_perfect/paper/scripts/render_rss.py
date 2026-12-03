"""Generate all DrosoNav RSS 2027 Stage-1 tables and figures from verified evidence."""

import json
from pathlib import Path, PureWindowsPath
import shutil
import subprocess
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
EVID_V2 = ROOT / "evidence" / "v2_2_blind300"
REPO = ROOT / "malecns_fusion_nav" / "malecns_fusion_nav"
RUN_V3 = REPO / "runs" / "paper_v3"
LOCAL_AUDIT = REPO / "runs" / "rss_supplement" / "local_audit"
P0_DIR = REPO / "runs" / "rss_supplement" / "p0"

FIG_OUT = PAPER / "figures"
PRINT_OUT = FIG_OUT / "print"
TAB_OUT = PAPER / "tables"

FAMILIES = (
    "static_clutter",
    "competing_walls",
    "dynamic_crossing",
    "returning_and_rear",
    "dense_mixed",
)


def setup_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7.4,
        "axes.titlesize": 7.7,
        "axes.labelsize": 7.3,
        "xtick.labelsize": 6.6,
        "ytick.labelsize": 6.7,
        "legend.fontsize": 6.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linewidth": 0.5,
        "grid.linestyle": "--",
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_pdf(fig, pdf_path: Path, *, also_print: bool = False):
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    gs = shutil.which("gs") or shutil.which("gswin64c") or shutil.which("mgs")
    if gs:
        with TemporaryDirectory(dir=pdf_path.parent) as tmp:
            raw = Path(tmp) / "raw.pdf"
            fig.savefig(raw, bbox_inches="tight", pad_inches=0.03, facecolor="white", metadata={"Creator": "Matplotlib"})
            subprocess.run(
                [gs, "-q", "-dBATCH", "-dNOPAUSE", "-dNoOutputFonts", "-dCompatibilityLevel=1.5", "-sDEVICE=pdfwrite",
                 f"-sOutputFile={pdf_path}", str(raw)],
                check=True,
            )
    else:
        fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.03, facecolor="white", metadata={"Creator": "Matplotlib"})
    if also_print:
        PRINT_OUT.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pdf_path, PRINT_OUT / pdf_path.name)


def fmt_p(p: float) -> str:
    if p < 1e-4:
        return r"$\le 10^{-4}$"
    if p < 0.001:
        return f"${p:.4f}$"
    if p < 0.01:
        return f"${p:.4f}$"
    if p < 0.1:
        return f"${p:.3f}$"
    return f"${p:.3f}$"


def episode_file(recorded_path: str) -> Path:
    parts = PureWindowsPath(recorded_path).parts
    if "paper_v3" in parts:
        return RUN_V3.joinpath(*parts[parts.index("paper_v3") + 1:])
    return Path(recorded_path)


# ---------------------------------------------------------------------------
# TABLE I: Locked blind300 primary benchmark + transparent heldout100 block
# ---------------------------------------------------------------------------
def build_table1_blind300():
    v2_sum = json.loads((EVID_V2 / "v2_summary.json").read_text(encoding="utf-8"))
    ca = json.loads((EVID_V2 / "confirmation_audit.json").read_text(encoding="utf-8"))
    dm = json.loads((EVID_V2 / "derived_metrics.json").read_text(encoding="utf-8"))

    b_methods = dm["blind300_methods"]
    b_sum = v2_sum["blind300"]["methods"]
    b_out = ca["blind_outcomes"]
    holm = ca["locked_holm"]

    # Classical planners on paper_v3/heldout100
    p3_bench = json.loads((RUN_V3 / "heldout100" / "benchmark_summary.json").read_text(encoding="utf-8"))
    p3_by_preset = {}
    for ep in p3_bench["episodes"]:
        p3_by_preset.setdefault(ep["preset"], []).append(ep)

    def blind_row(key, label):
        m = b_methods[key]
        outcome = b_out[key]["all"]
        p = fmt_p(holm[key]) if key in holm else r"\textemdash{}"
        if key == "flynav_core":
            p = r"$10^{-4}$\textsuperscript{\(\dagger\)}"
        return (label, b_sum[key]["params"], outcome["mean_min_clearance_mm"], outcome["pass_mean_min_clearance_mm"],
                outcome["flags"]["timeout"], m["mean_pct"], m["sd_pct"],
                [m["by_family"][f]["rate_pct"] for f in FAMILIES], p)

    def planner_row(key, label):
        eps = p3_by_preset[key]
        safe = [e for e in eps if e["safe_completed"]]
        rates = [100 * np.mean([e["safe_completed"] for e in eps if e["family"] == f]) for f in FAMILIES]
        return (label, None, 1000 * np.mean([e["min_clearance_m"] for e in eps]),
                1000 * np.mean([e["min_clearance_m"] for e in safe]), sum(e["timeout"] for e in eps),
                100 * len(safe) / len(eps), None, rates, r"\textemdash{}")

    def group(title, rows):
        # Rank each comparable metric within the displayed block, including ties.
        cols = [(p, to, avg, *fam) for _, p, _, _, to, avg, _, fam, _ in rows]
        best = []
        for i, col in enumerate(zip(*cols)):
            measured = [v for v in col if v is not None]
            optimum = min(measured) if i < 2 else max(measured)
            best.append(optimum if len(measured) > 1 else None)
        lines = [rf"\multicolumn{{11}}{{l}}{{\textit{{{title}}}}} \\"]
        for row, values in zip(rows, cols):
            label, p, clr, safe_clr, to, avg, sd, fam, p_text = row
            fields = [f"{p:,}" if p is not None else r"\textemdash{}", str(to), f"{avg:.1f}"]
            if sd is not None:
                fields[2] += rf" $\pm$ {sd:.1f}"
            fields.extend(f"{v:.1f}" for v in fam)
            for i, val in enumerate(values):
                if val is not None and best[i] is not None and np.isclose(val, best[i]):
                    fields[i] = rf"\textbf{{{fields[i]}}}"
            fields.insert(1, f"{clr:.0f} / {safe_clr:.0f}")
            lines.append(" & ".join([label, *fields, p_text]) + r" \\")
        return lines

    h = dm["heldout100_v2_suite"]["flynav_core_v2"]
    heldout = v2_sum["dev_heldout100"]["methods"]["flynav_core_v2"]
    ours = (r"DrosoNav", heldout["params"], h["all_clr_mm"], h["safe_clr_mm"], heldout["timeouts"], h["mean_pct"],
            h["sd_pct"], [h["by_family"][f] for f in FAMILIES], r"\textemdash{}")
    lines = [
        r"\begin{table*}[t]\centering",
        r"\caption{Safe passage by obstacle family in blind and held-out 3D layouts}\label{tab:main}",
        r"\begin{footnotesize}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrrrrr@{}}",
        r"\toprule",
        r"Policy & Params $\downarrow$ & Clr.\ (mm) & TO $\downarrow$ & Total (\%) $\uparrow$ & Stat. & Comp. & Cross. & Ret. & Dense & $p_{\mathrm{Holm}}$ \\",
        r"\midrule",
        *group("blind300: feature-matched neural policies (1,500 trials each)", [
            blind_row("flynav_core_v2", r"\textbf{DrosoNav (Ours)}"),
            blind_row("cfc_m2_matched", "CfC + M2 (1.2k)"),
            blind_row("gru_m2_matched", "GRU + M2 (1.2k)"),
            blind_row("gru_m2_large", "GRU + M2 large (30k)"),
            blind_row("gru_m2_maxpool_large", "GRU + M2 + MaxPool (32k)"),
        ]),
        r"\midrule",
        *group("blind300: retrained ablations and pre-shaping core", [
            blind_row("flynav_core_v2_retrain_no_retreat_turn", "No retreat/turn"),
            blind_row("flynav_core_v2_retrain_undirected_yield", "Undirected yield"),
            blind_row("flynav_core_v2_retrain_single_timescale", "No transient yaw readout"),
            blind_row("flynav_core", r"Base circuit$^a$"),
        ]),
        r"\midrule",
        *group("heldout100: transfer to layouts shared with classical planners", [
            ours, planner_row("astar_dynamic_mppi", r"A$^*$ + Dynamic MPPI 384$^b$"),
            planner_row("astar_dynamic_mppi_64", r"A$^*$ + Dynamic MPPI 64$^b$"),
            planner_row("astar_dwa", r"A$^*$ + DWA$^b$"), planner_row("apf", r"APF$^b$"),
        ]),
        r"\bottomrule\end{tabular*}",
        r"\end{footnotesize}\par",
        r"\parbox{\textwidth}{\scriptsize \textit{Note.} Total is mean safe passage (across-seed SD where applicable). "
        r"Stat., Comp., Cross., Ret., and Dense denote static clutter, competing walls, dynamic crossing, returning/rear, and dense mixed traffic. "
        r"TO counts timeouts. Clr.\ is mean minimum signed clearance across all/safe trials. Stopping outside a doorway can inflate clearance, so it is unranked. "
        r"$p_{\mathrm{Holm}}$ compares each of seven challengers to DrosoNav by paired layout bootstrap (10,000 draws). "
        r"$^a$Three seeds, 900 trials. $^\dagger$Exploratory, unadjusted comparison. $^b$Deterministic, 100 trials per planner (500 for DrosoNav).}",
        r"\end{table*}",
    ]
    TAB_OUT.mkdir(parents=True, exist_ok=True)
    (TAB_OUT / "table1_rss.tex").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


# ---------------------------------------------------------------------------
# TABLE II: Compact single-column compute & hardware latency perspective
# ---------------------------------------------------------------------------
def build_table2_compute():
    audit = json.loads((LOCAL_AUDIT / "compute_fairness.json").read_text(encoding="utf-8"))
    ca = json.loads((EVID_V2 / "confirmation_audit.json").read_text(encoding="utf-8"))
    timing = audit["timing"]
    model = audit["neural"]["flynav_core"]
    mem_mb = sum(model[k] for k in ("parameter_bytes", "buffer_bytes", "state_bytes")) / 1e6

    ops_live_64 = audit["classical"]["64"]["mean_ops_at_archived_replan_frequency"] / 1e6
    ops_live_384 = audit["classical"]["384"]["mean_ops_at_archived_replan_frequency"] / 1e6
    ops_8_64 = audit["classical_eight_slot_count"]["64"]["mean_ops_at_archived_replan_frequency"] / 1e6
    ops_8_384 = audit["classical_eight_slot_count"]["384"]["mean_ops_at_archived_replan_frequency"] / 1e6
    mb_64 = audit["classical"]["64"]["peak_traced_bytes"] / 1e6
    mb_384 = audit["classical"]["384"]["peak_traced_bytes"] / 1e6
    ops_core = model["total_under_scalar_convention"] / 1e6

    def fmt_ms(v):
        return f"{v:.2f}"

    def t_pair(name):
        r = timing[name]
        return f"{fmt_ms(r['mean_ms'])} ({fmt_ms(r['p95_ms'])})"

    p24 = ca["timing"]
    lines = [
        r"\begin{table}[t]\centering",
        r"\caption{Single-core decision cost and hardware latency}\label{tab:compute}",
        r"\begin{footnotesize}",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\begin{tabular}{lrrr}\toprule",
        r"Metric $\downarrow$ & \textbf{DrosoNav}$^a$ & MPPI 64 & MPPI 384 \\ \midrule",
        f"Ops/tick (M) & \\textbf{{{ops_core:.2f}}} & {ops_live_64:.2f} / {ops_8_64:.2f} & {ops_live_384:.2f} / {ops_8_384:.2f} \\\\",
        f"Memory (MB) & \\textbf{{{mem_mb:.2f}}} & {mb_64:.2f} & {mb_384:.2f} \\\\",
        f"OpenVINO FP32 (ms) & \\textbf{{{t_pair('flynav_core')}}} & {t_pair('openvino_64')} & {t_pair('openvino_384')} \\\\",
        f"TorchScript FP64 (ms) & \\textemdash{{}} & {t_pair('torchscript_64')} & {t_pair('torchscript_384')} \\\\",
        r"\midrule",
        r"\multicolumn{4}{l}{\textit{Idle single-core neural policies on \texttt{Pilot24} (median/P95 ms)}} \\",
        f"DrosoNav / Base core & \\multicolumn{{3}}{{r}}{{\\textbf{{{p24['flynav_core_v2']['median_ms']:.2f} ({p24['flynav_core_v2']['p95_ms']:.2f})}} \\;/\\; {p24['flynav_core']['median_ms']:.2f} ({p24['flynav_core']['p95_ms']:.2f})}} \\\\",
        f"GRU-MaxPool / CfC & \\multicolumn{{3}}{{r}}{{{p24['gru_m2_maxpool_large']['median_ms']:.2f} ({p24['gru_m2_maxpool_large']['p95_ms']:.2f}) \\;/\\; {p24['cfc_m2_matched']['median_ms']:.2f} ({p24['cfc_m2_matched']['p95_ms']:.2f})}} \\\\",
        r"Go2-W XT-16 full stack P95 & \multicolumn{3}{r}{\textbf{216--217 ms} (end-to-end)} \\",
        r"\bottomrule\end{tabular}",
        r"\end{footnotesize}\par",
        r"\parbox{\columnwidth}{\scriptsize $^a$Pilot24 times 12 base layouts in both mirror orientations. Shared windows (360 ticks, mean/P95) use the 905p core: 207k ops/tick (56.2k matrix FLOPs, $20$--$153\times$ fewer ops than MPPI). "
        r"Resident memory is 29.7~kB ($250$--$1{,}500\times$ smaller than MPPI peak allocations). MPPI ops use live/eight-slot counts. The idle run times the 912p policy separately.}",
        r"\end{table}",
    ]
    (TAB_OUT / "table_compute.tex").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


# ---------------------------------------------------------------------------
# FIG 1: 3-regime legged encounter geometry + 912-param factorized circuit
# ---------------------------------------------------------------------------
def render_fig1_overview():
    metrics = json.loads((EVID_V2 / "derived_metrics.json").read_text(encoding="utf-8"))["blind300_methods"]
    ours = metrics["flynav_core_v2"]
    regimes = ours["by_pattern"]
    dense_gain = regimes["interleaved"]["rate_pct"] - metrics["flynav_core"]["by_pattern"]["interleaved"]["rate_pct"]
    fig = plt.figure(figsize=(7.12, 2.55))
    ax_l = fig.add_axes([0.004, 0.02, 0.335, 0.95])
    ax_r = fig.add_axes([0.352, 0.02, 0.644, 0.95])
    for ax in (ax_l, ax_r):
        ax.set_axis_off()

    # Panel A: three local encounters.
    ax_l.set_xlim(0, 10.2)
    ax_l.set_ylim(0, 9.5)
    ax_l.text(0.0, 9.10, "A. Three contradictory encounters", fontsize=7.2, fontweight="bold", color="#1a252f")

    # 1. Shifted narrow doorway
    ax_l.add_patch(FancyBboxPatch((0.1, 6.22), 9.95, 2.52, boxstyle="round,pad=0.06,rounding_size=0.22",
                                  fc="#f4f7fb", ec="#b6c7dc", lw=0.8))
    ax_l.text(0.32, 8.34, "1. Shifted doorway (narrow aperture)", fontsize=6.3, fontweight="bold", color="#224c78")
    # Two wall blocks forming a narrow shifted gap
    ax_l.add_patch(Rectangle((2.85, 7.62), 0.55, 0.54, fc="#5c6c7d", ec="#2c3742", lw=0.75))
    ax_l.add_patch(Rectangle((2.85, 6.36), 0.55, 0.68, fc="#5c6c7d", ec="#2c3742", lw=0.75))
    ax_l.add_patch(Rectangle((0.60, 6.96), 1.25, 0.72, fc="#05766f", ec="#034844", lw=0.8))
    ax_l.text(1.22, 7.32, "Go2", ha="center", va="center", color="white", fontsize=5.8, fontweight="bold")
    ax_l.annotate("", xy=(4.20, 7.34), xytext=(1.90, 7.32),
                  arrowprops=dict(arrowstyle="-|>", color="#05766f", lw=1.35))
    ax_l.text(4.55, 7.56, "Commit through opening", fontsize=5.9, fontweight="bold", color="#05766f")
    ax_l.text(4.55, 6.66, f"Ours {regimes['shifted_apertures']['rate_pct']:.1f}% vs.\nRNNs 0–0.7%", fontsize=5.7, linespacing=1.05, color="#034844", fontweight="bold")

    # 2. Oblique crossing / return
    ax_l.add_patch(FancyBboxPatch((0.1, 3.24), 9.95, 2.52, boxstyle="round,pad=0.06,rounding_size=0.22",
                                  fc="#f3f9f8", ec="#b4d2cd", lw=0.8))
    ax_l.text(0.32, 5.36, "2. Forward crossing / oblique return", fontsize=6.3, fontweight="bold", color="#05766f")
    ax_l.add_patch(Rectangle((1.15, 3.86), 1.25, 0.72, fc="#05766f", ec="#034844", lw=0.8))
    ax_l.text(1.77, 4.22, "Go2", ha="center", va="center", color="white", fontsize=5.8, fontweight="bold")
    ax_l.add_patch(Rectangle((3.55, 4.44), 0.74, 0.48, fc="#c0392b", ec="#7a1e16", lw=0.75, alpha=0.92))
    ax_l.annotate("", xy=(2.90, 3.60), xytext=(3.92, 4.44),
                  arrowprops=dict(arrowstyle="-|>", color="#c0392b", lw=1.25))
    ax_l.annotate("", xy=(0.32, 4.22), xytext=(1.10, 4.22),
                  arrowprops=dict(arrowstyle="-|>", color="#05766f", lw=1.35))
    ax_l.text(4.55, 4.56, "Withdraw & steer to tail", fontsize=5.9, fontweight="bold", color="#05766f")
    ax_l.text(4.55, 3.66, f"Ours {regimes['arc']['rate_pct']:.1f}% arcs\n{dense_gain:+.1f} pp dense vs. base", fontsize=5.6, linespacing=1.05, color="#034844", fontweight="bold")

    # 3. Rear pursuit
    ax_l.add_patch(FancyBboxPatch((0.1, 0.26), 9.95, 2.52, boxstyle="round,pad=0.06,rounding_size=0.22",
                                  fc="#fdf6f5", ec="#e2bcb7", lw=0.8))
    ax_l.text(0.32, 2.38, "3. Rear pursuit (tight follower)", fontsize=6.3, fontweight="bold", color="#a93226")
    ax_l.add_patch(Rectangle((0.36, 0.90), 0.70, 0.64, fc="#c0392b", ec="#7a1e16", lw=0.75, alpha=0.92))
    ax_l.annotate("", xy=(1.86, 1.22), xytext=(1.10, 1.22),
                  arrowprops=dict(arrowstyle="-|>", color="#c0392b", lw=1.25))
    ax_l.add_patch(Rectangle((2.04, 0.86), 1.25, 0.72, fc="#05766f", ec="#034844", lw=0.8))
    ax_l.text(2.66, 1.22, "Go2", ha="center", va="center", color="white", fontsize=5.8, fontweight="bold")
    ax_l.annotate("", xy=(4.24, 1.22), xytext=(3.34, 1.22),
                  arrowprops=dict(arrowstyle="-|>", color="#05766f", lw=1.35))
    ax_l.text(4.55, 1.56, "Hold speed (yield w = 0)", fontsize=5.9, fontweight="bold", color="#05766f")
    ax_l.text(4.55, 0.70, f"Ours {regimes['rear']['rate_pct']:.1f}% vs.\nRNNs 52–63%", fontsize=5.7, linespacing=1.05, color="#034844", fontweight="bold")

    # Panel B: module roles and recurrent state.
    ax_r.set_xlim(0, 18.55)
    ax_r.set_ylim(0, 7.6)
    ax_r.text(0.0, 7.22, "B. DrosoNav factorized circuit (912 params, 81 state scalars, ~1 ms/tick)",
              fontsize=7.35, fontweight="bold", color="#1a252f")

    ax_r.text(4.36, 6.54, f"{ours['mean_pct']:.1f}% blind300 | 0 wall hits / 3,000 trials",
              ha="center", va="center", fontsize=5.55, color="white", fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.58", fc="#04665f", ec="none"))

    # Provenance legend pills
    ax_r.add_patch(FancyBboxPatch((9.15, 6.26), 4.75, 0.56, boxstyle="round,pad=0.04,rounding_size=0.15",
                                  fc="#e5f4f2", ec="#05766f", lw=0.85))
    ax_r.text(11.52, 6.54, r"$\mathit{Drosophila}$-inspired motif", ha="center", va="center", fontsize=5.7, color="#044f4a", fontweight="bold")
    ax_r.add_patch(FancyBboxPatch((14.20, 6.26), 3.80, 0.56, boxstyle="round,pad=0.04,rounding_size=0.15",
                                  fc="#edf2f7", ec="#4f6478", lw=0.85))
    ax_r.text(16.10, 6.54, "Engineered prior", ha="center", va="center", fontsize=5.7, color="#2b3d4f", fontweight="bold")

    def box(x, y, w, h, title, sub, kind="eng"):
        fc, ec, tc = {
            "bio": ("#e5f4f2", "#05766f", "#034540"),
            "mix": ("#ebf5f0", "#2f7d6e", "#1d4a41"),
            "eng": ("#edf2f7", "#4f6478", "#243342"),
            "io":  ("#f8f9fa", "#8896a3", "#2c353d"),
        }[kind]
        ax_r.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.18",
                                      fc=fc, ec=ec, lw=0.9, zorder=3))
        ax_r.text(x + w / 2, y + h * 0.69, title, ha="center", va="center", fontsize=5.65 if title.startswith(("M2", "M5")) else 6.0, fontweight="bold", color=tc, zorder=4)
        ax_r.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center", fontsize=5.25, color="#3b4854", zorder=4)

    def arrow(p1, p2, color="#3f5060", rad=0.0, ls="-"):
        ax_r.add_patch(FancyArrowPatch(p1, p2, connectionstyle=f"arc3,rad={rad}",
                                       arrowstyle="-|>", mutation_scale=7.5, lw=0.95,
                                       linestyle=ls, color=color, zorder=2))

    box(0.08, 2.75, 2.38, 2.15, "Causal Input", "Ego (13d) +\n8 tracks (10 Hz)", "io")
    box(2.96, 2.75, 2.68, 2.15, "M1: Sensory", "64-col + 9 probes\n26 p. (shared)", "eng")
    box(6.06, 4.02, 3.03, 1.65, "M2: Aperture [1]", "Motion veto\n17 p. | 1 state", "eng")
    box(9.46, 4.02, 2.66, 1.65, "M3: Compare", "PFL3 steer, brake\n7 p. (bio+eng)", "mix")
    box(12.64, 2.75, 2.74, 2.15, "M4: Motor", "DNa02 / DNa01\n849 p. | 48 states", "bio")
    box(6.28, 0.85, 5.45, 1.68, "M5: Source-Aware Yield [2, 3]", "Commit/retreat + yield-turn\n13 p. | 32 states", "eng")
    box(15.75, 2.75, 2.42, 2.15, "Cmd + Gait", r"$(\tilde v,\tilde\omega)\to(v,\omega)$" + "\n50 Hz Go2", "io")

    arrow((2.55, 3.82), (2.87, 3.82))
    arrow((5.73, 4.28), (6.09, 4.78))
    arrow((9.03, 4.85), (9.37, 4.85))
    arrow((12.21, 4.78), (12.55, 4.28))
    arrow((5.73, 3.55), (12.55, 3.55), ls="--", color="#6c7d8f")
    arrow((5.73, 2.98), (6.20, 1.80))
    arrow((11.82, 1.75), (12.55, 2.95), color="#05766f")
    arrow((15.47, 3.82), (15.81, 3.82))

    # Recurrent states in the three modules with memory.
    ax_r.text(7.56, 5.82, r"state: $\eta_t$", ha="center", va="bottom", fontsize=5.75, color="#4f6478")
    ax_r.text(14.01, 5.06, r"state: $f_t,\, a_t,\, s_t$", ha="center", va="bottom", fontsize=5.75, color="#05766f")
    ax_r.text(9.00, 0.16, r"8 tracks × 4 scalars: key $\kappa_i$ + 3-state memory (incl. $y_{t,i}$)",
              ha="center", va="bottom", fontsize=5.65, color="#4f6478")
    ax_r.text(14.70, 1.48, r"yield $w_{t,i}$, retreat $r_t$," + "\n" + r"turn $\delta\omega_t$", ha="center", va="center",
              fontsize=5.55, color="#05766f", fontweight="bold")

    save_pdf(fig, FIG_OUT / "fig_rss_overview.pdf", also_print=True)
    plt.close(fig)


# ---------------------------------------------------------------------------
# FIG 2: Locked blind300 contrasts (forest plot) + submode regime breakdown
# ---------------------------------------------------------------------------
def render_fig2_blind300():
    v2_sum = json.loads((EVID_V2 / "v2_summary.json").read_text(encoding="utf-8"))
    ca = json.loads((EVID_V2 / "confirmation_audit.json").read_text(encoding="utf-8"))
    dm = json.loads((EVID_V2 / "derived_metrics.json").read_text(encoding="utf-8"))

    inf = v2_sum["blind300"]["inference"]["contrasts_vs_ref"]
    holm = ca["locked_holm"]
    bm = dm["blind300_methods"]

    fig = plt.figure(figsize=(7.12, 2.58))
    ax_l = fig.add_axes([0.195, 0.165, 0.300, 0.700])
    ax_r = fig.add_axes([0.575, 0.165, 0.415, 0.635])

    fig.text(0.008, 0.975, "A. Locked blind300 contrasts (150 layouts, 95% CI)",
             fontsize=7.2, fontweight="bold", color="#1a252f", ha="left", va="top")
    fig.text(0.545, 0.975, "B. Regime breakdown behind gaps (blind300)",
             fontsize=7.2, fontweight="bold", color="#1a252f", ha="left", va="top")

    # Panel A: Forest plot
    order = [
        ("flynav_core_v2_retrain_single_timescale", "No transient yaw readout", "ns"),
        ("flynav_core_v2_retrain_undirected_yield", "Undirected yield (ret.)", "ns"),
        ("flynav_core_v2_retrain_no_retreat_turn", "No retreat/turn (ret.)", "sig"),
        ("flynav_core", "Base circuit (905p, 3s)", "base"),
        ("cfc_m2_matched", "CfC + M2 (1.2k)", "sig"),
        ("gru_m2_matched", "GRU + M2 (1.2k)", "sig"),
        ("gru_m2_large", "GRU + M2 large (30k)", "sig"),
        ("gru_m2_maxpool_large", "GRU + M2 + MaxPool (32k)", "sig"),
    ]
    colors = {"sig": "#c0392b", "ns": "#4f6478", "base": "#c47b19"}

    ax_l.axhspan(-0.55, 3.5, color="#fae8e4", zorder=0)
    ax_l.axvline(0, color="#05766f", lw=1.35, ls="--", zorder=2)
    ax_l.text(0.55, 4.75, "DrosoNav\n90.8%", color="#04665f", fontsize=5.6, fontweight="bold")
    ax_l.text(0.98, 0.025, f"All 4 RNNs: Holm p = {holm['cfc_m2_matched']:.4f}",
              transform=ax_l.transAxes, ha="right", va="bottom", fontsize=5.45, color="#91392c", bbox=dict(fc="white", ec="none", pad=0.7))
    ys = np.arange(len(order))[::-1]
    for y, (key, label, kind) in zip(ys, order):
        row = inf[key]
        center = row["diff_pp"]
        lo, hi = row["ci_pp"]
        col = colors[kind]
        fmt = "D" if kind == "base" else "o"
        ax_l.errorbar(
            center, y, xerr=[[center - lo], [hi - center]],
            fmt=fmt, ms=3.8, capsize=2.1, color=col, ecolor=col, lw=1.35, zorder=3,
        )
        annotation = f"{center:+.1f}"
        if key in ("flynav_core", "flynav_core_v2_retrain_undirected_yield"):
            star = "*" if key.endswith("undirected_yield") else ""
            digits = 1 if key == "flynav_core" else 0
            annotation += f" ({row['clearance_diff_mm']:+.{digits}f} mm{star})"
        elif key.endswith("no_retreat_turn"):
            annotation += "*"
        # Locate labels on the side with more room.
        ax_l.text(hi + 0.7 if y < 4 else lo - 0.7, y, annotation.replace("-", "−"),
                  ha="left" if y < 4 else "right", va="center", fontsize=5.8, color=col)

    ax_l.set_yticks(ys)
    ax_l.set_yticklabels([lbl for _, lbl, _ in order], fontsize=6.4)
    ax_l.tick_params(axis="y", length=0, pad=3.5)
    ax_l.set_xlim(-24, 7.0)
    ax_l.set_xticks([-20, -15, -10, -5, 0])
    ax_l.set_ylim(-1.25, len(order) - 0.45)
    ax_l.set_xlabel("Paired passage difference vs. DrosoNav (pp)", fontsize=6.8)
    ax_l.spines["left"].set_visible(False)
    ax_l.yaxis.grid(False)

    # Significance and the exploratory base comparison are defined in the caption.

    # Panel B: 5 key diagnostic regimes
    regimes = [
        ("shifted_apertures", "Shifted\napert."),
        ("rear", "Rear\npursuit"),
        ("arc", "Oblique\narcs"),
        ("interleaved", "Dense\nmixed"),
        ("cut_in", "Cut-in"),
    ]
    bars_cfg = [
        ("flynav_core_v2", "DrosoNav (Ours)", "#05766f"),
        ("flynav_core", "Base (905p)", "#8abdb7"),
        ("cfc_m2_matched", "CfC+M2", "#2563a6"),
        ("gru_m2_maxpool_large", "GRU-MP (32k)", "#7b4b94"),
        ("flynav_core_v2_retrain_no_retreat_turn", "No ret./turn", "#cc5b47"),
    ]
    x = np.arange(len(regimes))
    w = 0.155
    offsets = (np.arange(len(bars_cfg)) - 2.0) * (w + 0.008)
    for idx, (mkey, mlabel, col) in enumerate(bars_cfg):
        vals = [bm[mkey]["by_pattern"][pat]["rate_pct"] for pat, _ in regimes]
        is_ours = mkey == "flynav_core_v2"
        bars = ax_r.bar(x + offsets[idx], vals, width=w, color=col, label=mlabel, zorder=3,
                        edgecolor="#034844" if is_ours else "none", linewidth=0.65)
        for j, (b, v) in enumerate(zip(bars, vals)):
            if is_ours or (j == 1 and v < 65) or (j in (3, 4) and mkey == "flynav_core"):
                ax_r.text(b.get_x() + w / 2, v + 1.7, f"{v:.0f}", ha="center", va="bottom",
                          fontsize=5.6, color="#034844" if is_ours else "#252c33", fontweight="bold")
    ax_r.text((offsets[2] + offsets[3]) / 2, 3.8, "0–0.7%", ha="center", va="bottom",
              fontsize=5.25, fontweight="bold", bbox=dict(facecolor="white", edgecolor="none", pad=0.5))

    ax_r.set_xticks(x)
    ax_r.set_xticklabels([lbl for _, lbl in regimes], fontsize=6.4)
    ax_r.set_ylim(0, 112)
    ax_r.set_yticks([0, 25, 50, 75, 100])
    ax_r.set_ylabel("Safe passage (%)", fontsize=6.8)
    ax_r.xaxis.grid(False)
    ax_r.tick_params(axis="x", length=0, pad=3)
    ax_r.legend(loc="upper center", bbox_to_anchor=(0.48, 1.18), ncol=5, frameon=False,
                fontsize=5.25, handlelength=0.85, columnspacing=0.45, handletextpad=0.22)

    save_pdf(fig, FIG_OUT / "fig_rss_blind300_contrasts.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# FIG 3: Combined causal dissection (Left: v2.2 retrained + v1 frozen heatmap;
#        Right: recorded MuJoCo internal-state & velocity trajectories)
# ---------------------------------------------------------------------------
def render_fig3_mechanisms_combined():
    dm = json.loads((EVID_V2 / "derived_metrics.json").read_text(encoding="utf-8"))["blind300_methods"]
    audit = json.loads((LOCAL_AUDIT / "mechanism_matrix.json").read_text(encoding="utf-8"))["methods"]
    p3_eps = json.loads((RUN_V3 / "heldout100" / "benchmark_summary.json").read_text(encoding="utf-8"))["episodes"]
    cases = json.loads((RUN_V3 / "figures" / "mechanism_cases.json").read_text(encoding="utf-8"))["selected"]

    # Columns: All | Stat. | Cross. | Ret. | Dense | Apert. | Arc | Rear (omit Walls = all 0)
    fams_h = ("static_clutter", "dynamic_crossing", "returning_and_rear", "dense_mixed")
    pats_h = ("shifted_apertures", "arc", "rear")

    # Top block: equal-budget retrained ablations (blind300, 5 seeds)
    ref_v2 = dm["flynav_core_v2"]
    v2_rows_cfg = [
        ("flynav_core_v2_retrain_no_retreat_turn", "No retreat/turn (ret., 5s)"),
        ("flynav_core_v2_retrain_undirected_yield", "Undirected yield (ret., 5s)"),
        ("flynav_core_v2_retrain_single_timescale", "No transient yaw readout"),
    ]
    mat_rows, row_labels = [], []
    for k, lbl in v2_rows_cfg:
        d = dm[k]
        vals = [d["mean_pct"] - ref_v2["mean_pct"]]
        vals += [d["by_family"][f]["rate_pct"] - ref_v2["by_family"][f]["rate_pct"] for f in fams_h]
        vals += [d["by_pattern"][p]["rate_pct"] - ref_v2["by_pattern"][p]["rate_pct"] for p in pats_h]
        mat_rows.append(vals)
        row_labels.append(lbl)

    # Bottom block: frozen circuit lesions on the 905-param base circuit (heldout100, 3 seeds / s101)
    v1_rows_cfg = [
        ("core_no_pfl3", "Linear PFL3 (frz, 3s)"),
        ("core_no_mutual_inhib", "No mutual inhib. (frz, 3s)"),
        ("core_no_intent_no_mutual_inhib", "No intent+inhib. (frz, 3s)"),
        ("core_m2_no_aperture_corridor", "No apert./corridor (frz, s101)"),
        ("core_undirected_yield", "Undirected yield (frz, s101)"),
        ("core_global_clamp", "Global clamp (frz, s101)"),
    ]
    for k, lbl in v1_rows_cfg:
        row = audit[k]
        nseeds = len(row["presets"])
        full = audit["flynav_core"]["presets"] if nseeds == 3 else ["flynav_core_s101"]
        matched = [ep for ep in p3_eps if ep["preset"] in full]
        paired = row["paired"]
        vals = [paired["delta_pp"]] + [paired["delta_pp_by_family"][f] for f in fams_h]
        for pat in pats_h:
            base = [int(ep["safe_completed"]) for ep in matched if ep["pattern"] == pat]
            item = row["pattern"][pat]
            vals.append(100.0 * (item["passed"] - sum(base)) / len(base))
        mat_rows.append(vals)
        row_labels.append(lbl)

    mat = np.asarray(mat_rows)

    fig = plt.figure(figsize=(7.12, 2.62))
    ax_hm = fig.add_axes([0.218, 0.160, 0.372, 0.675])
    # Right side: 2x2 trajectory mini-grid
    ax_t00 = fig.add_axes([0.662, 0.495, 0.153, 0.285])
    ax_t01 = fig.add_axes([0.837, 0.495, 0.153, 0.285], sharey=ax_t00)
    ax_t10 = fig.add_axes([0.662, 0.145, 0.153, 0.285], sharex=ax_t00)
    ax_t11 = fig.add_axes([0.837, 0.145, 0.153, 0.285], sharex=ax_t01, sharey=ax_t10)
    t_axes = np.array([[ax_t00, ax_t01], [ax_t10, ax_t11]])

    fig.text(0.006, 0.980, "A. Circuit dissection (ret. blind300; frz heldout100)",
             fontsize=6.95, fontweight="bold", color="#1a252f", ha="left", va="top")
    fig.text(0.625, 0.980, "B. Internal state vs. velocity",
             fontsize=6.95, fontweight="bold", color="#1a252f", ha="left", va="top")

    cmap = LinearSegmentedColormap.from_list("passage", ["#8c3019", "#e99971", "#faf9f5", "#85c6bc", "#116357"])
    norm = SymLogNorm(linthresh=6, vmin=-100, vmax=100, base=10)
    im = ax_hm.imshow(mat, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
    ax_hm.set_yticks(range(len(row_labels)))
    ax_hm.set_yticklabels(row_labels, fontsize=6.15)
    ax_hm.set_xticks(range(8))
    ax_hm.set_xticklabels(["All", "Stat.", "Cross.", "Ret.", "Dense", "Apert.", "Arc", "Rear"], fontsize=6.2)
    ax_hm.tick_params(length=0, top=True, labeltop=True, bottom=False, labelbottom=False, pad=2.5)
    for i, r in enumerate(mat):
        for j, v in enumerate(r):
            txt = "0" if abs(v) < 0.05 else f"{v:+.1f}".rstrip("0").rstrip(".").replace("-", "\u2212")
            ink = "white" if abs(v) >= 34 else "#1b2022"
            ax_hm.text(j, i, txt, ha="center", va="center", color=ink, fontsize=5.95,
                       fontweight="bold" if round(v, 1) <= -8.0 else "normal")
    for x in (0.5, 4.5):
        ax_hm.axvline(x, color="#4f585c", lw=0.8)
    ax_hm.axhline(2.5, color="#1a252f", lw=1.15)
    ax_hm.axhline(5.5, color="#7a848a", lw=0.65, ls="--")
    for s in ax_hm.spines.values():
        s.set_visible(False)
    ax_hm.grid(False)

    cax = fig.add_axes([0.275, 0.072, 0.255, 0.028])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-100, -20, -5, 0, 5, 20])
    cb.set_ticklabels(["\u2212100", "\u221220", "\u22125", "0", "+5", "+20"])
    cb.ax.tick_params(labelsize=5.6, length=1.8, pad=1.0)
    cb.outline.set_visible(False)
    fig.text(0.268, 0.084, r"$\Delta$ pass (pp)", ha="right", va="center", fontsize=6.0)

    # Panel B: Recorded MuJoCo internal-state traces (v1 heldout100)
    episodes = {(r["preset"], r["case"]): r for r in p3_eps}
    panels = [
        ("arc", "Oblique return", cases["arc"]),
        ("rear", "Rear pursuit", cases["rear"]),
    ]
    methods = [
        ("flynav_core_s101", "Core (s101)", "#05766f", "-", 1.85),
        ("core_global_clamp", "Global clamp", "#c0392b", "--", 1.15),
        ("astar_dynamic_mppi", "MPPI 384", "#2563a6", ":", 1.25),
    ]
    for col, (kind, title, spec) in enumerate(panels):
        cname = spec["case"]
        t0, t1 = spec["encounter"]
        t_axes[0, col].set_title(title, pad=3.5, fontsize=6.5, fontweight="bold")
        for mkey, mlabel, mcol, ls, lw in methods:
            row = episodes[mkey, cname]
            with np.load(episode_file(row["source"])) as data:
                t = data["time"]
                vx = data["true_twist"][:, 0]
            t_axes[0, col].plot(t, vx, color=mcol, ls=ls, lw=lw, label=mlabel if col == 0 else None,
                                zorder=4 if mkey == "flynav_core_s101" else 3)
            if row["contact_events"]:
                th = row["contact_events"][0]["geometry_time_s"]
                vh = float(np.interp(th, t, vx))
                t_axes[0, col].plot(th, vh, marker="x", ms=4.8, mew=1.35, color=mcol, zorder=6)
            trace = json.loads(episode_file(row["neural_trace"]).read_text(encoding="utf-8"))
            if trace and "upstream_withdrawal" in trace[0]:
                tt = [v["time_s"] for v in trace]
                ww = [v["upstream_withdrawal"] for v in trace]
                t_axes[1, col].plot(tt, ww, color=mcol, ls=ls, lw=lw, zorder=4 if mkey == "flynav_core_s101" else 3)
        xmin = max(0.0, t0 - 1.2 if kind == "arc" else 0.0)
        xmax = t1 + (1.1 if kind == "arc" else 1.2)
        for r_i in range(2):
            t_axes[r_i, col].axvspan(t0, t1, color="#90a0aa", alpha=0.14, lw=0, zorder=1)
            t_axes[r_i, col].set_xlim(xmin, xmax)
            t_axes[r_i, col].tick_params(labelsize=5.8)
        t_axes[0, col].axhline(0.0, color="#6d7880", lw=0.55, zorder=1)
        plt.setp(t_axes[0, col].get_xticklabels(), visible=False)
        t_axes[1, col].set_xlabel("Time (s)", fontsize=6.2, labelpad=1.5)

    plt.setp(ax_t01.get_yticklabels(), visible=False)
    plt.setp(ax_t11.get_yticklabels(), visible=False)
    ax_t00.set_ylabel("Fwd vel.\n(m/s)", fontsize=6.2, labelpad=2)
    ax_t00.set_ylim(-0.32, 1.08)
    ax_t00.set_yticks([0.0, 0.5, 1.0])
    ax_t10.set_ylabel("Yield $w$", fontsize=6.2, labelpad=2)
    ax_t10.set_ylim(-0.06, 1.08)
    ax_t10.set_yticks([0.0, 0.5, 1.0])

    for ax, note in zip((ax_t10, ax_t11), ("Withdraws → clears", "w = 0 (silent) → holds speed")):
        ax.text(0.5, -0.48, note, transform=ax.transAxes, ha="center", va="top",
                color="#04665f", fontsize=5.25, fontweight="bold")

    h, l = ax_t00.get_legend_handles_labels()
    h.append(Line2D([], [], color="#333333", marker="x", ls="none", ms=4.5, mew=1.25, label="Hit"))
    l.append("Hit")
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.822, 0.918), ncol=4, frameon=False,
               fontsize=5.45, handlelength=1.05, columnspacing=0.40, handletextpad=0.20)

    save_pdf(fig, FIG_OUT / "fig_rss_mechanisms_combined.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# FIG 4: 0/100/200 ms 3D closed-loop delay sweep + Go2-W field sensitivity
# ---------------------------------------------------------------------------
def render_fig4_delay_transfer():
    dm = json.loads((EVID_V2 / "derived_metrics.json").read_text(encoding="utf-8"))["delay_sweep_ci"]
    sens = json.loads((P0_DIR / "go2w_sensitivity.json").read_text(encoding="utf-8"))["conditions"]

    fig = plt.figure(figsize=(3.48, 3.22))
    ax_top = fig.add_axes([0.145, 0.500, 0.840, 0.315])
    ax_bot = fig.add_axes([0.355, 0.100, 0.625, 0.260])

    fig.text(0.012, 0.985, "A. 3D MuJoCo closed-loop delay sweep (heldout100, 95% CI)",
             fontsize=6.85, fontweight="bold", color="#1a252f", ha="left", va="top")
    fig.text(0.012, 0.415, "B. Pre-shaping 905p core on Go2-W replay (11 traversals)",
             fontsize=6.85, fontweight="bold", color="#1a252f", ha="left", va="top")

    delays = np.array([0, 100, 200], dtype=float)
    series = [
        ("flynav_core_v2", "DrosoNav (912p)", "#05766f", "-", "o", 2.15, 0.0),
        ("flynav_core", "Base (905p, 3s)", "#4f9b93", "--", "s", 1.25, -2.5),
        ("cfc_m2_matched", "CfC+M2", "#2563a6", "-", "^", 1.25, 2.5),
        ("gru_m2_maxpool_large", "GRU-MP (32k)", "#7b4b94", "-.", "d", 1.15, -4.5),
        ("gru_m2_large", "GRU (30k)", "#b383c7", ":", "v", 1.10, 4.5),
    ]
    for key, lbl, col, ls, mk, lw, dx in series:
        ys = np.array([dm[str(int(d))][key]["rate_pct"] for d in delays])
        lo = np.array([ys[i] - dm[str(int(d))][key]["ci95_pct"][0] for i, d in enumerate(delays)])
        hi = np.array([dm[str(int(d))][key]["ci95_pct"][1] - ys[i] for i, d in enumerate(delays)])
        ax_top.errorbar(
            delays + dx, ys, yerr=[lo, hi], color=col, ls=ls, marker=mk, ms=4.4 if key == "flynav_core_v2" else 3.5, lw=lw,
            capsize=1.8, elinewidth=0.75, label=lbl, zorder=5 if key == "flynav_core_v2" else 3,
        )

    ours = [dm[str(int(d))]["flynav_core_v2"]["rate_pct"] for d in delays]
    for d, value, offset in zip(delays, ours, ((7, 1), (-12, 8), (-10, 8))):
        ax_top.annotate(f"{value:.1f}%", (d, value), xytext=offset, textcoords="offset points",
                        ha="left" if d == 0 else "center", fontsize=5.65, color="#034844", fontweight="bold")
    rnn_rates = [v["rate_pct"] for k, v in dm["200"].items() if k.startswith(("cfc_", "gru_"))]
    ax_top.annotate("", xy=(188, ours[-1]), xytext=(188, max(rnn_rates)),
                    arrowprops=dict(arrowstyle="<->", lw=0.9, color="#034844", shrinkA=0, shrinkB=0))
    advantage = f"+{ours[-1] - max(rnn_rates):.1f}–{ours[-1] - min(rnn_rates):.1f} pp vs. RNNs"
    ax_top.text(147, 61.2, advantage, ha="center", va="bottom", fontsize=5.7, color="#034844", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.88))

    # Mark measured Go2-W PandarXT-16 P95 hardware pipeline latency (216-217 ms)
    ax_top.axvline(216.5, color="#c0392b", lw=0.9, ls="--", zorder=2)
    ax_top.text(213.0, 99.5, "XT-16 P95\n(217 ms)", ha="right", va="top",
                fontsize=5.4, color="#a93226", fontweight="bold")

    ax_top.set_xlim(-14, 232)
    ax_top.set_xticks([0, 100, 200])
    ax_top.set_xticklabels(["0 ms", "100 ms", "200 ms"], fontsize=6.4)
    ax_top.set_ylim(58, 100)
    ax_top.set_yticks([60, 70, 80, 90, 100])
    ax_top.set_ylabel("Safe passage (%)", fontsize=6.6)
    ax_top.legend(loc="upper center", bbox_to_anchor=(0.48, 1.38), ncol=3, frameon=False,
                  fontsize=5.35, handlelength=1.25, columnspacing=0.65, handletextpad=0.25)

    # Panel B: Go2-W kinematic sensitivity (showing geometry resilience vs delay collapse)
    geom_shifts = [sens[k]["flynav_core"]["passed"] for k in sens if k.startswith(("x_", "y_"))]
    geom_sizes = [sens[k]["flynav_core"]["passed"] for k in sens if "half" in k or "both" in k]
    items = [
        ("Nominal (1.0x delay)", sens["nominal"]["flynav_core"]["passed"], "#05766f"),
        (f"Center shifts (12 cond., min)", min(geom_shifts), "#4f6478"),
        (f"Size errors (9 cond., min)", min(geom_sizes), "#4f6478"),
        ("Actuator delay 1.2x", sens["delay_1.2"]["flynav_core"]["passed"], "#d9822b"),
        ("Actuator delay 1.5x", sens["delay_1.5"]["flynav_core"]["passed"], "#c0392b"),
    ]
    y_pos = np.arange(len(items))[::-1]
    for y, (lbl, val, col) in zip(y_pos, items):
        ax_bot.barh(y, val, height=0.62, color=col, zorder=3)
        ax_bot.text(val + 0.25, y, f"{val}/11", ha="left", va="center", fontsize=6.0, fontweight="bold", color="#222222")
    ax_bot.set_yticks(y_pos)
    ax_bot.set_yticklabels([lbl for lbl, _, _ in items], fontsize=5.95)
    ax_bot.set_xlim(0, 12.6)
    ax_bot.set_xticks([0, 3, 6, 9, 11])
    ax_bot.set_xlabel("Safe Go2-W kinematic traversals (out of 11)", fontsize=6.4, labelpad=2)
    ax_bot.tick_params(axis="y", length=0, pad=3)
    ax_bot.spines["left"].set_visible(False)
    ax_bot.yaxis.grid(False)

    save_pdf(fig, FIG_OUT / "fig_rss_delay_transfer.pdf")
    plt.close(fig)


if __name__ == "__main__":
    import sys
    name = "drosonav_v2_2_perfect"
    candidates = (PAPER / "runs" / name, PAPER / name, PAPER.parent, REPO / "runs" / name)
    supplement = next(p for p in candidates if (p / "paper_primary.json").is_file())
    EVID_V2 = supplement / "paper" / "figure_inputs"
    sys.path.insert(0, str(supplement))
    from render_rss_supplement import render_supplement
    setup_style()
    render_fig1_overview()
    render_fig2_blind300()
    render_supplement(supplement, FIG_OUT, TAB_OUT)
