"""Presentation-only repair of overlapping labels, using saved analysis tables."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from configuration import ROOT
from analyze import read_json, COLORS, MODEL_ORDER


def main():
    work=read_json(ROOT/"working_points.json")
    curves=read_json(ROOT/"calibration"/work["revision"]/"tradeoff.json")
    summary=pd.read_csv(ROOT/"test_summary.csv")
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout="constrained")
    for model in MODEL_ORDER:
        items=[x for x in curves if x["model"]==model]
        x=np.array([i["all_scenarios"]["false_slow"]*100 for i in items])
        y=np.array([i["all_scenarios"]["collision"]*100 for i in items])
        axes[0].scatter(x,y,color=COLORS[model],s=18,label=model,alpha=.65)
    axes[0].axvline(5,color="black",ls="--",lw=.8,label="5% budget")
    axes[0].set(title="Calibration: pooled C/D",
                xlabel="Nominal-safe false slowing (%)",ylabel="Collision (%)",xlim=(0,50))
    axes[0].legend(ncol=3)
    points={}
    for model in MODEL_ORDER:
        f=summary[(summary.condition=="D")&(summary.configuration==model)].set_index("metric")
        x,y=f.loc["false_slow"],f.loc["collision"]
        key=(round(x["value"],10),round(y["value"],10))
        if key not in points:
            points[key]=[[],x,y]
        points[key][0].append(model)
    for _,(models,x,y) in points.items():
        axes[1].errorbar(x["value"]*100,y["value"]*100,
            xerr=np.array([[x["value"]-x["lower"]],[x["upper"]-x["value"]]])*100,
            yerr=np.array([[y["value"]-y["lower"]],[y["upper"]-y["value"]]])*100,
            fmt="o",color="#334155",capsize=3)
        axes[1].annotate(" / ".join(models)+"\n(same measured rates)",
            xy=(x["value"]*100,y["value"]*100),xytext=(.5,.91),
            textcoords="axes fraction",ha="center",va="top",
            arrowprops={"arrowstyle":"-","color":"#64748b"})
    axes[1].set(title="Held-out D: one frozen point per configuration",
                xlabel="Nominal-safe false slowing (%)",ylabel="Collision (%)")
    fig.savefig(ROOT/"figures"/"01_tradeoff.png",dpi=170)
    plt.close(fig)


if __name__=="__main__":
    main()
