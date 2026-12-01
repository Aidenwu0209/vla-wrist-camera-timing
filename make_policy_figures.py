"""Draw the schedule interaction and the independent-task choice summary."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIGURES = ROOT / "figures"
INK, MUTED, GRID = "#1A303A", "#4A5C62", "#D8E0E1"
MODELS = [("smol","SmolVLA","#006C72","o"), ("x","X-VLA","#AD4D24","D")]
TASKS = [
    ("libero_spatial/2","Bowl to\nplate"),
    ("libero_object/1","Cheese to\nbasket"),
    ("libero_goal/2","Bottle to\ncabinet"),
    ("libero_goal/3","Drawer +\nbowl"),
    ("libero_goal/7","Stove\non"),
    ("libero_10/2","Stove +\npot"),
]


def read(name):
    with (DATA / name).open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def count(rows,model,arm):
    return sum(int(r[f"{model}_{arm}"]) for r in rows)


def effect(rows,model,early,late):
    return 100 * (count(rows,model,early)-count(rows,model,late)) / len(rows)


def bootstrap_interval(rows, model, task_key, early, late):
    """Exact percentiles for the fixed-task, within-task paired bootstrap."""
    grouped = defaultdict(list)
    for row in rows:
        change = int(row[f"{model}_{early}"]) - int(row[f"{model}_{late}"])
        grouped[row[task_key]].append(change)
    # Shift -1, 0, +1 to array indices 0, 1, 2 for each independent draw.
    probability = np.array([1.0])
    for changes in grouped.values():
        one_draw = np.bincount(np.array(changes) + 1, minlength=3) / len(changes)
        for _ in range(len(changes)):
            probability = np.convolve(probability, one_draw)
    quantiles = np.searchsorted(np.cumsum(probability), [0.025, 0.975])
    return 100 * (quantiles - len(rows)) / len(rows)


def label_pp(value):
    return f"{value:+.1f}".replace("-","−")


def axes_style(ax,grid):
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["left","bottom"]].set_color("#9DACAF")
    ax.tick_params(axis="both",length=2.8,width=.7)
    ax.set_axisbelow(True)
    ax.grid(axis=grid,color=GRID,linewidth=.55)


def title(fig,x,y,text):
    fig.text(x,y,text,fontsize=9.2,va="top",weight="bold",color=INK)


def legend(fig,x,y):
    handles = [Line2D([],[],lw=1.4,color=c,marker=m,ms=4.4,label=n)
               for _,n,c,m in MODELS]
    fig.legend(handles=handles,frameon=False,ncol=2,loc="upper left",
               bbox_to_anchor=(x,y),borderaxespad=0,handlelength=1.5,
               columnspacing=1.45,handletextpad=.50,fontsize=8)


def save(fig,stem):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{stem}.pdf",metadata={"Creator":"Matplotlib"})
    fig.savefig(FIGURES / f"{stem}.png",dpi=285,facecolor="white")
    plt.close(fig)


def reversal(original,held):
    old = json.loads((DATA/"cross_model.json").read_text(encoding="utf8"))["metrics"]
    new = json.loads((DATA/"paired_results.json").read_text(encoding="utf8"))["holdout"]["all"]

    fig = plt.figure(figsize=(5.88, 2.96))
    title(fig,.015,.977,"A   Opposite effects on held-out tasks")
    title(fig,.527,.977,"B   Replication across task sets")
    legend(fig,.035,.880)
    left = fig.add_axes([.105,.217,.340,.525])
    right = fig.add_axes([.665,.217,.312,.525])
    axes_style(left,"y")
    axes_style(right,"x")
    for j,(model,_,color,marker) in enumerate(MODELS):
        totals = [count(held,model,arm) for arm in ("defer","periodic")]
        points = [100*v/len(held) for v in totals]
        left.plot([0,1],points,color=color,marker=marker,ms=5.3,lw=2.1,zorder=3)
        for i,(total,rate) in enumerate(zip(totals,points)):
            above = (i==0 and model=="x") or (i==1 and model=="smol")
            left.annotate(f"{total}/{len(held)}",(i,rate),xytext=(0,6 if above else -6),
                          textcoords="offset points",ha="center",va="bottom" if above else "top",
                          color=color,fontsize=8,weight="bold")
        points = [(original,"task","early","late",old[model+"_diff"]["within_task_paired_percentile95_pp"],
                   old[model+"_diff"]["net_pp"]),
                  (held,"task_key","periodic","defer",new[model]["fixed_task_bootstrap95_pp"],
                   new[model]["diff_pp"])]
        for i,(rows,task_key,early,late,file_interval,file_estimate) in enumerate(points):
            delta = effect(rows,model,early,late)
            interval = bootstrap_interval(rows, model, task_key, early, late)
            assert np.allclose(interval, file_interval)
            assert np.isclose(delta,file_estimate) and interval[0]<=delta<=interval[1]
            y=1-i+(.19 if j==0 else -.19)
            right.errorbar(delta,y,xerr=[[delta-interval[0]],[interval[1]-delta]],fmt=marker,
                           color=color,ms=5,elinewidth=1.65,capsize=2.6,capthick=1.0)
            right.annotate(label_pp(delta),(delta,y),xytext=(0,5 if j==0 else -5),
                           textcoords="offset points",ha="center",va="bottom" if j==0 else "top",
                           color=color,fontsize=7.6)
    left.set(xlim=(-.22,1.22),ylim=(0,66),yticks=[0,20,40,60],ylabel="Success rate (%)",
             xticks=[0,1],xticklabels=["Late\n2 and 3 s","Early\n1 and 3 s"])
    right.axvline(0,color="#829599",lw=.9,zorder=0)
    right.set(xlim=(-60,60),xticks=[-50,0,50],ylim=(-.58,1.58),yticks=[1,0],
              yticklabels=["Original\n4 tasks","Held out\n6 tasks"],xlabel="Early − late (pp)")
    right.spines["left"].set_visible(False)
    right.tick_params(axis="y",length=0,pad=4,labelsize=7.9)
    save(fig,"fig_policy_reversal")


def choices_and_sensitivity(original,held):
    aliases={"early":"periodic","late":"defer"}
    selected={}
    for m,_,_,_ in MODELS:
        original_values=[(count(original,m,arm),arm) for arm in aliases]
        assert original_values[0][0]!=original_values[1][0]
        selected[m]=aliases[max(original_values)[1]]
    assert selected=={"smol":"periodic","x":"defer"}
    schedules = [selected,{"smol":"periodic","x":"periodic"},{"smol":"defer","x":"defer"}]
    fig = plt.figure(figsize=(5.88,4.24))
    title(fig,.014,.984,"A   Successes at the same two-image budget")
    legend(fig,.62,.935)
    top = fig.add_axes([.238,.641,.717,.205])
    axes_style(top,"x")
    top.spines["left"].set_visible(False)
    top.tick_params(axis="y",length=0,pad=5)
    totals=[]
    for i,rule in enumerate(schedules):
        start=0
        for m,_,color,_ in MODELS:
            n=count(held,m,rule[m])
            top.barh(2-i,n,left=start,height=.62,color=color,zorder=2)
            top.text(start+n/2,2-i,str(n),ha="center",va="center",
                     color="white",fontsize=8,weight="bold")
            start+=n
        totals.append(start)
        top.text(start+1.3,2-i,f"{start}/72",va="center",ha="left",fontsize=8,weight="bold")
    assert totals == [37,29,25] and len(held)*2==72
    top.set(xlim=(0,72),xticks=[0,18,36,54,72],ylim=(-.54,2.54),
            yticks=[2,1,0],yticklabels=["Smol early, X late","Both early","Both late"],
            xlabel="Successful runs (of 72)")
    bottom = fig.add_axes([.128,.169,.828,.257])
    title(fig,.014,.479,"B   Effects after omitting each held-out task")
    axes_style(bottom,"y")
    bottom.axhline(0,color="#7C9094",linewidth=.9,zorder=1)
    assert {r["task_key"] for r in held} == {k for k,_ in TASKS}
    for i,(k,_) in enumerate(TASKS):
        subset=[r for r in held if r["task_key"]!=k]
        assert len(subset)==30
        for model,_,color,marker in MODELS:
            d=effect(subset,model,"periodic","defer")
            assert (d>0) if model=="smol" else (d<0)
            bottom.plot(i,d,marker=marker,ms=5.1,color=color,zorder=3)
            bottom.annotate(label_pp(d),(i,d),xytext=(0,4 if d>0 else -4),
                            textcoords="offset points",va="bottom" if d>0 else "top",
                            ha="center",color=color,fontsize=7.2)
    bottom.set(xlim=(-.48,5.48),ylim=(-44,58),yticks=[-40,-20,0,20,40],
               xticks=np.arange(len(TASKS)),xticklabels=[n for _,n in TASKS],
               ylabel="Early − late (pp)",xlabel="Task omitted (30 starts remaining)")
    save(fig,"fig_policy_choice")


if __name__=="__main__":
    mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.labelsize":8,
                         "text.color":INK,"axes.labelcolor":INK,"xtick.color":MUTED,
                         "ytick.color":INK,"axes.labelpad":3.0,"axes.linewidth":.75,
                         "pdf.fonttype":42,"ps.fonttype":42})
    original=read("cross_model_pairs.csv")
    held=read("holdout_pairs.csv")
    assert len({(r["task"],r["init"]) for r in original})==len(original)==24
    assert len({(r["task_key"],r["init"]) for r in held})==len(held)==36
    reversal(original,held)
    choices_and_sensitivity(original,held)
