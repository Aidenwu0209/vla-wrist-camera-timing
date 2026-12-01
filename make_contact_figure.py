"""Combine archived drawer images, one verified replay, and all prospective pairs."""
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
REPLAY = DATA / "replay"
INK, MUTED = "#193244", "#52656D"
READ_NOW, DEFER = "#007072", "#B04E27"
GRID = "#DADFE0"


def get_pairs():
    with (DATA / "drawer_query_pairs.csv").open(encoding="utf-8-sig", newline="") as src:
        rows = [r for r in csv.DictReader(src) if r["cohort"] == "prospective"]
    assert len({int(r["init"]) for r in rows}) == len(rows) == 24
    contact = [r for r in rows if r["touch119"] == "True"]
    assert len(contact) == 10 and all(int(r["fresh"]) == int(r["stale"]) == 1 for r in contact)
    assert sum(r["both_reached_step140"] == "False" for r in rows) == 3
    assert all(r["both_reached_step140"] == "True" for r in rows if r not in contact)
    for r in rows:
        assert np.isclose(float(r["fresh_open140_mm"]) - float(r["stale_open140_mm"]),
                          float(r["delta_open140_mm"]))
    case = min(contact, key=lambda r: int(r["init"]))
    assert case["init"] == "10" and case["both_reached_step140"] == "True"
    return case, rows


def frame(arm, fname):
    with Image.open(REPLAY / "rgb" / f"{arm}_{fname}.png") as im:
        assert im.mode == "RGB" and im.size == (360,360)
        return np.asarray(im).copy()


def show_frames(fig):
    assert np.array_equal(frame("fresh", "t120_input_external"),
                          frame("stale", "t120_input_external"))
    labels = [("fresh", "Read now", READ_NOW, "5.95"),
              ("stale", "Defer once", DEFER, "3.95")]
    for i, (arm, label, color, capture) in enumerate(labels):
        left = .028 + i*.496
        fig.text(left, .895, label, color=color, fontsize=9.4, weight="bold", va="baseline")
        fig.text(left, .855, "Wrist input at 6 s", color=INK, fontsize=7.4)
        fig.text(left+.227, .855, "External view at 7 s", color=INK, fontsize=7.4)
        for j, (desc, fname) in enumerate([
            (f"Capture {capture} s", "t120_input_wrist"),
            ("", "t140_live_external")]):
            ax = fig.add_axes([left + j*.227, .579, .208, .261])
            ax.imshow(frame(arm, fname), interpolation="nearest")
            ax.set_axis_off()
            if desc:
                fig.text(left+.104,.566,desc,color=MUTED,ha="center",va="top",fontsize=7.3)


def axes_style(ax):
    ax.tick_params(axis="both",color="#829399",labelsize=7.4,length=3,pad=2)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color=GRID,lw=.55)
    for side in ("top","right"):
        ax.spines[side].set_visible(False)
    for side in ("left","bottom"):
        ax.spines[side].set_color("#94A2A7")


def trajectories(ax, case):
    ax.axvspan(6,7,color="#E6F1F0",zorder=0)
    for time in (6,7):
        ax.axvline(time,color="#8AA8A7",lw=.65,ls=":",zorder=1)
    for arm, color, linestyle in [("fresh",READ_NOW,"-"),("stale",DEFER,"--")]:
        motion = json.loads((REPLAY / f"{arm}_motion.json").read_text(encoding="utf8"))
        values = np.asarray(motion["opening_mm"])
        assert motion["frequency_hz"] == 20
        assert len(values) == 1+int(case[f"{arm}_steps"])
        assert np.isclose(values[140],float(case[f"{arm}_open140_mm"]))
        times = np.arange(len(values))/20
        ax.plot(times,values,color=color,ls=linestyle,lw=1.65,zorder=3)
        ax.plot(7,values[140],marker="o",color=color,ms=3.7,zorder=4)
        ax.plot(times[-1],values[-1],marker="|",color=color,ms=6,mew=1.4,zorder=4)
    ax.set(xlim=(5.78,8.5),ylim=(-12,155),xticks=[6,7,8],yticks=[0,50,100,150])
    ax.set_xlabel("Simulation time (s)",fontsize=8.0)
    ax.set_ylabel("Drawer opening (mm)",fontsize=8.0,labelpad=2)
    axes_style(ax)


def packed_x(values, center):
    # Vertical positions remain measured values. Pack nearby values along the categorical axis.
    levels = [0] + [v*i*.064 for i in range(1,len(values)) for v in (1,-1)]
    placed = []
    for y in values:
        offset = next(dx for dx in levels if all(abs(y-z)>7 or abs(dx-prev)>.063 for z,prev in placed))
        placed.append((y,offset))
    return np.asarray([center+dx for _,dx in placed])


def all_effects(ax, rows):
    for x, contact in enumerate((True,False)):
        group = sorted([r for r in rows if (r["touch119"]=="True")==contact],
                       key=lambda r: float(r["delta_open140_mm"]))
        values = np.array([float(r["delta_open140_mm"]) for r in group])
        mu = values.mean()
        assert np.isclose(mu,102.9 if contact else 5.5,atol=.05)
        locs = packed_x(values,x)
        for r, pos, value in zip(group,locs,values):
            complete = r["both_reached_step140"] == "True"
            ax.plot(pos,value,ls="",marker="o" if complete else "s",ms=4.4,
                    color=INK,markerfacecolor=INK if complete else "white",mew=1.1,zorder=4)
        ax.hlines(mu,x-.36,x+.36,color="#347F78",lw=1.5,zorder=2)
        ax.text(x,145 if contact else 22,f"Mean +{mu:.1f}",ha="center",
                color="#236861",fontsize=7.4, va="center")
    ax.set(xlim=(-.55,1.58),ylim=(-12,155),xticks=[0,1],yticks=[0,50,100,150])
    ax.set_xticklabels(["Contact\n(n=10)","No contact\n(n=14)"])
    ax.set_ylabel("Δ endpoint opening (mm)",fontsize=7.5,labelpad=2)
    axes_style(ax)


def main():
    mpl.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"ps.fonttype":42,
                         "text.color":INK,"axes.labelcolor":INK,"xtick.color":MUTED,"ytick.color":MUTED})
    case,rows = get_pairs()
    fig = plt.figure(figsize=(5.48,4.58),facecolor="white")
    fig.text(.027,.973,"A   One contact state, two different wrist inputs",fontsize=10.0,weight="bold",va="top")
    show_frames(fig)
    fig.text(.027,.49,"B   Opening on start 10",fontsize=9.5,weight="bold",va="top")
    fig.text(.536,.49,"C   All 24 prospective pairs",fontsize=9.5,weight="bold",va="top")
    trajectories(fig.add_axes([.100,.162,.359,.264]),case)
    all_effects(fig.add_axes([.601,.162,.367,.264]),rows)
    fig.legend(handles=[
        Line2D([0],[0],color=INK,marker="o",ms=4.1,ls="",label="Both branches reached 7 s"),
        Line2D([0],[0],color=INK,marker="s",ms=4.1,mfc="white",ls="",label="One branch ended earlier")],
        loc="lower center",bbox_to_anchor=(.5,.001),frameon=False,ncol=2,fontsize=7.4,
        handlelength=1.0,columnspacing=1.8)
    dest = ROOT / "figures"
    dest.mkdir(exist_ok=True)
    fig.savefig(dest/"fig_one_read.pdf",dpi=300,metadata={"Title":"Effect of one wrist-image read during drawer contact"})
    fig.savefig(dest/"fig_one_read.png",dpi=300,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
