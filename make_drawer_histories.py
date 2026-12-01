"""Draw the two complete drawer schedules from the 26 original 20 Hz receipts."""
import hashlib
import json
import zipfile
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

ROOT = Path(__file__).resolve().parent
HZ = 20
TASK_LIMIT = 300
STARTS = list(range(1, 10)) + list(range(26, 30))
SCHEDULES = {"w13": (1, 3), "w46": (4, 6)}
# Bins are left-closed. The first bin retains negative displacement in the signed joint trace.
BREAKS = np.array([0.0, 10.0, 40.0, 80.0, 120.0])
COLORS = ["#d4d7ed", "#faf9f4", "#c7e6de", "#85c7b7", "#309785", "#00675f"]
INK = "#25344b"
CONTACT = "#313e58"
UPDATE = "#a54232"
HATCH = "#91a2a8"


def read_receipts():
    episodes = {}
    with zipfile.ZipFile(ROOT / "data" / "drawer_history.zip") as archive:
        lines = archive.read("episodes.sha256").decode("utf-8-sig").splitlines()
        assert len(lines) == 26
        expected_files = {"episodes.sha256"}
        for line in lines:
            digest, name = line.split(maxsplit=1)
            assert name not in expected_files
            expected_files.add(name)
            payload = archive.read(name)
            assert hashlib.sha256(payload).hexdigest() == digest, name
            record = json.loads(payload)
            arm = record["arm"]
            start = record["init_id"]
            key = (arm, start)
            assert record["suite"] == "libero_goal" and record["task"] == 0
            assert arm in SCHEDULES and start in STARTS and key not in episodes
            step_count = record["steps"]
            samples = record["samples"]
            assert [s["t"] for s in samples] == list(range(step_count + 1))
            assert step_count <= TASK_LIMIT and record["paid_bytes"] == 777600
            # At query t, a paid image was captured at t - 1. After delivery its source is cached.
            paid_steps = [HZ * arrival for arrival in SCHEDULES[arm]]
            expected_sources = [
                max((s-1 for s in paid_steps if s <= t), default=0)
                for t in range(0, step_count, HZ)
            ]
            assert record["query_sources"] == expected_sources
            assert all(type(s["gripper_touch"]) is bool for s in samples)
            position = np.array([s["drawer_joint_m"] for s in samples])
            opening = 1000 * (position[0] - position)
            contact = np.array([s["gripper_touch"] for s in samples])
            assert np.isfinite(opening).all()
            episodes[key] = (opening, contact, record["success"], record["init_state_hash"])
        assert set(archive.namelist()) == expected_files and len(archive.namelist()) == 27

    assert all(episodes["w13", start][3] == episodes["w46", start][3] for start in STARTS)
    for arm, counts in [("w13", (13, 0)), ("w46", (9, 6))]:
        ever_touched = sum(bool(episodes[arm, s][1].any()) for s in STARTS)
        succeeded = sum(episodes[arm, s][2] for s in STARTS)
        assert (ever_touched, succeeded) == counts
    assert min(row[0].min() for row in episodes.values()) < -1.7
    return episodes


def runs(codes):
    """Return contiguous groups on the control clock, clipped at the observed terminal instant."""
    end = (len(codes) - 1) / HZ
    splits = np.flatnonzero(codes[1:] != codes[:-1]) + 1
    bounds = np.r_[0, splits, len(codes)]
    for a, b in zip(bounds[:-1], bounds[1:]):
        left = max(0.0, (a - .5) / HZ)
        right = min(end, (b - .5) / HZ)
        if left < right:
            yield left, right, codes[a]


def vertices(x0, x1, y0, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def draw_panel(ax, arm, episodes):
    paths, colors = [], []
    touched = completed = 0
    for i, start in enumerate(STARTS):
        opening, contact, success, _ = episodes[arm, start]
        terminal = (len(opening) - 1) / HZ
        touched += int(contact.any())
        completed += success
        # Upper row band encodes signed drawer travel. The independent lower rail encodes contact.
        for left, right, bin_id in runs(np.searchsorted(BREAKS, opening, side="right")):
            paths.append(vertices(left, right, i + .06, i + .72))
            colors.append(COLORS[bin_id])
        for left, right, value in runs(contact):
            paths.append(vertices(left, right, i + .78, i + .95))
            colors.append(CONTACT if value else "#edf0f0")
        if terminal < TASK_LIMIT / HZ:
            ax.add_patch(Rectangle((terminal, i + .06), 15 - terminal, .89,
                                   facecolor="#edf1f0", edgecolor=HATCH,
                                   linewidth=0, hatch="////", zorder=2))
        if success:
            ax.plot(terminal, i + .39, marker="D", ms=3.25,
                    mfc=INK, mec="white", mew=.42, zorder=4)

    ax.add_collection(PolyCollection(paths, facecolors=colors, edgecolors="none",
                                     antialiased=False, zorder=1))
    for t in SCHEDULES[arm]:
        ax.axvline(t, color=UPDATE, lw=.62, ls=(0, (2.0, 2.4)), alpha=.85, zorder=3)
        ax.plot(t, 0, transform=ax.get_xaxis_transform(), marker="^", color=UPDATE,
                ms=4, mew=0, clip_on=False, zorder=5)
    ax.set(xlim=(0, 15), ylim=(len(STARTS), 0), xticks=[0, 3, 6, 9, 12, 15])
    ax.set_yticks(np.arange(len(STARTS)) + .5, list(map(str, STARTS)))
    place = 0 if arm == "w13" else 1
    lo, hi = SCHEDULES[arm]
    ax.text(0, 1.15, f"{'AB'[place]}   Updates at {lo} and {hi} s",
            transform=ax.transAxes, va="bottom", fontsize=9.3, weight="bold")
    ax.text(0, 1.047, f"Contact in {touched}/13   ·   Success in {completed}/13",
            transform=ax.transAxes, va="bottom", fontsize=8, color="#465565")
    ax.tick_params(axis="x", length=2.4, width=.6, colors=INK, pad=3)
    ax.tick_params(axis="y", length=0, pad=3)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color("#a6afb4")
    ax.spines["bottom"].set_linewidth(.6)


def main():
    episodes = read_receipts()
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "text.color": INK, "axes.labelcolor": INK, "ytick.color": INK,
                         "pdf.fonttype": 42, "axes.unicode_minus": True,
                         "hatch.linewidth": .35})
    fig, axes = plt.subplots(1, 2, figsize=(5.48, 3.86), sharey=True)
    fig.subplots_adjust(left=.091, right=.978, top=.825, bottom=.277, wspace=.105)
    for ax, arm in zip(axes, SCHEDULES):
        draw_panel(ax, arm, episodes)
    axes[0].set_ylabel("Initial-state ID", labelpad=4.5)
    fig.text(.538, .188, "Simulation time (s)", ha="center", fontsize=8.3)

    labels = ["<0", "0–<10", "10–<40", "40–<80", "80–<120", "≥120"]
    swatches = [Patch(facecolor=c, edgecolor="#a5adae", linewidth=.45, label=s)
                for c, s in zip(COLORS, labels)]
    fig.text(.036, .127, "Opening (mm)", weight="bold", fontsize=8, va="center")
    fig.legend(handles=swatches, loc="center left", bbox_to_anchor=(.202,.127),
               ncol=6, borderaxespad=0, handlelength=.82, handleheight=.77, handletextpad=.32,
               columnspacing=.77, frameon=False, fontsize=8)
    semantic = [
        Line2D([], [], marker="^", ls="--", lw=.65, ms=4, color=UPDATE, label="Paid update"),
        Line2D([], [], lw=2, color=CONTACT, label="Gripper contact"),
        Line2D([], [], marker="D", ls="", color=INK, ms=3.6, label="Success"),
        Patch(facecolor="#edf1f0", edgecolor=HATCH, lw=.4, hatch="////", label="After terminal"),
    ]
    fig.legend(handles=semantic, loc="center", bbox_to_anchor=(.508,.048), ncol=4,
               handlelength=1.18, handletextpad=.45, columnspacing=1.35,
               frameon=False, fontsize=8)
    output = ROOT / "figures" / "fig_drawer_histories"
    for ext in ("pdf", "png"):
        fig.savefig(output.with_suffix("." + ext), dpi=260, facecolor="white")
    plt.close(fig)
    for arm in SCHEDULES:
        records = [episodes[arm, s] for s in STARTS]
        print(arm, "contact", sum(bool(x[1].any()) for x in records),
              "success", sum(x[2] for x in records),
              "observed time samples", sum(len(x[0]) for x in records))


if __name__ == "__main__":
    main()
