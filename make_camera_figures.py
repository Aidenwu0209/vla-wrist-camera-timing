"""Render the six-task atlas from the original LIBERO camera captures."""
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data"
OUT = ROOT / "figures"
INK = "#192E40"
MUTED = "#536671"
TASKS = [
    ("libero_spatial_2", "Spatial 2", "Bowl to plate"),
    ("libero_object_1", "Object 1", "Cheese to basket"),
    ("libero_goal_2", "Goal 2", "Bottle onto cabinet"),
    ("libero_goal_3", "Goal 3", "Open drawer and insert bowl"),
    ("libero_goal_7", "Goal 7", "Turn on stove"),
    ("libero_10_2", "Long 2", "Turn on stove and place pot"),
]


def rgb(path):
    with Image.open(path) as img:
        assert img.mode == "RGB", path
        return np.asarray(img).copy()


def photo(fig, image, rect):
    ax = fig.add_axes(rect)
    ax.imshow(image, interpolation="nearest", aspect="equal")
    ax.set_axis_off()


def export(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / (name + ".pdf"), dpi=300, metadata={"Creator": "Matplotlib"})
    fig.savefig(OUT / (name + ".png"), dpi=280, facecolor="white")
    plt.close(fig)


def gallery():
    fig = plt.figure(figsize=(6.25, 5.18), facecolor="white")
    # Each task occupies one tile. All twelve views use the complete captured frame.
    for idx, (file_key, suite, title) in enumerate(TASKS):
        row, col = divmod(idx, 2)
        x, top = .035 + .494 * col, .985 - row * .322
        fig.text(x, top, suite, fontsize=7.5, color=MUTED, va="top")
        fig.text(x, top-.031, title, fontsize=9.0, va="top", weight="bold")
        side_in = 1.25
        w, h = side_in / 6.25, side_in / 5.18
        for i, (modality, label) in enumerate([("external","External"),("wrist","Wrist")]):
            a = rgb(SOURCE / "task_views" / f"{file_key}_{modality}.png")
            assert a.shape[0] == a.shape[1]
            left = x + i * .214
            photo(fig, a, [left, top-.070-h, w, h])
            if row == 2:
                fig.text(left+w/2, top-.077-h, label, fontsize=7.8,
                         color=MUTED, ha="center", va="top")
    export(fig, "fig_task_views")


if __name__ == "__main__":
    mpl.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"ps.fonttype":42,
                         "text.color":INK,"axes.labelcolor":INK,"xtick.color":MUTED,"ytick.color":MUTED})
    gallery()
