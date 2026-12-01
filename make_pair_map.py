"""Map the two closed-loop schedule outcomes for every matched LIBERO start."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image


ROOT = Path(__file__).resolve().parent
TASKS = (
    ("libero_spatial/2", "Bowl to plate"),
    ("libero_object/1", "Cheese to basket"),
    ("libero_goal/2", "Bottle to cabinet"),
    ("libero_goal/3", "Open drawer\nand insert bowl"),
    ("libero_goal/7", "Turn on stove"),
    ("libero_10/2", "Turn on stove\nand place pot"),
)
MODELS = (("smol", "SmolVLA"), ("x", "X-VLA"))
STARTS = tuple(range(10, 16))

# The symbol duplicates the color coding so the figure works in grayscale.
STYLES = {
    (1, 0): ("E", "#286C50", "white", "Early only"),
    (0, 1): ("L", "#69528C", "white", "Late only"),
    (1, 1): ("✓", "#CFDCE2", "#243B46", "Both succeed"),
    (0, 0): ("–", "#EDF0F0", "#52606A", "Both fail"),
}
INK = "#20353F"
MUTED = "#536772"


def read_outcomes(path):
    records = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            key = row["task_key"], int(row["init"])
            if key in records:
                raise ValueError(f"Duplicate start {key}")
            outcomes = {}
            for model, _ in MODELS:
                arms = []
                for schedule in ("periodic", "defer"):
                    field = f"{model}_{schedule}"
                    outcome = int(row[field])
                    if outcome not in (0, 1):
                        raise ValueError(f"Invalid binary outcome at {key}, {field}")
                    if (int(row[field + "_bytes"]), int(row[field + "_used"])) != (777600, 2):
                        raise ValueError(f"Unexpected wrist-image budget at {key}, {field}")
                    arms.append(outcome)
                outcomes[model] = tuple(arms)
            records[key] = outcomes
    expected = {(task, start) for task, _ in TASKS for start in STARTS}
    if set(records) != expected:
        raise ValueError(f"Unexpected matched-start inventory in {path}")
    return records


def box(ax, x, y, w, h, color, edge="none", linewidth=0):
    ax.add_patch(Rectangle((x-w/2, y-h/2), w, h, facecolor=color,
                           edgecolor=edge, linewidth=linewidth, joinstyle="miter"))


def draw_chip(ax, x, y, outcome, w=22, h=9.5):
    symbol, fill, foreground, _ = STYLES[outcome]
    box(ax, x, y, w, h, fill)
    ax.text(x, y, symbol, ha="center", va="center", fontsize=7.45,
            fontweight="bold", color=foreground)


def read_external_views(directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8-sig"))
    views = {}
    for item in manifest["rows"]:
        task = f"{item['suite']}/{item['task']}"
        if int(item["init_id"]) != 10 or int(item["step"]) != 0 or task in views:
            raise ValueError(f"Unexpected thumbnail receipt for {task}")
        image_record = item["external"]
        path = directory / image_record["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != image_record["png_sha256"]:
            raise ValueError(f"Thumbnail differs from the manifest: {path}")
        with Image.open(path) as image:
            views[task] = image.convert("RGB")
    if set(views) != {task for task, _ in TASKS}:
        raise ValueError("Thumbnail inventory differs from the six evaluated tasks")
    return views


def draw(records, views):
    # Coordinates are printer's points, with room for the row labels at final print size.
    width, height = 394, 306
    fig = plt.figure(figsize=(width/72, height/72), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(0, height))
    ax.axis("off")
    grid_start, pitch = 186, 37.4
    centers = [grid_start+i*pitch for i in range(len(STARTS))]
    ax.text((centers[0]+centers[-1])/2, 298, "Initial-state ID", ha="center",
            va="center", fontsize=9.1, fontweight="bold", color=INK)
    ax.text(3.5, 282, "Ext. view\nID 10 only", ha="left", va="center",
            fontsize=7.0, fontweight="bold", linespacing=1.10, color=INK)
    ax.text(49, 276, "Task", fontsize=8.2, fontweight="bold", color=INK)
    ax.text(129, 276, "Policy", fontsize=8.2, fontweight="bold", color=INK)
    for x, start in zip(centers, STARTS):
        ax.text(x, 276, str(start), ha="center", fontsize=8.2, fontweight="bold", color=INK)
    ax.plot([3.5, width-4], [271.5, 271.5], linewidth=0.75, color="#91A3AA")
    for row, (task, task_label) in enumerate(TASKS):
        y = 252.1-38.8*row
        ax.imshow(views[task], extent=(4.5, 37.5, y-16.5, y+16.5),
                  interpolation="antialiased", aspect="auto")
        ax.text(49, y, task_label, va="center", fontsize=8.05, color=INK, linespacing=1.12)
        for offset, (_, policy_label) in zip((6.1, -6.1), MODELS):
            ax.text(129, y+offset, policy_label, va="center", fontsize=7.35, color=MUTED)
        for x, start in zip(centers, STARTS):
            pair = records[(task, start)]
            for offset, (model, _) in zip((6.1, -6.1), MODELS):
                draw_chip(ax, x, y+offset, pair[model])
            if {pair["smol"], pair["x"]} == {(1, 0), (0, 1)}:
                box(ax, x, y, 27.0, 26.4, "none", edge=INK, linewidth=0.90)
        if row+1 < len(TASKS):
            ax.plot([3.5, width-4], [y-19.4, y-19.4], linewidth=0.45, color="#D5DDE0")
    ax.plot([3.5, width-4], [38.7, 38.7], linewidth=0.75, color="#91A3AA")

    for x, outcome in zip((10.5, 104, 194, 303), STYLES):
        draw_chip(ax, x, 26, outcome, w=14, h=10.5)
        ax.text(x+11.7, 26, STYLES[outcome][3], va="center", fontsize=7.65, color=INK)
    box(ax, 10.5, 10.5, 13, 10, "none", edge=INK, linewidth=0.85)
    ax.text(22.2, 10.5, "Opposite timing effects in both policies at the same start",
            va="center", fontsize=7.65, color=INK)

    destination = ROOT / "figures"
    destination.mkdir(exist_ok=True)
    fig.savefig(destination/"fig_pair_map.pdf", dpi=320,
                metadata={"Title": "Paired outcomes by task and initial state"})
    fig.savefig(destination/"fig_pair_map.png", dpi=320)
    plt.close(fig)


def main():
    mpl.rcParams.update({"font.family":"DejaVu Sans", "pdf.fonttype":42, "ps.fonttype":42})
    data = ROOT/"data"/"holdout_pairs.csv"
    records = read_outcomes(data)
    views = read_external_views(ROOT / "data" / "task_views")
    draw(records, views)
    for model, name in MODELS:
        counts = Counter(q[model] for q in records.values())
        print(name, {STYLES[key][3]: counts[key] for key in STYLES})
    flips = [key for key, pair in records.items()
             if {pair["smol"], pair["x"]} == {(1, 0), (0, 1)}]
    print("Starts with opposite schedule effects:", sorted(flips))


if __name__ == "__main__":
    main()
