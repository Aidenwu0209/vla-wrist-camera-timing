"""Rebuild the two appendix tables from the distributed paired records."""
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
TAB = ROOT / "tables"
TASKS = [
    ("libero_spatial/2", "Bowl to plate", "Black bowl from table center to plate"),
    ("libero_object/1", "Cheese to basket", "Cream cheese into basket"),
    ("libero_goal/2", "Bottle to cabinet", "Wine bottle onto cabinet"),
    ("libero_goal/3", "Drawer + bowl", "Open top drawer and insert bowl"),
    ("libero_goal/7", "Stove on", "Turn on stove"),
    ("libero_10/2", "Stove + pot", "Turn on stove and place moka pot"),
]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def write_table(name, header, rows):
    with (TAB / (name + ".csv")).open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(header)
        writer.writerows(rows)
    lines = [" & ".join(map(str, row)) + r" \\" for row in rows]
    if name == "tasks":
        lines.insert(-1, r"\midrule")
    (TAB / (name + ".tex")).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    TAB.mkdir(exist_ok=True)
    held=read_csv(DATA/"holdout_pairs.csv")
    old=read_csv(DATA/"cross_model_pairs.csv")
    drawer=read_csv(DATA/"drawer_query_pairs.csv")
    stats=json.loads((DATA/"paired_results.json").read_text())
    assert len({(r["task_key"],r["init"]) for r in held})==len(held)==36
    assert len({(r["task"],r["init"]) for r in old})==len(old)==24
    assert len({(r["cohort"],r["init"]) for r in drawer})==len(drawer)==37
    assert all(int(r[m+"_"+a+"_bytes"])==777600 and int(r[m+"_"+a+"_used"])==2
               for r in held for m in ("smol","x") for a in ("periodic","defer"))
    assert all(r["available"]=="True" and (r["touch119"]!="True" or r["touch120"]=="True") and
               int(r["fresh_used_frames"])==int(r["stale_used_frames"])==2 for r in drawer)
    task_rows=[]
    for task,_,label in TASKS:
        rows=[r for r in held if r["task_key"]==task]
        assert len(rows)==6
        suite, index = task.split("/")
        suite_label = "Long" if suite == "libero_10" else suite.removeprefix("libero_").title()
        task_rows.append([f"{suite_label} {index}",label] + [sum(int(r[m+"_"+a]) for r in rows)
                          for m in ("smol","x") for a in ("periodic","defer","full")])
    task_rows.append(["","All six tasks"]+[sum(row[i] for row in task_rows) for i in range(2,8)])
    assert task_rows[-1][2:]==[18,6,33,11,19,35]
    write_table("tasks",["LIBERO ID","Task","Smol early","Smol late","Smol every second","X early","X late","X every second"],task_rows)
    drawer_rows=[]
    for cohort in ("anchor","prospective"):
        for touch in ("True","False"):
            group=[r for r in drawer if r["cohort"]==cohort and r["touch119"]==touch]
            n=len(group)
            distances=[float(r["delta_open140_mm"]) for r in group]
            recorded=stats["drawer"][cohort]["contact_at_capture" if touch=="True" else "no_capture_contact"]
            assert np.isclose(mean(distances),recorded["delta_open140_mm_mean"])
            drawer_rows.append(["Original" if cohort=="anchor" else "Prospective",
                                "Yes" if touch=="True" else "No",n,sum(int(r["fresh"]) for r in group),
                                sum(int(r["stale"]) for r in group),sum(r["fresh"]!=r["stale"] for r in group),
                                f"{mean(distances):+.1f}"])
    write_table("drawer",["Cohort","Contact","Pairs","Read now successes","Defer once successes","Flips","Mean difference mm"],drawer_rows)


if __name__ == "__main__":
    main()
