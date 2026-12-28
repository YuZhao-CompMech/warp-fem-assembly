"""Draw figures/assembly.png from the three runs in results/. Run from the repository root."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
COLOR = {"generic": "#257de0", "dispatch": "#f47230", "q1": "#00b894"}
BARS = [("generic", "Default assembly"),
        ("dispatch+graph", "Built-in two-pass,\ngraph replay"),
        ("q1", "Cell kernel"),
        ("q1+graph", "Cell kernel,\ngraph replay")]
LINES = [("generic", "Default assembly"),
         ("dispatch+graph", "Built-in two-pass, graph replay"),
         ("q1+graph", "Cell kernel, graph replay")]


def main():
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path("results").glob("profile_run*.json"))]
    cells = [m["case"]["nx"] * m["case"]["ny"] for m in runs[0]["meshes"]]

    def median(mesh, mode):
        return np.median([s for r in runs for s in r["meshes"][mesh]["modes"][mode]["wall_us"]["samples"]])

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 11,
                         "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.edgecolor": "#b5b5b5",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.3), gridspec_kw=dict(wspace=0.2))

    values = [median(-1, mode) for mode, _ in BARS]
    left.barh(range(len(BARS)), values, height=0.5, color=[COLOR[m.split("+")[0]] for m, _ in BARS], zorder=2)
    for y, v in enumerate(values):
        left.text(v + 14, y, f"{v:.0f} µs", va="center")
    left.set_yticks(range(len(BARS)), [name for _, name in BARS], color=INK)
    left.invert_yaxis()
    left.set_xlim(0, 1050)
    left.xaxis.set_major_formatter("{x:,.0f}")
    left.set_xlabel("Time per step (µs)")
    left.set_title(f"One step with {cells[-1]:,} elements", loc="left", fontweight="bold", pad=12)
    left.grid(axis="x", color=GRID, zorder=0)
    left.tick_params(axis="y", length=0)

    for mode, name in LINES:
        t = [median(i, mode) for i in range(len(cells))]
        right.plot(cells, t, color=COLOR[mode.split("+")[0]], lw=2, marker="o", ms=8, mec="white", mew=1.5, zorder=3)
        right.annotate(name, (cells[-1], t[-1]), xytext=(10, 0), textcoords="offset points", va="center")
    right.set_xscale("log")
    right.set_yscale("log")
    right.set_xlim(140, 13000)
    right.set_xticks(cells, [f"{c:,}" for c in cells])
    right.set_yticks([30, 100, 300, 1000], ["30", "100", "300", "1,000"])
    right.minorticks_off()
    right.set_ylim(20, 1300)
    right.set_xlabel("Elements")
    right.set_ylabel("Time per step (µs)")
    right.set_title("Time against mesh size", loc="left", fontweight="bold", pad=12)
    right.grid(color=GRID, zorder=0)

    fig.savefig("figures/assembly.png", dpi=150, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
