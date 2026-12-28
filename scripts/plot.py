"""Make the README figure from measured data. Requires the optional plot extra."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(folder: Path, output: Path):
    meta = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    c = meta["case"]
    data = np.loadtxt(folder / "trace.csv", delimiter=",", skiprows=1)
    t, tip, kinetic, elastic, _ = data.T
    t, tip = 1000 * t, 1000 * tip
    energy = kinetic + elastic
    if energy[0] <= 0:
        raise ValueError("Plot requires a nonzero initial energy")
    change = 100 * (energy / energy[0] - 1)
    with np.load(folder / "fields.npz") as archive:
        displacement = archive["u"] * 1000
    grid = np.stack(np.meshgrid(np.linspace(0, 1000 * c["length"], c["nx"] + 1),
                                np.linspace(0, 1000 * c["height"], c["ny"] + 1), indexing="ij"), axis=-1)
    i, j = int(np.argmin(tip)), int(np.argmax(tip))
    navy, teal, orange, light = "#142f48", "#007875", "#b04418", "#d7e1e7"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": navy,
                         "axes.labelcolor": navy, "xtick.color": navy, "ytick.color": navy,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": light})
    fig = plt.figure(figsize=(11.6, 7.1), facecolor="white")
    fig.text(.085, .929, "Free vibration of a soft cantilever", fontsize=21, weight="bold")
    fig.text(.085, .882, f"Plane strain   /   Neo-Hookean   /   {c['nx']} × {c['ny']} Q1 elements   /   "
             f"{c['steps']:,} steps   /   {meta['device'].upper()}   /   FP64", color="#496276")
    for x, k, color in [(.085, i, teal), (.555, j, orange)]:
        ax = fig.add_axes([x, .57, .39, .24])
        ax.set_title(f"{t[k]:.1f} ms     {tip[k]:+.3f} mm", color=color, loc="left", weight="bold", fontsize=12)
        pts = grid + displacement[k]
        for edge in [grid[:, 0], grid[:, -1], grid[-1]]:
            ax.plot(*edge.T, color="#8fa4b3", ls="--", lw=1)
        for line in [*pts, *pts.transpose(1, 0, 2)]:
            ax.plot(*line.T, color=color, lw=.85)
        ax.plot(*grid[0].T, color=navy, lw=4)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.text(.51, .536, "Deformation at true scale    ·    Dashed outline shows the reference shape",
             color="#496276", ha="center", fontsize=9.5)
    for bottom, values, label, color in [(.302, tip, "Tip $u_y$ (mm)", navy),
                                        (.094, change, "ΔEnergy (%)", teal)]:
        ax = fig.add_axes([.095, bottom, .85, .17])
        ax.grid(axis="y", color=light, lw=.65)
        ax.axhline(0, color="#96a9b4", lw=.9)
        ax.plot(t, values, lw=1.8, color=color)
        ax.set_xlim(0, t[-1])
        ax.set_ylabel(label, fontsize=10)
        ax.tick_params(length=0, pad=6)
        ax.margins(y=.17)
        if values is tip:
            ax.tick_params(labelbottom=False)
            for k, col in [(i, teal), (j, orange)]:
                ax.scatter(t[k], tip[k], s=48, color=col, zorder=4)
        else:
            ax.set_xlabel("Time (ms)", labelpad=6)
    if output.exists():
        raise FileExistsError(output)
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    plot(args.folder, args.output)
