"""Plot reported measurements. Only aggregate metrics are required."""

import csv
import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

p = Path("evidence")
rows = list(csv.DictReader((p / "reprojection.csv").open()))
colors = ["#64748b", "#b66123", "#02796b"]
fig, axs = plt.subplots(
    1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.55, 1]}
)
ws = sorted({r["w"] for r in rows})
x = np.arange(len(ws))
for j, (name, title) in enumerate(
    zip(("naive", "depth", "lift"), ("Grid origin", "Depth only", "RectoLift"))
):
    vals = np.array(
        [
            [
                float(r["mae"])
                for r in rows
                if r["mode"] == name and r["level"] == "14" and r["w"] == w
            ]
            for w in ws
        ]
    )
    axs[0].bar(
        x + (j - 1) * 0.26, vals.mean(1), width=0.225, color=colors[j], label=title
    )
    for i, v in enumerate(vals):
        axs[0].scatter(
            np.full(len(v), i + (j - 1) * 0.26),
            v,
            facecolor="white",
            edgecolor=colors[j],
            s=10,
            linewidth=0.6,
            zorder=4,
        )
axs[0].set_xticks(x, ws)
axs[0].set_ylabel("Mean absolute error, 8-bit intensity")
axs[0].legend(
    ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False, fontsize=9
)
axs[0].set_title(
    "A   Native CT to released render", loc="left", weight="bold", fontsize=12, pad=12
)
m = np.array(
    [
        [
            json.loads((p / f"seed{s}_calibrated{g}.json").read_text())["-1"]
            for g in (0, 1)
        ]
        for s in [17, 43, 89]
    ]
)
for seed, val in zip([17, 43, 89], m[:, :, 0]):
    axs[1].plot([0, 1], val * 100, color="#a3b2be", lw=1.5)
    axs[1].text(-0.07, val[0] * 100, str(seed), ha="right", va="center", fontsize=9)
    axs[1].scatter([0, 1], val * 100, color=colors[::2], s=34, zorder=5)
axs[1].set(
    xticks=[0, 1],
    xticklabels=["Grid origin", "RectoLift"],
    ylabel="Average precision (%)",
    xlim=(-0.4, 1.3),
    ylim=(14, 22),
)
axs[1].set_title(
    "B   Transfer to PHerc. 846B", loc="left", weight="bold", fontsize=12, pad=12
)
for a in axs:
    a.grid(axis="y", color="#e6eaee")
    a.set_axisbelow(True)
    a.spines[:].set_visible(False)
    a.tick_params(length=0, pad=6)
fig.subplots_adjust(bottom=0.23, top=0.86, wspace=0.28, left=0.075, right=0.97)
fig.text(
    0.615, 0.065, "Each line pairs runs with the same seed.", size=9, color="#536474"
)
fig.savefig(p / "results.png", dpi=130)
