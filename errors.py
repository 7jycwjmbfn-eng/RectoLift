"""Before/after maps of spatially pooled error. No CT or annotations are exported."""

import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from native import segments
from rectolift import read_grid
from validate import repro


def plot():
    items = json.loads(Path("heldout.json").read_text())
    fig, axes = plt.subplots(2, len(segments), figsize=(11, 5.3))
    for col, w in enumerate(segments):
        r = next(t for t in items if t[0] == w)
        d = Path("cache") / w
        _stats, ref, naive, lift, mask = repro(
            r, read_grid(d / "mesh"), np.load(d / "supervision_mask.npy", mmap_mode="r")
        )

        def pool(a):
            return a.reshape(16, 8, 16, 8).sum((1, 3))

        for j, pred in enumerate([naive, lift]):
            ax = axes[j, col]
            count = pool(mask)
            error = np.where(
                count >= 16,
                pool(np.abs(ref - pred) * mask) / np.maximum(count, 1),
                np.nan,
            )
            h = ax.imshow(error, cmap="magma", vmin=0, vmax=24, interpolation="nearest")
            ax.set_facecolor("#e5ebef")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
            ax.set_xlabel(f"MAE {np.mean(np.abs(ref - pred)[mask]):.2f}", size=9)
            if j == 0:
                ax.set_title(w + "   " + str(r[1]) + ", " + str(r[2]), size=10)
            if col == 0:
                ax.set_ylabel(("Grid origin", "RectoLift")[j], weight="bold")
    fig.subplots_adjust(
        left=0.055, right=0.91, bottom=0.14, top=0.85, wspace=0.10, hspace=0.25
    )
    fig.colorbar(
        h,
        cax=fig.add_axes([0.93, 0.17, 0.012, 0.65]),
        label="Mean absolute error",
        extend="max",
    )
    fig.text(
        0.055,
        0.93,
        "PHerc. 139   /   First validation tile on each winding",
        weight="bold",
        fontsize=14,
    )
    fig.text(
        0.055,
        0.044,
        "Each square summarizes 8 × 8 pixels. Grey marks cells with fewer than 16 valid samples. Both rows use the same scale.",
        size=10,
    )
    Path("evidence").mkdir(exist_ok=True)
    fig.savefig("evidence/error.png", dpi=130)


if __name__ == "__main__":
    plot()
