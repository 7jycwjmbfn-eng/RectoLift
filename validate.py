"""Re-sample real native CT and compare against the released render, without reading its ink predictions."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from native import raw, segments, slab
from rectolift import project, read_grid


def repro(row, grid, mask):
    w, i, j, *k = row
    ct = np.fromfile(raw(k), np.uint8).reshape((128,) * 3)
    ref = np.fromfile(slab(w, i, j), np.uint8).reshape((28, 128, 128))
    yx = np.stack(np.mgrid[0:128, 0:128], -1).reshape(-1, 2) + [128 * i, 128 * j]
    out = {}
    for name, phase in [
        ("naive", (0, 0, 0)),
        ("depth", (0, 0, 0.5)),
        ("lift", (0.5, 0.5, 0.5)),
    ]:
        q, n, valid = project(grid, yx, 20, phase)
        loc = q - np.array(k) * 128
        if not out:
            keep = mask[tuple(yx.T)] > 0
        keep &= valid & ((loc >= 6) & (loc < 121)).all(1)
        for level in [12, 14, 16]:
            out[name, level] = map_coordinates(
                ct, (loc + n * (level - 14)).T, order=1, output=np.float32
            )
    keep &= ref[14].ravel() > 0
    stats = []
    for (name, level), val in out.items():
        x = val[keep]
        y = ref[level].ravel()[keep]
        err = np.abs(x - y)
        stats.append(
            {
                "w": w,
                "i": i,
                "j": j,
                "mode": name,
                "level": level,
                "n": len(err),
                "mae": float(err.mean()),
                "p95": float(np.percentile(err, 95)),
                "corr": float(np.corrcoef(x, y)[0, 1]),
            }
        )
    return (
        stats,
        ref[14],
        out["naive", 14].reshape(128, 128),
        out["lift", 14].reshape(128, 128),
        keep.reshape(128, 128),
    )


def report():
    rows = json.loads(Path("heldout.json").read_text())
    metrics = []
    Path("measurements").mkdir(exist_ok=True)
    for w in segments:
        g = read_grid(Path("cache") / w / "mesh")
        mask = np.load(Path("cache") / w / "supervision_mask.npy", mmap_mode="r")
        for r in rows:
            if r[0] == w:
                metrics += repro(r, g, mask)[0]
    with open("measurements/reprojection.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    for w in [*segments, "all"]:
        group = [r for r in metrics if (r["w"] == w or w == "all") and r["level"] == 14]
        for name in ["naive", "depth", "lift"]:
            scores = [row for row in group if row["mode"] == name]
            print(
                w,
                name,
                len(scores),
                sum(s["n"] for s in scores),
                round(np.mean([s["mae"] for s in scores]), 4),
                round(np.mean([s["corr"] for s in scores]), 5),
            )
    print("MAE across planes")
    for l in [12, 14, 16]:
        print(
            l,
            [
                round(
                    np.mean(
                        [
                            s["mae"]
                            for s in metrics
                            if s["level"] == l and s["mode"] == m
                        ]
                    ),
                    4,
                )
                for m in ["naive", "depth", "lift"]
            ],
        )


if __name__ == "__main__":
    report()
