"""Measure pixel/depth conventions against paired Zarr volumes before lifting."""

import argparse
import itertools
from pathlib import Path

import numpy as np
import zarr
from scipy.ndimage import map_coordinates

from rectolift import project, read_grid


def score(grid, step, yx, ct, origin, obs):
    trials = []
    for dr, dc, dz in itertools.product((0.0, 0.5), (0.0, 0.5), (0.0, -0.5, 0.5)):
        pts, _, ok = project(grid, yx, step, (dr, dc, dz))
        xyz = pts - origin
        good = ok & ((xyz >= 0) & (xyz < np.array(ct.shape) - 1)).all(1) & (obs > 0)
        if trials:
            good &= trials[-1][-1]
        pred = map_coordinates(ct, xyz.T, order=1, output=np.float32)
        trials.append(((dr, dc, dz), pred, good))
    keep = trials[-1][-1]
    if keep.sum() < 128 or obs[keep].std() < 3:
        raise ValueError("Too little usable contrast or overlap")
    return sorted(
        (float(np.mean(abs(p[keep] - obs[keep]))), phase) for phase, p, _ in trials
    )


def probe(grid, step, ct, render, layer, y, x):
    if ct.dtype != np.uint8 or render.dtype != np.uint8:
        raise ValueError("Expected uint8 ZYX arrays")
    if not (
        0 <= layer < render.shape[0]
        and 0 <= y <= render.shape[1] - 64
        and 0 <= x <= render.shape[2] - 64
    ):
        raise ValueError("Need a 64 x 64 interior tile")
    yx = np.stack(np.mgrid[y : y + 64, x : x + 64], -1).reshape(-1, 2)
    q, _, ok = project(grid, yx, step)
    if not ok.all():
        raise ValueError("Choose a tile inside the mesh, away from holes")
    lo = np.maximum(np.floor(q.min(0)).astype(int) - 4, 0)
    hi = np.minimum(np.ceil(q.max(0)).astype(int) + 5, np.array(ct.shape))
    if np.any(hi <= lo) or np.any(hi - lo > 256):
        raise ValueError("Out of range or discontinuous geometry")
    part = ct[tuple(slice(a, b) for a, b in zip(lo, hi))]
    return score(
        grid, step, yx, part, lo, render[layer, y : y + 64, x : x + 64].ravel()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mesh", type=Path)
    p.add_argument("ct", help="Path to local native Zarr array, including level /0")
    p.add_argument(
        "render", help="Path to local rendered Zarr array, including level /0"
    )
    p.add_argument("--layer", type=int, required=True)
    p.add_argument("--step", type=float, required=True)
    p.add_argument(
        "--tile",
        nargs=2,
        type=int,
        action="append",
        required=True,
        metavar=("ROW", "COL"),
    )
    a = p.parse_args()
    g = read_grid(a.mesh)
    ct = zarr.open_array(a.ct, mode="r")
    surface = zarr.open_array(a.render, mode="r")
    rows = [probe(g, a.step, ct, surface, a.layer, *tile) for tile in a.tile]
    scores = sorted(
        (np.median([{q: e for e, q in r}[k] for r in rows]), k) for _, k in rows[0]
    )
    for e, k in scores:
        print(f"Median MAE {e:.3f}   --phase", *k)
    if len(rows) < 3 or scores[0][0] > 2 or scores[1][0] - scores[0][0] < 1:
        print(
            "Inconclusive. Check scan identity, depth orientation and additional tiles before use."
        )
