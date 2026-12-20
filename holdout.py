"""Independent test tiles drawn only after freezing the projection geometry."""

import concurrent.futures as cf
import json
from pathlib import Path

import numpy as np

from native import raw, segments, slab
from rectolift import project, read_grid


def choose():
    discovery = json.loads(Path("samples.json").read_text())
    used = {tuple(t[3:]) for t in discovery}
    rows = []
    for w in segments:
        seen = {(i, j) for a, i, j, *_ in discovery if a == w}
        p = Path("cache") / w
        grid = read_grid(p / "mesh")
        mask = np.load(p / "supervision_mask.npy", mmap_mode="r")
        h, b = np.array(mask.shape) // 128
        cov = (
            mask[: 128 * h, : 128 * b].reshape(h, 128, b, 128).astype(bool).sum((1, 3))
        )
        where = np.argwhere(cov >= 3000)
        np.random.default_rng(20261220).shuffle(where)
        n = 0
        for i, j in where:
            if (i, j) in seen:
                continue
            yx = np.stack(np.mgrid[0:128, 0:128], -1).reshape(-1, 2)
            yx = yx + np.array([128 * i, 128 * j])
            q, _, valid = project(grid, yx, 20)
            k = tuple((q[64 * 128 + 64] // 128).astype(int))
            if k in used:
                continue
            xyz = q - np.array(k) * 128
            ok = valid & ((xyz >= 6) & (xyz < 121)).all(1) & (mask[tuple(yx.T)] > 0)
            if ok.sum() < 1700:
                continue
            rows.append([w, int(i), int(j), *map(int, k)])
            used.add(k)
            n += 1
            if n == 10:
                break
        print(w, n)
        assert n >= 3
    return rows


def get_pair(row):
    w, i, j, *k = row
    raw(k)
    slab(w, i, j)


if __name__ == "__main__":
    items = choose()
    Path("heldout.json").write_text(json.dumps(items, indent=1))
    with cf.ThreadPoolExecutor(6) as pool:
        list(pool.map(get_pair, items))
