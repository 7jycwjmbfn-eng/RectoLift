"""Repeat the convention search with the development cubes, never the validation set."""

import json
from pathlib import Path

import numpy as np

from calibrate import score
from native import raw, segments, slab
from rectolift import project, read_grid


def main():
    for w in segments:
        grid = read_grid(Path("cache") / w / "mesh")
        tests = []
        for t in json.loads(Path("samples.json").read_text()):
            if t[0] != w:
                continue
            _, i, j, *key = t
            ct = np.fromfile(raw(key), "u1").reshape(128, 128, 128)
            img = np.fromfile(slab(w, i, j), "u1").reshape(28, 128, 128)[14]
            yx = np.stack(np.mgrid[:128, :128], -1).reshape(-1, 2) + [128 * i, 128 * j]
            pts, _, ok = project(grid, yx, 20, (0, 0, 0))
            sel = (
                ok
                & (
                    (pts - np.array(key) * 128 > 18) & (pts - np.array(key) * 128 < 109)
                ).all(1)
                & (img.ravel() > 0)
            )
            if sel.sum() < 400:
                continue
            tests.append(
                score(grid, 20, yx[sel], ct, np.array(key) * 128, img.ravel()[sel])
            )
        wins = sum(t[0][1] == (0.5, 0.5, 0.5) for t in tests)
        print(
            w,
            "tiles",
            len(tests),
            "phase matches",
            wins,
            "median best error",
            np.median([t[0][0] for t in tests]),
        )


if __name__ == "__main__":
    main()
