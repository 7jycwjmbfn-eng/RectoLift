import concurrent.futures as cf
import json
import sys
from pathlib import Path

import numpy as np
from numcodecs import Blosc

from fetch_labels import bucket, files, get, repo
from source import segments


def dedup(w, k):
    p = Path("cache") / w / k
    if not (p / "manifest.json").exists():
        files(w, k)
    rows = json.loads((p / "manifest.json").read_text())
    reps = {}
    for x in rows:
        f = p / x["path"].split("/")[-1]
        if x["xetHash"] not in reps or f.exists():
            reps[x["xetHash"]] = x

    def one(x):
        f = p / x["path"].split("/")[-1]
        if not f.exists() or f.stat().st_size != x["size"]:
            data = get(repo + bucket + "resolve/" + x["path"]).content
            assert len(data) == x["size"]
            f.write_bytes(data)

    with cf.ThreadPoolExecutor(8) as pool:
        list(pool.map(one, reps.values()))
    dim = json.loads((p / ".zarray").read_text())
    _d, h, b = dim["shape"]
    im = np.zeros((h, b), np.uint8)
    hh, ww = dim["chunks"][1:]
    seen = {}
    for x in rows:
        f = x["path"].split("/")[-1]
        if f.startswith("."):
            continue
        a, i, j = map(int, f.split("."))
        assert a == 0
        key = x["xetHash"]
        if key not in seen:
            z = np.frombuffer(
                Blosc().decode((p / reps[key]["path"].split("/")[-1]).read_bytes()),
                np.uint8,
            ).reshape(dim["chunks"])
            assert set(np.flatnonzero(z.any((1, 2)))) <= {14}
            seen[key] = z[14].copy()
        tile = im[hh * i : hh * (i + 1), ww * j : ww * (j + 1)]
        tile[:] = seen[key][: tile.shape[0], : tile.shape[1]]
    print(
        w,
        k,
        len(rows),
        len(reps),
        im.shape,
        np.unique(im),
        np.count_nonzero(im),
        flush=True,
    )
    np.save(p.parent / (k + ".npy"), im)


if __name__ == "__main__":
    for w in sys.argv[1:] or list(segments):
        if w not in segments:
            raise ValueError(w)
        for k in ["inklabels", "supervision_mask"]:
            dedup(w, k)
