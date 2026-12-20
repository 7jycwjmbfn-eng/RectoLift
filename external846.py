import concurrent.futures as cf
import hashlib
import json
from pathlib import Path

import numpy as np

from fetch_labels import get

URL = "https://huggingface.co/datasets/vincentl065/herculaneum-ink-labels/resolve/main/PHerc0846B/z11lasagna/z11_hand_strokes_v1/labels_3d/points.npz"
s3 = "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0846B/volumes/20250804142305-9.362um-1.2m-113keV-masked.zarr/0/"


def main():
    d = Path("external")
    d.mkdir(exist_ok=True)
    f = d / "points.npz"
    if not f.exists():
        f.write_bytes(get(URL).content)
    assert (
        hashlib.sha256(f.read_bytes()).hexdigest()
        == "3c3f08773bdf7267109a6f78b96a605ec791ca7604390d8594fd24ffcabcb51d"
    )
    a = np.load(f)
    p = a["zyx"]
    h = a["half"]
    n = a["normal_zyx"]
    l = a["label"]

    k = p.astype(np.int32) // 128
    key = k[:, 0] * 10000 + k[:, 1] * 100 + k[:, 2]
    ok = ((p % 128 >= 17) & (p % 128 < 111)).all(1)
    records = []
    for side in (0, 1):
        keys, c = np.unique(key[(h == side) & ok], return_counts=True)
        ids = keys[c >= 1300]
        print(side, len(ids), int(c[c >= 1300].sum()), "points")
        for j in ids:
            records.append([side, int(j // 10000), int(j // 100 % 100), int(j % 100)])
    assert len({tuple(r[1:]) for r in records}) == len(records)
    np.random.default_rng(84).shuffle(records)
    (d / "cubes").mkdir(exist_ok=True)
    (d / "cubes.json").write_text(json.dumps(records))

    def one(r):
        key = "/".join(map(str, r[1:]))
        f = d / "cubes" / key.replace("/", "_")
        if not f.exists() or f.stat().st_size != 128**3:
            data = get(s3 + key).content
            if len(data) != 128**3:
                raise ValueError(key)
            f.write_bytes(data)

    with cf.ThreadPoolExecutor(8) as pool:
        list(pool.map(one, records))
    order = np.argsort(key)
    sk = key[order]
    indices = []
    pts = []
    normals = []
    labels = []
    sides = []
    for i, (side, z, y, x) in enumerate(records):
        v = 10000 * z + 100 * y + x
        ix = order[sk.searchsorted(v) : sk.searchsorted(v + 1)]
        ix = ix[ok[ix] & (h[ix] == side)]
        indices.append(np.full(len(ix), i, np.int32))
        pts.append(p[ix] % 128)
        normals.append(n[ix])
        labels.append(l[ix])
        sides.append(h[ix])
    np.savez(
        d / "eval.npz",
        idx=np.concatenate(indices),
        p=np.concatenate(pts),
        n=np.concatenate(normals),
        l=np.concatenate(labels),
        side=np.concatenate(sides),
        sides=np.array(records)[:, 0],
    )


if __name__ == "__main__":
    main()
