import concurrent.futures as cf
import json
from pathlib import Path

from fetch_labels import get
from source import s3, segments, volume


def surf(w):
    return f"PHerc0139/segments/{segments[w]}/surface-volumes/9.362um-1.2m-113keV-volume-20250728140407.zarr/0/"


def pull(rel, local, expected=None):
    p = Path("cache") / local
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        x = get(s3 + rel).content
        if expected is not None:
            assert len(x) == expected
        p.write_bytes(x)
    if expected is not None:
        assert p.stat().st_size == expected
    return p


def mesh(w):
    d = f"PHerc0139/segments/{segments[w]}/mesh/{segments[w][:14]}-on-20250728140407-9.362um.tifxyz/"
    for f in ["x.tif", "y.tif", "z.tif", "meta.json"]:
        pull(d + f, f"{w}/mesh/{f}")
    meta = json.loads(pull(surf(w) + ".zarray", f"{w}/render.json").read_text())
    print(w, meta["shape"], flush=True)


def raw(k):
    return pull(volume + "/".join(map(str, k)), "ct/" + "_".join(map(str, k)), 128**3)


def slab(w, i, j):
    return pull(surf(w) + f"0/{i}/{j}", f"{w}/slabs/{i}_{j}", 28 * 128**2)


if __name__ == "__main__":
    path = pull(volume + ".zarray", "scan.json")
    print(path.read_text())
    with cf.ThreadPoolExecutor(5) as pool:
        list(pool.map(mesh, segments))
