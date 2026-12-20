import hashlib
import json
from pathlib import Path

import numpy as np

from native import segments, volume
from rectolift import lift, read_grid, write_zarr


def build():
    for file, expected in json.loads(
        Path(__file__).with_name("expected.json").read_text()
    ).items():
        if hashlib.sha256(Path(file).read_bytes()).hexdigest() != expected:
            raise ValueError(f"{file}: the input is not the validated version")
    meta = json.loads(Path("cache/scan.json").read_text())
    assert meta["shape"] == [20974, 6621, 6621] and meta["dtype"] == "|u1"
    dst = Path("dataset")
    if (dst / "labels.zarr").exists():
        raise FileExistsError("Build into a fresh working directory")
    dst.mkdir(exist_ok=True)
    stats = {}
    for w in segments:
        d = Path("cache") / w
        ink = np.load(d / "inklabels.npy")
        mask = np.load(d / "supervision_mask.npy")
        grid = read_grid(d / "mesh")
        assert json.loads((d / "render.json").read_text())["shape"] == [28, *ink.shape]
        result = lift(grid, ink, mask, meta["shape"], 20, (0.5, 0.5, 0.5))
        np.savez(dst / (w + ".npz"), **result)
        stats[w] = {
            "background": int((result["label"] == 0).sum()),
            "ink": int(result["label"].sum()),
            "outside_mask": int(np.count_nonzero((mask == 0) & (ink > 0))),
            "invalid": int(np.count_nonzero(mask) - len(result["label"])),
            "z_min": float(result["zyx"][:, 0].min()),
            "z_max": float(result["zyx"][:, 0].max()),
        }
        print(w, stats[w], flush=True)
    files = [dst / (w + ".npz") for w in segments]
    stats["union"] = write_zarr(files, meta["shape"], dst / "labels.zarr", volume)
    print(stats["union"], flush=True)
    (dst / "counts.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    build()
