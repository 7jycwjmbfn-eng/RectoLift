"""RectoLift: a sparse, scan-space label writer for native CT."""

import argparse
import itertools
from pathlib import Path

import numpy as np
import tifffile
import zarr
from numcodecs import Blosc


def read_grid(folder):
    grid = np.stack([tifffile.imread(Path(folder) / (k + ".tif")) for k in "zyx"], -1)
    if grid.ndim != 3 or min(grid.shape[:2]) < 2:
        raise ValueError("Expected a tifxyz grid")
    return grid.astype(np.float32, copy=False)


def project(grid, yx, step, phase=(0.5, 0.5, 0.5)):
    """Pixel centres -> bilinear mesh -> half-slice offset. All vectors are ZYX."""
    hw = np.array(grid.shape[:2])
    uv = (np.asarray(yx, dtype=np.float64) + phase[:2]) / step
    i, j = np.floor(uv).astype(int).T
    ok = (i >= 0) & (j >= 0) & (i < hw[0] - 1) & (j < hw[1] - 1)
    i = np.clip(i, 0, hw[0] - 2)
    j = np.clip(j, 0, hw[1] - 2)
    u, v = (uv - np.c_[i, j]).T[:, :, None].astype(np.float32)
    q, r, s, t = grid[i, j], grid[i, j + 1], grid[i + 1, j], grid[i + 1, j + 1]
    for vert in (q, r, s, t):
        ok &= np.isfinite(vert).all(1) & (vert >= 0).all(1)
    dx = (r - q) * (1 - u) + (t - s) * u
    dy = (s - q) * (1 - v) + (t - r) * v
    normal = np.cross(dx, dy)
    norm = np.linalg.norm(normal, axis=1)
    ok &= norm > 1e-5
    normal /= np.maximum(norm[:, None], 1e-6)
    base = (q * (1 - v) + r * v) * (1 - u) + (s * (1 - v) + t * v) * u
    return base + phase[2] * normal, normal, ok


def lift(grid, ink, mask, shape, step, phase):
    if ink.shape != mask.shape or ink.ndim != 2:
        raise ValueError("2D labels and 2D supervision mask must match")
    if tuple(np.rint(np.array(grid.shape[:2]) * step).astype(int)) != ink.shape:
        raise ValueError("Canvas dimensions disagree with mesh spacing")
    if step <= 0 or not np.isfinite(phase).all():
        raise ValueError("Invalid pitch or phase")
    for arr in (ink, mask):
        if not np.isin(arr, [0, 1, 255]).all():
            raise ValueError("Expected a binary ink image and a binary mask")
    yx = np.argwhere(mask > 0).astype(np.int32)
    pts, normal, valid = project(grid, yx, step, phase)
    valid &= ((pts >= 0) & (pts < np.asarray(shape))).all(axis=1)
    label = (ink[tuple(yx.T)] > 0).astype(np.uint8)
    return {
        "zyx": pts[valid],
        "normal_zyx": normal[valid],
        "picture_yx": yx[valid],
        "label": label[valid],
    }


def encode(points, shape, radius=2):
    """Splat sparse labels without constructing a dense CT-shaped array."""
    p, n, y = points["zyx"], points["normal_zyx"], points["label"]
    for d in range(-radius, radius + 1):
        ijk = np.rint(p + d * n).astype(np.int32)
        ok = ((ijk >= 0) & (ijk < np.array(shape))).all(1)
        yield np.ravel_multi_index(ijk[ok].T, shape), y[ok] + 1


def consolidated(files, shape, radius):
    # A bitwise union is order independent. Reject both labels on conflict.
    keys = []
    vals = []
    for file in files:
        with np.load(file) as f:
            points = {k: f[k] for k in ["zyx", "normal_zyx", "label"]}
        for k, v in encode(points, shape, radius):
            keys.append(k)
            vals.append(v)
    k = np.concatenate(keys)
    v = np.concatenate(vals)
    del keys, vals
    order = np.argsort(k, kind="stable")
    k = k[order]
    v = v[order]
    starts = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    if not len(k):
        raise ValueError("No in-bounds supervision")
    return k[starts], np.bitwise_or.reduceat(v, starts)


def write_zarr(files, shape, out, scan, radius=2):
    if Path(out).exists():
        raise FileExistsError(out)
    if radius < 0:
        raise ValueError("radius must be >=0")
    if Path(out).with_suffix(".csv").exists():
        raise FileExistsError("Refusing to replace an existing chunk index")
    k, v = consolidated(files, shape, radius)
    counts = np.bincount(v, minlength=4)
    use = v != 3
    coords = np.stack(np.unravel_index(k[use], shape), 1).astype(np.int32)
    v = v[use]
    cs = 128
    code = np.ravel_multi_index((coords // cs).T, (np.array(shape) + cs - 1) // cs)
    order = code.argsort()
    code = code[order]
    coords = coords[order]
    v = v[order]
    starts = np.r_[0, np.flatnonzero(code[1:] != code[:-1]) + 1, len(code)]
    if not len(code):
        raise ValueError("All labels conflict")
    group = zarr.open_group(str(out), mode="w-")
    arr = group.create_dataset(
        "0",
        shape=tuple(shape),
        chunks=(cs,) * 3,
        dtype="u1",
        fill_value=0,
        compressor=Blosc(cname="zstd", clevel=3),
        dimension_separator="/",
    )
    rows = []
    for a, b in itertools.pairwise(starts):
        origin = coords[a] // cs * cs
        extent = np.minimum(np.array(shape) - origin, cs)
        crop = np.zeros(tuple(extent), np.uint8)
        crop[tuple((coords[a:b] - origin).T)] = v[a:b]
        arr[tuple(slice(i, i + l) for i, l in zip(origin, extent))] = crop
        rows.append(
            [
                *map(int, origin // cs),
                int((v[a:b] == 1).sum()),
                int((v[a:b] == 2).sum()),
            ]
        )
    info = {
        "scan": scan,
        "axis_order": "zyx",
        "radius": radius,
        "classes": {"0": "ignore", "1": "background", "2": "ink"},
        "background": int(counts[1]),
        "ink": int(counts[2]),
        "removed_conflicts": int(counts[3]),
        "chunks": len(rows),
    }
    group.attrs.update(info)
    np.savetxt(
        Path(out).with_suffix(".csv"),
        rows,
        delimiter=",",
        header="chunk_z,chunk_y,chunk_x,background,ink",
        fmt="%d",
        comments="",
    )
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Lift a binary 2D ink map and supervision TIFF onto its native CT grid"
    )
    p.add_argument("mesh")
    p.add_argument("ink")
    p.add_argument("mask")
    p.add_argument("out", type=Path)
    p.add_argument("--scan", required=True)
    p.add_argument("--shape", nargs=3, type=int, required=True)
    p.add_argument("--step", type=float, required=True)
    p.add_argument(
        "--phase", nargs=3, type=float, required=True, metavar=("ROW", "COL", "DEPTH")
    )
    p.add_argument("--radius", type=int, default=2)
    args = p.parse_args()
    data = lift(
        read_grid(args.mesh),
        tifffile.imread(args.ink),
        tifffile.imread(args.mask),
        args.shape,
        args.step,
        args.phase,
    )
    args.out.mkdir(parents=True, exist_ok=False)
    np.savez(args.out / "points.npz", **data)
    print(
        write_zarr(
            [args.out / "points.npz"],
            args.shape,
            args.out / "labels.zarr",
            args.scan,
            args.radius,
        )
    )
