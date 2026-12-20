"""Convert projected pixels to contiguous same-class runs, for STOS with --tube-radius 0."""

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from rectolift import consolidated
from source import s3, segments, volume


def export():
    root = Path("dataset")
    files = [root / (w + ".npz") for w in segments]
    shape = json.loads(Path("cache/scan.json").read_text())["shape"]
    key, v = consolidated(files, shape, 0)
    conflicts = key[v == 3]
    sink = None
    counts = {}
    for w, path in zip(segments, files):
        with np.load(path) as a:
            xyz = a["zyx"]
            k = np.ravel_multi_index(np.rint(xyz).astype(int).T, shape)
            keep = ~np.isin(k, conflicts, kind="sort")
            xyz = xyz[keep]
            yx = a["picture_yx"][keep]
            ink = a["label"][keep]
        split = (
            (np.diff(yx[:, 0]) != 0)
            | (np.diff(yx[:, 1]) != 1)
            | (np.diff(ink) != 0)
            | (np.linalg.norm(np.diff(xyz, axis=0), axis=1) > 2.0)
        )
        start = np.r_[0, np.flatnonzero(split) + 1]
        runs = pa.ListArray.from_arrays(
            pa.array(np.r_[start, len(ink)], type=pa.int32()),
            pa.FixedSizeListArray.from_arrays(pa.array(xyz.ravel()), 3),
        )
        table = pa.table(
            {
                "scroll": pa.array(["PHerc0139"] * len(start)),
                "scribble_id": pa.array([w + "_" + str(x) for x in start]),
                "label": pa.array(np.where(ink[start] > 0, "ink", "no_ink")),
                "points_zyx": runs,
                "source_winding": pa.array([w] * len(start)),
            }
        )
        if sink is None:
            sink = pq.ParquetWriter(
                root / "native139.parquet", table.schema, compression="zstd"
            )
        sink.write_table(table)
        counts[w] = {
            "runs": len(start),
            "points": len(xyz),
            "ink": int(ink.sum()),
            "background": int(len(xyz) - ink.sum()),
            "conflict_pixels": int((~keep).sum()),
        }
    sink.close()
    manifest = [
        {
            "name": "PHerc0139",
            "scroll": "PHerc0139",
            "volume": s3 + volume[:-3],
            "labels": "native139.parquet",
            "weight": 1.0,
            "resolution": 0,
        }
    ]
    (root / "scrolls.json").write_text(json.dumps(manifest, indent=2))
    (root / "parquet_counts.json").write_text(json.dumps(counts, indent=2))
    print({k: sum(i[k] for i in counts.values()) for k in counts[w]})


if __name__ == "__main__":
    export()
