"""Compute source data counts and cross-scroll metrics without any raw scans."""

import csv
import json
from pathlib import Path

import numpy as np

p = Path("evidence")
rows = list(csv.DictReader((p / "reprojection.csv").open()))
for mode in ["naive", "depth", "lift"]:
    r = [x for x in rows if x["level"] == "14" and x["mode"] == mode]
    print(
        mode,
        len(r),
        "patches",
        sum(int(x["n"]) for x in r),
        "pixels",
        "tile mean MAE",
        np.mean([float(x["mae"]) for x in r]),
    )
for g in (0, 1):
    a = np.array(
        [
            json.loads((p / f"seed{s}_calibrated{g}.json").read_text())["-1"]
            for s in [17, 43, 89]
        ]
    )
    print("calibrated", bool(g), "AP, AUC, FPR80", a.mean(axis=0))
print(
    "Parquet centres",
    sum(
        t["points"]
        for t in json.loads((p / "parquet_counts.json").read_text()).values()
    ),
)
print("Zarr", json.loads((p / "counts.json").read_text())["union"])
