"""With villa installed, verify compatibility with its STOS label reader."""

import json
from pathlib import Path

import numpy as np
from vesuvius.ink_detection.stos.data import load_labels, load_manifest

data = Path("dataset")
stats = json.loads((data / "parquet_counts.json").read_text())
spec = load_manifest(data / "scrolls.json")[0]
assert Path(spec.labels).resolve() == (data / "native139.parquet").resolve()
s = load_labels(spec.labels, scroll=spec.scroll, tube_radius=0)
assert s.ink_N.sum() == sum(r["ink"] for r in stats.values())
assert len(s.ink_N) == sum(r["points"] for r in stats.values())
assert np.isfinite(s.points_zyx_N3).all()
assert len(np.unique(s.scribble_N)) == sum(r["runs"] for r in stats.values())
print(
    "PASS points, ink, occupied cells", len(s.ink_N), int(s.ink_N.sum()), len(s.cells)
)
