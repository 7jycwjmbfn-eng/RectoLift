"""Summarize paired metrics for the pilot and the follow-up separately."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import t


def summarize(root, seeds):
    results = np.array(
        [
            [
                json.loads((root / f"seed{s}_calibrated{i}.json").read_text())["-1"]
                for i in (0, 1)
            ]
            for s in seeds
        ]
    )
    delta = results[:, 1] - results[:, 0]
    n = len(seeds)
    half = t.ppf(0.975, n - 1) * delta.std(0, ddof=1) / np.sqrt(n)
    print("Seeds", seeds)
    print("Grid and lift means (AP, AUROC, FPR80)", results.mean(axis=0))
    print("AP wins", int((delta[:, 0] > 0).sum()), "of", n)
    print("Mean differences", delta.mean(axis=0))
    print(
        "95% t intervals across seeds",
        np.stack([delta.mean(0) - half, delta.mean(0) + half], axis=1),
    )


if __name__ == "__main__":
    pilot = [17, 43, 89]
    extra = list(range(101, 108))
    for group in (pilot, extra, pilot + extra):
        summarize(Path("evidence"), group)
