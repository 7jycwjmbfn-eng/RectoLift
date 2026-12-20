"""Independent follow-up seeds using the original transfer protocol."""

import sys
from pathlib import Path

from transfer import inputs, train

SEEDS = (101, 102, 103, 104, 105, 106, 107)

if __name__ == "__main__":
    Path("bench").mkdir(exist_ok=True)
    ct, targets, e, testct, ev = inputs(sys.argv[1])
    for seed in SEEDS:
        for method in (0, 1):
            train(ct, targets[method], e, testct, ev, seed, method)
