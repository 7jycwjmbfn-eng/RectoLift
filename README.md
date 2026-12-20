# RectoLift

Turn surface ink annotations into sparse 3D training targets on the native CT grid. RectoLift checks pixel and depth conventions against the released surface render, keeps unlabelled regions out of the loss, and drops conflicting assignments across windings.

The included recipe reconstructs **5,018,296 labelled point centres** from five PHerc0139 windings. It writes a Parquet file and manifest for the [STOS label reader](https://github.com/ScrollPrize/villa/tree/main/vesuvius/src/vesuvius/ink_detection/stos), plus a separate sparse Zarr volume for voxel training. You can build both without downloading the full CT scan or using a GPU.

[Experiment report](REPORT.md) · [Per-tile measurements](evidence/reprojection.csv) · [Input fingerprints](expected.json)

![Reprojection error by winding and paired cross-scroll average precision](evidence/results.png)

On 50 held-out tiles, mean absolute intensity error fell from **13.228 to 0.538** on an 8-bit scale against a simple grid-origin projection. This measures agreement with the render. Cross-scroll ink detection is still weak. Only 4 of 10 paired runs improved AP on PHerc0846B. The [seven additional seeds](REPORT.md#follow-up-on-seed-sensitivity) gave a mean AP change of +0.00037. The plot above shows the original three pairs.

## Reproduce the PHerc0139 conversion

Use Python 3.12 in a fresh environment. Check the upstream data terms below before running any download. Run from the repository root.

```sh
git clone https://github.com/7jycwjmbfn-eng/RectoLift.git
cd RectoLift
python -m pip install -r requirements.txt
python -m unittest -v
python summarize.py
python paired.py
```

These tests and the evidence summary work offline after installation. To fetch the public meshes, scan metadata, supervision masks and ink maps and build local targets, run

```sh
python prepare.py
```

The recipe checks the input meshes and reconstructed label arrays against SHA-256 fingerprints. It reads one representative per distinct content hash within each source array. The measured manifest contained 30,584 entries and 1,068 representatives. Reuse the cache for validation. Start a new build in a fresh directory if `dataset/labels.zarr` exists.

| Local output under `dataset/` | Meaning |
| --- | --- |
| `native139.parquet` and `scrolls.json` | Floating-point ZYX centres in same-class scanline runs, linked to the appropriate level-0 volume. Use tube radius zero. |
| `labels.zarr/0` | Sparse uint8 ZYX volume, 128³ chunks. 0 ignore, 1 background, 2 ink. Each point contributes up to five rounded normal samples. |
| `labels.csv` | Occupied chunk indices and counts for sparse sampling. |
| `w*.npz` | Per-winding centres before collision handling. Arrays are `zyx`, `normal_zyx`, `picture_yx` and `label` (0 background, 1 ink). |
| `counts.json` and `parquet_counts.json` | Coverage and conflict counts for each representation. |

To read just one labelled CT region without expanding the whole array, use the chunk index.

```python
import csv
import zarr

with open("dataset/labels.csv", newline="") as f:
    row = next(csv.DictReader(f))
key = tuple(int(row["chunk_" + axis]) for axis in "zyx")
labels = zarr.open_group("dataset/labels.zarr", mode="r")["0"].blocks[key]
valid = labels != 0
ink = labels == 2
print(key, valid.sum(), ink.sum())
```

With the official Villa STOS environment installed, run `python verify_stos.py` to check manifest resolution, point counts, finiteness, ink count and run IDs. The [report](REPORT.md) describes the scope of the parser test.

## Reproduce the experiments

After `prepare.py`, these commands fetch selected public CT chunks and matching renders. The first two use separate, fixed sample lists.

```sh
python discovery.py
python validate.py
python errors.py
python figures.py
```

Compare `measurements/reprojection.csv` with the committed [reference CSV](evidence/reprojection.csv). `errors.py` refreshes the residual plot from the source tiles. `figures.py` plots the committed evidence. The optional `holdout.py` regenerates `heldout.json` from the masks and the development exclusions.

For the optional six training runs, install CUDA-enabled PyTorch with BF16 support and scikit-learn. Training and evaluation read about 1.45 GB of CT blocks before caching, plus the external point file. Run

```sh
python external846.py
python transfer.py external
```

Results and local checkpoints go to `bench/`. See [the protocol and results](REPORT.md#cross-scroll-experiment) for the tested stack, metric definitions and limits.

## Use another registered surface

Supply a tifxyz directory containing `x.tif`, `y.tif` and `z.tif` in level-0 voxel units. The matching uint8 CT and rendered Zarr arrays must share the same scan and orientation. The following values illustrate the PHerc0139 convention. Replace paths, dimensions, layer, pitch and tile positions for your data.

```sh
python calibrate.py mesh.tifxyz ct.zarr/0 render.zarr/0 --step 20 --layer 14 --tile 1000 1500 --tile 1200 1600 --tile 1700 1900
python rectolift.py mesh.tifxyz ink.tif mask.tif output --shape 20974 6621 6621 --scan 20250728140407 --step 20 --phase 0.5 0.5 0.5 --radius 2
```

Choose upper-left coordinates of several 64×64 interior tiles with contrast. Use the lowest-error phase only when the separation is convincing. The search tests 12 conventions and cannot correct a mismatched scan, an arbitrary registration warp or a flipped canvas. `--shape` is Z Y X and `--phase` is row, column, normal offset. Check your scan identity independently.

The two binary TIFFs must cover the full mesh canvas (grid shape times pitch), with values 0 and 1 or 255. A zero supervision mask always means ignore. Use a new output directory. This generic command writes points, Zarr and a chunk index. The multi-winding Parquet recipe is specific to PHerc0139.

## Sources and terms

- [Vesuvius Challenge data](https://scrollprize.org/data) and the [ScrollPrize ink_9um bucket](https://huggingface.co/buckets/scrollprize/datasets/tree/ink_9um). Thanks to the scroll custodians, EduceLab, the Vesuvius Challenge team and contributing segmenters and annotators. Exact scan and segment identifiers are in [source.py](source.py) and [native.py](native.py).
- [vincentl065, PHerc0846B z11 hand strokes v1](https://huggingface.co/datasets/vincentl065/herculaneum-ink-labels/tree/main/PHerc0846B/z11lasagna/z11_hand_strokes_v1), used for the external evaluation under the upstream CC BY-NC 4.0 terms. The annotations include model assistance.
- The [MIT license](LICENSE) covers the original software and documentation. Upstream data keep their own terms. This repository contains code, sampling indices and aggregate measurements. CT, annotations, projected targets and weights are generated or fetched locally. Developed with assistance from OpenAI Codex.
