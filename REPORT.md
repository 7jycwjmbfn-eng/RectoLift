# RectoLift experiment report

20 December 2026 · [Reproduction instructions](README.md) · [Aggregate data](evidence/)

**What can be reused?** A training pipeline that samples native CT cubes needs to know which voxel corresponds to a supervised surface pixel. A half-pixel mistake is easy to miss in a mesh visualization. RectoLift measures the corresponding intensity error against the paired render, then builds sparse supervision with an explicit ignore class. Researchers can reuse surface annotations without tracing them again in 3D.

**What is established?** The conversion reproduces the reference intensity very closely on one scan. A separate transfer experiment shows a small, variable improvement. These measurements do not establish the physical depth of ink or a new reading of the papyrus.

## Registration test

We used PHerc0139, scan `20250728140407` at 9.362 µm, with the corresponding native tifxyz meshes, surface renders and ScrollPrize ink annotations. The source label path contains `21slices`. The actual selected renders have 28 planes and the annotation arrays have support at zero-based plane 14.

For pixel (row, col), evaluate the bilinear mesh at ((row + a) / 20, (col + b) / 20). Compute the unit normal as the normalized cross product of the column derivative and the row derivative, using ZYX vectors. Add (d + layer − 14) times that normal to the interpolated point. Sample native CT trilinearly at that position.

We tested 12 combinations of a and b in {0, 0.5} and d in {−0.5, 0, 0.5}. Of [70 development pairs](samples.json), 63 had at least 400 usable interior samples. All 63 minimized MAE at **(0.5, 0.5, 0.5)**. This is a convention for the selected render, with no claim of universality.

We froze this choice and evaluated [50 other tiles](heldout.json) with ten per winding. Seed 20261220 shuffles candidates with at least 3,000 supervised pixels. We required at least 1,700 interior supervised samples in the selected CT cube and excluded development tiles and cubes. All methods use the same valid pixels within each tile. The test covers supervised interiors of the same scan. It does not probe the full surface boundary.

| Winding | Plane 14 pixels | Grid origin | Depth only | RectoLift |
| --- | ---: | ---: | ---: | ---: |
| w035 | 63,976 | 15.7992 | 5.8869 | 0.5427 |
| w039 | 60,401 | 12.8414 | 5.6812 | 0.5645 |
| w040 | 67,792 | 13.5412 | 5.1533 | 0.5319 |
| w041 | 65,037 | 12.6352 | 5.2995 | 0.5325 |
| w044 | 74,594 | 11.3211 | 4.9871 | 0.5183 |
| **All** | **331,800** | **13.2276** | **5.4016** | **0.5380** |

Values are means of tile-level mean absolute errors in 8-bit intensity units. The two controls use (0, 0, 0) and (0, 0, 0.5). They are mathematical controls implemented here. We did not benchmark a competing software package. Mean tile Pearson correlations were 0.91350, 0.97987 and 0.99994. RectoLift also achieved MAE 0.8064 and 0.8973 on neighbouring planes 12 and 16. [All 450 measurements](evidence/reprojection.csv) include sample counts and 95th-percentile errors.

![First test tile per winding, pooled absolute errors on the same scale](evidence/error.png)

Each displayed cell averages an 8×8 region. Grey cells have fewer than 16 usable pixels. Examples are the first held-out tile of each winding in manifest order.

## Export checks

[Source counts](evidence/counts.json) total 5,023,011 supervised pixels (1,914,370 ink, 3,108,641 background). The conversion ignored 99,289 positive map pixels outside the supervision mask. It also checks for invalid mesh vertices, degenerate quads and out-of-bounds points.

- **Parquet** drops 4,715 source pixels whose rounded centre voxels have both classes. It preserves floating-point locations and allows same-class repeats. Its [50,641 runs](evidence/parquet_counts.json) contain 5,018,296 points, including 1,912,013 ink points. Runs follow contiguous same-class pixels within one row and split at 3D jumps greater than two voxels. They are synthetic scanline groups. Do not treat them as human scribbles or independent split units.
- **Zarr** samples offsets −2 through +2 voxels along each normal. Bitwise union makes conflict detection independent of input order. We masked 12,028 mixed-class voxels, leaving 8,547,542 ink and 13,893,025 background voxels across 692 chunks. This width is a training choice. It does not measure physical ink thickness.
- **Rebuild** from an empty download cache produced the same Parquet SHA-256 on this environment, `6e46c53ac740da648cb7b8fc9007437b04f8b1d19d27a56a4c2d0f66f590a17d`. Different library versions can change serialization.
- **STOS compatibility** was tested with the official [data.py](https://github.com/ScrollPrize/villa/blob/main/vesuvius/src/vesuvius/ink_detection/stos/data.py) (SHA-256 `b0b02b26f477b187cf9c2e350e3f0214e643d0afde635adf8ddc9fae41562029`). Its manifest and label loaders read all points, counts and run IDs with `tube_radius=0`, yielding 677 occupied STOS cells. The compiled CT reader was unavailable, so the parser test supplied raising stubs for two unused reader imports. This check covers label loading only. Full STOS training remains untested.

## Cross-scroll experiment

We trained a small 3D U-Net on PHerc0139 CT with either grid-origin or calibrated voxel labels and evaluated both on PHerc0846B (scan `20250804142305`, z11lasagna). We used the same 510 CT cubes selected by at least 7,000 calibrated labelled voxels, the same crop centres drawn from calibrated points, and paired initializations. This fixes the inputs, although the sampling frame depends on the calibrated map. The numbers compare the two target constructions under that choice.

Each run used 480 AdamW steps, a one-cycle schedule peaking at 0.002, batches of eight 48³ crops, class-balanced centre selection, masked class-balanced logistic loss and BF16. No PHerc0846B data entered training. See [transfer.py](transfer.py).

The [external subset](external846.py) retains points at least 17 voxels inside each 128³ cube, with at least 1,300 retained points per cube and side. The 180 cubes contain 1,105,087 points including 185,327 positives (16.77%). Scores average five trilinearly interpolated predicted probabilities along the supplied normal at offsets −2 through +2. FPR80 uses the positive-score 20th percentile on the evaluation set and describes an ROC operating point. It cannot serve as a prospectively tuned deployment threshold.

| Seed | AP grid | AP lift | AUROC grid | AUROC lift | FPR80 grid | FPR80 lift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 17 | 0.18015 | 0.18464 | 0.52750 | 0.54406 | 0.77764 | 0.74602 |
| 43 | 0.15780 | 0.20174 | 0.47695 | 0.57067 | 0.83628 | 0.72902 |
| 89 | 0.20024 | 0.19603 | 0.56328 | 0.55218 | 0.73023 | 0.74983 |
| **Mean** | **0.17940** | **0.19414** | **0.52258** | **0.55564** | **0.78138** | **0.74162** |

The [six score files](evidence/) use `-1` for pooled points and `0` and `1` for the supplied halves. Values are AP, AUROC and FPR80 in that order. Higher AP and AUROC are better. Lower FPR80 is better.

Seed 43 accounts for most of the average gain. Seed 89 regressed on all three metrics. Three seeds, spatially correlated points and one model-assisted external annotation set are insufficient to claim robust detection gains. High false-positive rates also make the predictions unsuitable as evidence of legible letters. The strongest result here is reproducible geometric alignment and a usable export.

## Environment

Python 3.12, NumPy 2.5.4, SciPy 1.18.1, tifffile 2026.10.15, Zarr 2.18.7, numcodecs 0.15.2 and PyArrow 26.0.0. The optional benchmark used PyTorch 2.11.0+cu128 and scikit-learn 1.9.1 on an RTX 5090 D v2. A second run of all six training jobs reproduced all six JSON score files byte for byte on this machine. Training may vary on other hardware or library versions. See [source attribution and terms](README.md#sources-and-terms).

## Follow-up on seed sensitivity

The initial AP difference did not replicate reliably. We kept the original sampling, CT blocks, labels, training code and evaluation fixed and ran seven additional paired initializations (101 through 107). These are repetitions on the same external scroll, with no new test data.

| Seeds | AP grid | AP lift | Lift AP wins | Mean AP change | 95% paired t interval across seeds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original 3 | 0.17940 | 0.19414 | 2/3 | +0.01474 | −0.04900 to +0.07848 |
| Additional 7 | 0.19033 | 0.19070 | 2/7 | +0.00037 | −0.01755 to +0.01829 |
| Combined 10 | 0.18705 | 0.19173 | 4/10 | +0.00468 | −0.01040 to +0.01977 |

The additional runs changed mean AUROC from 0.54538 to 0.54832 and FPR80 from 0.75048 to 0.74860. All three intervals include zero. The intervals describe variation across initializations on a fixed benchmark. They say nothing about uncertainty across scrolls. Use the tool for alignment and data conversion. A detection gain remains unproven.

Run **python replicate.py external** after the data preparation described in the README to repeat the 14 extra jobs. Run **python paired.py** to recompute the table directly from the committed JSON files.
