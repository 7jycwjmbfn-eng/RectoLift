import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import map_coordinates
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(3)
torch.backends.cudnn.allow_tf32 = True


def block(a, b, s=1):
    return nn.Sequential(
        nn.Conv3d(a, b, 3, s, 1, bias=False),
        nn.GroupNorm(4, b),
        nn.SiLU(),
        nn.Conv3d(b, b, 3, 1, 1, bias=False),
        nn.GroupNorm(4, b),
        nn.SiLU(),
    )


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = block(1, 12)
        self.down = block(12, 24, 2)
        self.bot = block(24, 48, 2)
        self.mid = block(72, 24)
        self.dec = block(36, 12)
        self.head = nn.Conv3d(12, 1, 1)

    def forward(self, x):
        a = self.enc(x)
        b = self.down(a)
        d = self.bot(b)

        def join(x, y):
            return torch.cat((F.interpolate(x, scale_factor=2, mode="nearest"), y), 1)

        return self.head(self.dec(join(self.mid(join(d, b)), a)))[:, 0]


def norm(x):
    return ((x.float() - 120) / 32).clamp(-3, 3)


import zarr
from sklearn.metrics import average_precision_score, roc_auc_score

from native import raw
from rectolift import project, read_grid


def inputs(external):
    here = Path(external)
    rows = json.loads((here / "cubes.json").read_text())
    testct = torch.from_numpy(
        np.stack(
            [np.fromfile(here / f"cubes/{z}_{y}_{x}", np.uint8) for _, z, y, x in rows]
        )
    ).cuda()
    ev = dict(np.load(here / "eval.npz"))
    # Use the same CT inputs and sample centres for both methods.
    from concurrent.futures import ThreadPoolExecutor

    rows = np.loadtxt("dataset/labels.csv", delimiter=",", skiprows=1, dtype=int)
    key = rows[:, :3]
    key = key[rows[:, 3:].sum(1) >= 7000]

    assert len(key) * 128**3 < 2**31
    with ThreadPoolExecutor(6) as pool:
        paths = list(pool.map(raw, key))
    ct = torch.from_numpy(
        np.stack([np.fromfile(path, np.uint8) for path in paths])
    ).cuda()
    label = zarr.open("dataset/labels.zarr", mode="r")["0"]
    target = torch.from_numpy(
        np.stack([label.blocks[tuple(ijk)].ravel() for ijk in key])
    ).cuda()
    alt = np.zeros((len(key), 128**3), np.uint8)
    cats = []
    for path in sorted(Path("dataset").glob("w*.npz")):
        w = path.stem
        with np.load(path) as pts:
            q = pts["zyx"]
            yx = pts["picture_yx"]
            b = pts["label"]
        lookup = np.full((164, 52, 52), -1, dtype=np.int32)
        lookup[tuple(key.T)] = np.arange(len(key))
        ids = lookup[tuple((q.astype(int) // 128).T)]
        good = (ids >= 0) & ((q % 128 >= 17) & (q % 128 < 111)).all(1)
        cats.append((q[good] % 128, ids[good], b[good]))
        naive, n, _ = project(read_grid(Path("cache") / w / "mesh"), yx, 20, (0, 0, 0))
        for d in range(-2, 3):
            c = np.rint(naive + n * d).astype(np.int32)
            ids = lookup[tuple((c // 128).T)]
            take = ids >= 0
            loc = (c[take] % 128) @ np.array([16384, 128, 1])
            np.bitwise_or.at(alt, (ids[take], loc), b[take] + 1)
    alt[alt == 3] = 0
    q, idx, b = map(np.concatenate, zip(*cats))
    print(len(key), "training cubes", np.bincount(b), "eligible centres")
    return (
        ct,
        [torch.from_numpy(alt).cuda(), target],
        {"p": q, "idx": idx, "l": b},
        testct,
        ev,
    )


def predict(net, ct, e, test, name):
    assert len(ct) == 180 and len(e["n"]) == len(e["p"]) == 1105087
    net.eval()
    off = np.array([-12, -10, -8, -2, -1, 0, 1, 2, 8, 10, 12])
    out = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in test:
            raw = ct[i].reshape(1, 1, 128, 128, 128)
            prob = net(norm(raw))[0].float().sigmoid().cpu().numpy()
            sl = slice(*np.searchsorted(e["idx"], [i, i + 1]))
            p, n = e["p"][sl], e["n"][sl]
            coord = p[:, None, :] + n[:, None, :] * off.astype("f")[None, :, None]
            out.append(map_coordinates(prob, np.moveaxis(coord, 2, 0), order=1))
    np.save(name + ".npy", np.concatenate(out))


def train(ct, target, e, testct, ev, seed, geo, steps=480, B=8, S=48):
    name = f"bench/seed{seed}_calibrated{geo}"
    test = np.arange(len(ev["sides"]))
    train_ix = np.arange(len(e["l"]))
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = Net().cuda()
    optim = torch.optim.AdamW(
        net.parameters(), lr=0.002, weight_decay=0.005, fused=True
    )
    sch = torch.optim.lr_scheduler.OneCycleLR(
        optim, 0.002, total_steps=steps, pct_start=0.1
    )
    ids = np.stack(
        [rng.choice(train_ix[e["l"][train_ix] == k], steps * B // 2) for k in [0, 1]], 1
    ).reshape(steps, B)
    ctr = e["p"][ids].astype(int)
    xyz = np.clip(ctr - S // 2 + rng.integers(-10, 11, ctr.shape), 0, 128 - S)

    base = e["idx"][ids].astype(np.int64) * 128**3 + xyz @ np.array([16384, 128, 1])
    base = torch.tensor(base, dtype=torch.int32, device="cuda")
    v = torch.arange(S, device="cuda", dtype=torch.int32)
    ijk = v[:, None, None] * 16384 + v[None, :, None] * 128 + v[None, None, :]
    t = time.time()
    for j in range(steps):
        ind = base[j, :, None, None, None] + ijk
        tiles = ct.view(-1)[ind]
        mask = target.view(-1)[ind]
        if rng.random() < 0.5:
            tiles, mask = tiles.transpose(1, 3), mask.transpose(1, 3)
        axes = [k for k in (1, 3) if rng.random() < 0.5]
        if axes:
            tiles, mask = tiles.flip(axes), mask.flip(axes)
        optim.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = net(norm(tiles.contiguous())[:, None]).float()
        a = mask == 2
        b = mask == 1

        def mean(val, m):
            return (val * m).sum() / m.sum(dtype=torch.float32).clamp_min(1)

        neg = F.softplus(logits)
        loss = mean(F.softplus(-logits), a) + mean(neg, b)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
        optim.step()
        sch.step()
        if (j + 1) % 120 == 0:
            print(
                name,
                j + 1,
                round(loss.item(), 4),
                round(time.time() - t, 2),
                flush=True,
            )
    torch.save(net.state_dict(), name + ".pt")
    predict(net, testct, ev, test, name)
    print("done", name, round(time.time() - t, 2), flush=True)

    scores = np.load(name + ".npy")[:, 3:8].mean(1)
    y = ev["l"]
    out = {}
    for half in [-1, 0, 1]:
        ok = ev["side"] == half if half >= 0 else np.ones_like(y, bool)
        yy, ss = y[ok], scores[ok]
        th = np.quantile(ss[yy == 1], 0.2, method="lower")
        out[str(half)] = [
            float(average_precision_score(yy, ss)),
            float(roc_auc_score(yy, ss)),
            float(np.mean(ss[yy == 0] >= th)),
        ]
    print("AP, AUC, FPR80", out, flush=True)
    Path(name + ".json").write_text(json.dumps(out))


if __name__ == "__main__":
    Path("bench").mkdir(exist_ok=True)
    ct, targets, e, testct, ev = inputs(sys.argv[1])
    for seed in (17, 43, 89):
        for method in [0, 1]:
            train(ct, targets[method], e, testct, ev, seed, method)
