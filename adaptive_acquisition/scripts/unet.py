"""Compact U-Net for eutectic-carbide segmentation (protocol §2). Fixed config, fixed budget, no tuning.

python3 unet.py --train AsCast Q980_0h_WC --predict Q980_9h_AC --tag outer_Q980_9h_AC
Writes results/unet/<tag>/: model.pt, prob/<roi>__<view>.npy (uint8 512²), mask/<roi>__<view>.npy (packbits 1024²),
preds.csv (fraction, TTA fractions, entropy). Labels are read ONLY for --train specimens.
"""
import argparse, time, json
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
from aa_common import *

p = argparse.ArgumentParser()
p.add_argument("--train", nargs="+", required=True)
p.add_argument("--predict", nargs="+", required=True)
p.add_argument("--tag", required=True)
p.add_argument("--iters", type=int, default=500)
a = p.parse_args()
assert not set(a.train) & set(a.predict), "held-out specimen in training set"
torch.set_num_threads(4); torch.manual_seed(0); rng = np.random.default_rng(0)
OUT = RES / "unet" / a.tag; (OUT / "prob").mkdir(parents=True, exist_ok=True); (OUT / "mask").mkdir(exist_ok=True)
REG = regions()


def down2(x):
    return x.reshape(512, 2, 512, 2).mean(axis=(1, 3)).astype(np.float32)


def meta(view):
    return float(view.startswith("se")), float(view.endswith("high"))


def cb(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(s, c=16):
        super().__init__()
        s.e1, s.e2, s.e3, s.b = cb(3, c), cb(c, 2 * c), cb(2 * c, 4 * c), cb(4 * c, 8 * c)
        s.u3, s.d3 = nn.ConvTranspose2d(8 * c, 4 * c, 2, 2), cb(8 * c, 4 * c)
        s.u2, s.d2 = nn.ConvTranspose2d(4 * c, 2 * c, 2, 2), cb(4 * c, 2 * c)
        s.u1, s.d1 = nn.ConvTranspose2d(2 * c, c, 2, 2), cb(2 * c, c)
        s.o, s.p = nn.Conv2d(c, 1, 1), nn.MaxPool2d(2)

    def forward(s, x):
        a = s.e1(x); b = s.e2(s.p(a)); c = s.e3(s.p(b)); d = s.b(s.p(c))
        c = s.d3(torch.cat([s.u3(d), c], 1)); b = s.d2(torch.cat([s.u2(c), b], 1))
        return s.o(s.d1(torch.cat([s.u1(b), a], 1)))


def dihedral(x, k):  # x (...,H,W) numpy or torch
    if isinstance(x, np.ndarray):
        y = np.rot90(x, k % 4, axes=(-2, -1));  return np.flip(y, -1) if k >= 4 else y
    y = torch.rot90(x, k % 4, dims=(-2, -1));  return torch.flip(y, (-1,)) if k >= 4 else y


def inv_dihedral(x, k):
    y = torch.flip(x, (-1,)) if k >= 4 else x
    return torch.rot90(y, -(k % 4), dims=(-2, -1))


# ---------------- training data (training specimens only)
train_items = []
for r in REG:
    if r["specimen"] in a.train:
        y = down2(label(r["roi"]).astype(np.float32))
        for v in VIEWS:
            train_items.append((down2(normalize(image(r["roi"], v))), y, meta(v)))
print(f"{a.tag}: {len(train_items)} training images from {a.train}", flush=True)


def augment(x):
    g = rng.uniform(0.7, 1.4); x = np.power(np.clip(x, 0, 1), g)
    m = x.mean(); x = (x - m) * rng.uniform(0.75, 1.25) + m + rng.uniform(-0.1, 0.1)
    x = x + rng.normal(0, rng.uniform(0, 0.05), x.shape)
    return np.clip(x, 0, 1).astype(np.float32)


def batch(bs=8, P=256):
    X, Y = [], []
    for _ in range(bs):
        im, y, (se, hi) = train_items[rng.integers(len(train_items))]
        i, j = rng.integers(0, 512 - P + 1, 2)
        k = int(rng.integers(8))
        xi = augment(dihedral(im[i:i + P, j:j + P], k).copy()); yi = dihedral(y[i:i + P, j:j + P], k).copy()
        X.append(np.stack([xi, np.full_like(xi, se), np.full_like(xi, hi)])); Y.append(yi[None])
    return torch.from_numpy(np.stack(X)), torch.from_numpy(np.stack(Y))


model = UNet(); opt = torch.optim.Adam(model.parameters(), 1e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters)
t0 = time.time(); log = []
model.train()
for it in range(a.iters):
    x, y = batch()
    z = model(x); pz = torch.sigmoid(z)
    dice = 1 - (2 * (pz * y).sum() + 1) / (pz.sum() + y.sum() + 1)
    loss = Fn.binary_cross_entropy_with_logits(z, y) + dice
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if it % 50 == 0 or it == a.iters - 1:
        log.append(dict(it=it, loss=float(loss), t=time.time() - t0)); print(log[-1], flush=True)
torch.save(model.state_dict(), OUT / "model.pt")
train_s = time.time() - t0

# ---------------- inference (images + metadata only; no labels)
model.eval()


@torch.no_grad()
def prob(x512, se, hi, k=0, gamma=1.0):
    xi = np.power(x512, gamma).astype(np.float32)
    t = torch.from_numpy(np.stack([xi, np.full_like(xi, se), np.full_like(xi, hi)]))[None]
    t = dihedral(t, k)
    return inv_dihedral(torch.sigmoid(model(t)), k)[0, 0]


rows = []
for r in REG:
    if r["specimen"] not in a.predict:
        continue
    for v in VIEWS:
        x = down2(normalize(image(r["roi"], v))); se, hi = meta(v)
        p512 = prob(x, se, hi)
        p1024 = Fn.interpolate(p512[None, None], size=(1024, 1024), mode="bilinear", align_corners=False)[0, 0].numpy()
        m = p1024 >= 0.5
        tta = []
        for g in (1.0, 0.8, 1.25):
            for k in range(8):
                q = Fn.interpolate(prob(x, se, hi, k, g)[None, None], size=(1024, 1024), mode="bilinear",
                                   align_corners=False)[0, 0].numpy()
                tta.append(float((q >= 0.5).mean()))
        pc = np.clip(p1024, 1e-6, 1 - 1e-6)
        ent = float(np.mean(-(pc * np.log2(pc) + (1 - pc) * np.log2(1 - pc))))
        np.save(OUT / "prob" / f"{r['roi']}__{v}.npy", np.round(p512.numpy() * 255).astype(np.uint8))
        np.save(OUT / "mask" / f"{r['roi']}__{v}.npy", np.packbits(m.ravel()))
        rows.append(dict(tag=a.tag, roi=r["roi"], specimen=r["specimen"], view=v, f_unet=float(m.mean()),
                         ent=ent, tta_sd_pp=100 * float(np.std(tta)), tta_mean=float(np.mean(tta))))
pd.DataFrame(rows).to_csv(OUT / "preds.csv", index=False)
save_json(dict(train=a.train, predict=a.predict, iters=a.iters, train_seconds=train_s,
               total_seconds=time.time() - t0, log=log, n_params=sum(q.numel() for q in model.parameters())),
          OUT / "run.json")
print(f"done {a.tag} train {train_s:.0f}s total {time.time()-t0:.0f}s", flush=True)
