"""CUDA-only ResNet34 U-Net training; labels loaded exclusively for --train specimens."""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet34


ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "starter/data/processed"
WEIGHTS = ROOT / "weights/resnet34_micronet_weights.pth"
VIEWS = ("bse_low", "bse_high")


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(True),
                                 nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(True))

    def forward(self, x):
        return self.net(x)


class ResNetUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = resnet34(weights=None)
        self.d4 = ConvBlock(512 + 256, 256)
        self.d3 = ConvBlock(256 + 128, 128)
        self.d2 = ConvBlock(128 + 64, 64)
        self.d1 = ConvBlock(64 + 64, 64)
        self.d0 = ConvBlock(64 + 3, 32)
        self.head = nn.Conv2d(32, 1, 1)

    @staticmethod
    def up(x, skip, block):
        return block(torch.cat([F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False), skip], 1))

    def forward(self, x):
        e = self.encoder
        a = e.relu(e.bn1(e.conv1(x)))
        b = e.layer1(e.maxpool(a))
        c = e.layer2(b)
        d = e.layer3(c)
        z = e.layer4(d)
        z = self.up(z, d, self.d4)
        z = self.up(z, c, self.d3)
        z = self.up(z, b, self.d2)
        z = self.up(z, a, self.d1)
        z = self.up(z, x, self.d0)
        return self.head(z)


def index():
    return json.loads((DATA / "index.json").read_text())["regions"]


def normalize(a):
    a = a.astype(np.float32)
    lo, hi = np.percentile(a, [1, 99])
    return np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)


def down2(a):
    return a.reshape(512, 2, 512, 2).mean(axis=(1, 3)).astype(np.float32)


def image(roi, view):
    assert view in VIEWS
    return np.load(DATA / "images" / f"{roi}__{view}.npy", allow_pickle=False)


def label(roi):
    return np.load(DATA / "labels" / f"{roi}.npy", allow_pickle=False)


def augment(x, rng):
    x = np.power(np.clip(x, 0, 1), rng.uniform(.7, 1.4))
    m = x.mean()
    x = (x - m) * rng.uniform(.75, 1.25) + m + rng.uniform(-.1, .1)
    x = x + rng.normal(0, rng.uniform(0, .05), x.shape)
    return np.clip(x, 0, 1).astype(np.float32)


def dihedral(a, k):
    a = np.rot90(a, k % 4, axes=(-2, -1))
    if k >= 4:
        a = np.flip(a, -1)
    return a.copy()


def batch(items, rng, bs=4, side=256):
    xs, ys = [], []
    for _ in range(bs):
        x, y = items[int(rng.integers(len(items)))]
        i, j = rng.integers(0, 512 - side + 1, 2)
        k = int(rng.integers(8))
        xs.append(augment(dihedral(x[i:i + side, j:j + side], k), rng))
        ys.append(dihedral(y[i:i + side, j:j + side], k))
    x = np.stack(xs)[:, None]
    x = np.repeat(x, 3, axis=1)
    y = np.stack(ys)[:, None]
    return torch.from_numpy(x), torch.from_numpy(y)


def model_for(init):
    model = ResNetUNet()
    if init == "micronet":
        state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
        result = model.encoder.load_state_dict(state, strict=False)
        assert set(result.missing_keys) == {"fc.weight", "fc.bias"} and not result.unexpected_keys, result
    return model


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; CPU substitution prohibited")
    assert not set(args.train) & set(args.predict)
    assert len(args.train) in (1, 2) and len(args.predict) == 1
    regions = index()
    assert {r["specimen"] for r in regions} == {"AsCast", "Q980_0h_WC", "Q980_9h_AC"}
    assert all(s in {r["specimen"] for r in regions} for s in args.train + args.predict)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda:0")
    out = ROOT / "results/models" / args.tag
    (out / "prob").mkdir(parents=True, exist_ok=True)
    items = []
    for r in regions:
        if r["specimen"] in args.train:
            y = down2(label(r["roi"]).astype(np.float32))
            for view in VIEWS:
                items.append((down2(normalize(image(r["roi"], view))), y))
    assert len(items) == 8 * len(args.train)
    model = model_for(args.init).to(device)
    assert next(model.parameters()).device.type == "cuda"
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.iters)
    log = []
    t0 = time.time()
    model.train()
    for it in range(args.iters):
        x, y = batch(items, rng)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        assert x.device == y.device == device
        z = model(x)
        p = torch.sigmoid(z)
        dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
        loss = F.binary_cross_entropy_with_logits(z, y) + dice
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if it == 0 or (it + 1) % 50 == 0 or it == args.iters - 1:
            row = {"iteration": it + 1, "loss": float(loss.detach().cpu()), "seconds": time.time() - t0,
                   "peak_vram_mib": torch.cuda.max_memory_allocated() / 2**20}
            log.append(row)
            print(args.tag, row, flush=True)
    train_seconds = time.time() - t0
    torch.save({"state_dict": model.cpu().state_dict(), "init": args.init, "seed": args.seed,
                "train": args.train, "predict": args.predict, "iters": args.iters}, out / "model.pt")
    model.to(device).eval()
    rows = []
    with torch.inference_mode():
        for r in regions:
            if r["specimen"] not in args.predict:
                continue
            for view in VIEWS:
                x = down2(normalize(image(r["roi"], view)))
                xt = torch.from_numpy(np.repeat(x[None, None], 3, axis=1)).to(device)
                prob = torch.sigmoid(model(xt))[0, 0]
                assert prob.device == device
                q = prob.detach().cpu().numpy()
                np.save(out / "prob" / f"{r['roi']}__{view}.npy", q.astype(np.float16))
                pc = np.clip(q, 1e-6, 1 - 1e-6)
                rows.append({"roi": r["roi"], "specimen": r["specimen"], "view": view,
                             "hard_frac_512": float((q >= .5).mean()), "soft_frac_512": float(q.mean()),
                             "entropy": float(np.mean(-(pc * np.log2(pc) + (1 - pc) * np.log2(1 - pc))))})
    with (out / "predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "run.json").write_text(json.dumps({"tag": args.tag, "train": args.train, "predict": args.predict,
                                              "init": args.init, "seed": args.seed, "iters": args.iters,
                                              "device": str(device), "gpu": torch.cuda.get_device_name(0),
                                              "train_seconds": train_seconds,
                                              "total_seconds": time.time() - t0,
                                              "n_params": sum(p.numel() for p in model.parameters()),
                                              "log": log}, indent=2) + "\n")
    print("completed", args.tag, "seconds", round(time.time() - t0, 1), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", nargs="+", required=True)
    p.add_argument("--predict", nargs="+", required=True)
    p.add_argument("--init", choices=("random", "micronet"), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--tag", required=True)
    args = p.parse_args()
    run(args)


if __name__ == "__main__":
    main()
