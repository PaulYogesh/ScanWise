"""Score frozen outer predictions; derive low-view-only uncertainty features."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
DATA = BASE / "starter/data/processed"
RESULT = ROOT / "results"
sys.path.insert(0, str(ROOT))
from train_unet import ResNetUNet, normalize, down2  # noqa: E402

SPECS = ("AsCast", "Q980_0h_WC", "Q980_9h_AC")
VIEWS = ("bse_low", "bse_high")


def loadcsv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def writecsv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def up2(a):
    t = torch.from_numpy(a.astype(np.float32))[None, None]
    return F.interpolate(t, size=(1024, 1024), mode="bilinear", align_corners=False)[0, 0].numpy()


def metrics(prob, truth, hard=None):
    p = up2(prob)
    if hard is None:
        hard = p >= .5
    tf = float(truth.mean())
    hfrac = float(hard.mean())
    soft = float(p.mean())
    inter = np.count_nonzero(hard & truth)
    union = np.count_nonzero(hard | truth)
    iou = inter / union if union else 1.
    blocks_h = hard.reshape(4, 256, 4, 256).mean((1, 3))
    blocks_p = p.reshape(4, 256, 4, 256).mean((1, 3))
    blocks_t = truth.reshape(4, 256, 4, 256).mean((1, 3))
    return {"hard": (hfrac, 100 * (hfrac - tf), 100 * np.mean(abs(blocks_h - blocks_t))),
            "soft": (soft, 100 * (soft - tf), 100 * np.mean(abs(blocks_p - blocks_t))),
            "iou": float(iou)}


def filepath(tag, roi, view):
    return RESULT / "models" / tag / "prob" / f"{roi}__{view}.npy"


def intensity_features(roi):
    a = normalize(np.load(DATA / "images" / f"{roi}__bse_low.npy", allow_pickle=False))
    return np.array([a.mean(), a.std(), (a - gaussian_filter(a, 1)).std()], dtype=float)


def tta_sd(model, roi):
    a = normalize(np.load(DATA / "images" / f"{roi}__bse_low.npy", allow_pickle=False))
    x = down2(a)
    x = torch.from_numpy(np.repeat(x[None, None], 3, axis=1)).to("cuda:0")
    fracs = []
    with torch.inference_mode():
        for k in range(8):
            t = torch.rot90(x, k % 4, dims=(-2, -1))
            if k >= 4:
                t = torch.flip(t, (-1,))
            p = torch.sigmoid(model(t))
            if k >= 4:
                p = torch.flip(p, (-1,))
            p = torch.rot90(p, -(k % 4), dims=(-2, -1))
            fracs.append(float((p >= .5).float().mean().cpu()) * 100)
    return float(np.std(fracs))


def main():
    regions = json.loads((DATA / "index.json").read_text())["regions"]
    assert len(regions) == 12
    rf_rows = loadcsv(BASE / "adaptive_acquisition/results/records_outer.csv")
    rf = {(r["roi"], r["view"]): float(r["f_rf"]) for r in rf_rows if r["view"] in VIEWS}
    official = loadcsv(BASE / "starter/results/public_fitted/roi_results.csv")
    gate = {r["roi"]: float(r["low_risk_score_pp"]) for r in official if r["policy"] == "always_low"}
    assert len(rf) == 24 and len(gate) == 12
    # Training-domain image features only; labels and high views are not loaded here.
    domain = {r["roi"]: intensity_features(r["roi"]) for r in regions}
    measurements, signals = [], []
    for spec in SPECS:
        group = [r for r in regions if r["specimen"] == spec]
        train = [r for r in regions if r["specimen"] != spec]
        matrix = np.stack([domain[r["roi"]] for r in train])
        center = matrix.mean(0)
        scale = np.maximum(matrix.std(0), 1e-6)
        checkpoint = torch.load(RESULT / "models" / f"outer_{spec}_micronet_s11" / "model.pt",
                                map_location="cpu", weights_only=True)
        assert checkpoint["predict"] == [spec] and spec not in checkpoint["train"]
        model = ResNetUNet().to("cuda:0")
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        for r in group:
            roi = r["roi"]
            low_maps = [np.load(filepath(f"outer_{spec}_micronet_s{seed}", roi, "bse_low"),
                                allow_pickle=False).astype(np.float32) for seed in (11, 23, 37)]
            ens = np.mean(low_maps, axis=0)
            pc = np.clip(ens, 1e-6, 1 - 1e-6)
            ens_hard = float((up2(ens) >= .5).mean())
            feat = domain[roi]
            signals.append({"roi": roi, "specimen": spec,
                            "ensemble_frac_sd_pp": 100 * float(np.std([(up2(q) >= .5).mean() for q in low_maps])),
                            "pixel_prob_variance": float(np.var(np.stack(low_maps), axis=0).mean()),
                            "tta_sd_pp": tta_sd(model, roi),
                            "entropy": float(np.mean(-(pc * np.log2(pc) + (1 - pc) * np.log2(1 - pc)))),
                            "rf_disagreement_pp": 100 * abs(ens_hard - rf[roi, "bse_low"]),
                            "domain_distance": float(np.linalg.norm((feat - center) / scale)),
                            "contrast": float(feat[1]), "noise": float(feat[2]),
                            "official_gate_score_pp": gate[roi]})
            truth = np.load(DATA / "labels" / f"{roi}.npy", allow_pickle=False).astype(bool)
            assert truth.shape == (1024, 1024)
            for view in VIEWS:
                arrays = {
                    "resnet_random_s11": np.load(filepath(f"outer_{spec}_random_s11", roi, view),
                                                   allow_pickle=False).astype(np.float32),
                    **{f"resnet_micronet_s{seed}": np.load(filepath(f"outer_{spec}_micronet_s{seed}", roi, view),
                                                            allow_pickle=False).astype(np.float32) for seed in (11, 23, 37)}
                }
                arrays["resnet_micronet_ensemble"] = np.mean([arrays[f"resnet_micronet_s{seed}"]
                                                               for seed in (11, 23, 37)], axis=0)
                for name, prob in arrays.items():
                    result = metrics(prob, truth)
                    for kind in ("hard", "soft"):
                        frac, signed, block = result[kind]
                        measurements.append({"roi": roi, "specimen": spec, "view": view,
                                             "model": name, "fraction_kind": kind,
                                             "prediction_fraction": frac, "reference_fraction": float(truth.mean()),
                                             "signed_pp": signed, "abs_pp": abs(signed),
                                             "block_mae_pp": block,
                                             "iou": result["iou"] if kind == "hard" else ""})
                # Previously frozen compact model: exact saved full-size hard mask.
                old = BASE / "adaptive_acquisition/results/unet" / f"outer_{spec}"
                packed = np.load(old / "mask" / f"{roi}__{view}.npy", allow_pickle=False)
                old_hard = np.unpackbits(packed)[:1024 * 1024].reshape(1024, 1024).astype(bool)
                old_prob = np.load(old / "prob" / f"{roi}__{view}.npy", allow_pickle=False).astype(np.float32) / 255
                result = metrics(old_prob, truth, hard=old_hard)
                frac, signed, block = result["hard"]
                measurements.append({"roi": roi, "specimen": spec, "view": view,
                                     "model": "compact_prior", "fraction_kind": "hard",
                                     "prediction_fraction": frac, "reference_fraction": float(truth.mean()),
                                     "signed_pp": signed, "abs_pp": abs(signed),
                                     "block_mae_pp": block, "iou": result["iou"]})
    assert len(measurements) == 24 * (5 * 2 + 1) and len(signals) == 12
    writecsv(RESULT / "measurement_per_roi.csv", measurements)
    writecsv(RESULT / "low_view_signals.csv", signals)
    summary = []
    for model in sorted({r["model"] for r in measurements}):
        for view in VIEWS:
            for kind in ("hard", "soft"):
                sub = [r for r in measurements if (r["model"], r["view"], r["fraction_kind"]) == (model, view, kind)]
                if not sub:
                    continue
                assert len(sub) == 12
                summary.append({"model": model, "view": view, "fraction_kind": kind,
                                "macro_mae_pp": float(np.mean([r["abs_pp"] for r in sub])),
                                "macro_block_mae_pp": float(np.mean([r["block_mae_pp"] for r in sub])),
                                "macro_signed_pp": float(np.mean([r["signed_pp"] for r in sub])),
                                "macro_iou": float(np.mean([r["iou"] for r in sub])) if kind == "hard" else ""})
    writecsv(RESULT / "measurement_summary.csv", summary)
    print("saved", len(measurements), "measurement rows and", len(signals), "low-view signal rows")


if __name__ == "__main__":
    main()
