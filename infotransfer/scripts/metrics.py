"""Evaluation of saved predicted masks (protocol §4). Run after stage3_run.py calls.

Outputs (results/stage3/):
  blocks.csv         one row per config × ROI × view × block with raw pixel counts (auditable)
  image_metrics.csv  per config × ROI × view: block MAE, pooled error, IoU, Dice, balanced accuracy, anatomy
Training-mean (no-image) controls are added as configs 'within_g32_trainmean' and 'loso_trainmean'.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa
from estimators import BLOCK, NB, train_pixel_mask, fold_of_blocks

S3 = RES / "stage3"
REG = {r["roi"]: r for r in regions()}
ROIS = sorted(REG)
SPEC = {r: REG[r]["specimen"] for r in ROIS}
OTHER = [c for c in CLASS_NAMES if c != TARGET]


def bsum(m):
    """Sum a 1024x1024 boolean array over the 4x4 block grid -> (16,) in row-major block order."""
    return m.reshape(NB, BLOCK, NB, BLOCK).sum(axis=(1, 3)).ravel().astype(np.int64)


_cache = {}
def ref(roi):
    if roi not in _cache:
        lab = label(roi)
        cm = crop_class_map(REG[roi])
        assert np.array_equal(cm == CLASS_NAMES.index(TARGET), lab)
        din = ndi.distance_transform_edt(lab); dout = ndi.distance_transform_edt(~lab)
        dist = np.where(lab, din, dout)  # 1 = pixel adjacent to the boundary
        _cache[roi] = dict(lab=lab, cm=cm, b3=dist <= 3, keep3=dist > 3, keep8=dist > 8,
                           cls={c: cm == CLASS_NAMES.index(c) for c in OTHER})
    return _cache[roi]


def parse(config):
    d = dict(config=config)
    fusion = ""
    if "_fuse-" in config:                      # view names contain underscores: split fusion off first
        config, fusion = config.split("_fuse-")
    parts = config.split("_")
    d["setting"] = "within" if parts[0] == "within" else "loso"
    d["guard"] = int(parts[1][1:]) if d["setting"] == "within" else -1
    rest = parts[2:] if d["setting"] == "within" else parts[1:]
    d["est"] = rest[0]
    d["control"] = rest[1] if len(rest) > 1 else "none"
    d["fusion"] = fusion
    return d


BI, BJ = np.divmod(np.arange(NB * NB), NB)
frames = []
for cdir in sorted((S3 / "masks").iterdir()):
    info = parse(cdir.name)
    for f in sorted(cdir.glob("*.npy")):
        roi, vt = f.stem.split("__")
        R = ref(roi)
        L = R["lab"]
        P = np.unpackbits(np.load(f))[:1024 * 1024].reshape(1024, 1024).astype(bool)
        fp = P & ~L; fn = ~P & L
        d = dict(bi=BI, bj=BJ, n=np.full(16, BLOCK * BLOCK), ref_pos=bsum(L), pred_pos=bsum(P), tp=bsum(P & L),
                 fp=bsum(fp), fn=bsum(fn), fp_band3=bsum(fp & R["b3"]), fn_band3=bsum(fn & R["b3"]),
                 n_ex3=bsum(R["keep3"]), ref_ex3=bsum(L & R["keep3"]), pred_ex3=bsum(P & R["keep3"]),
                 n_ex8=bsum(R["keep8"]), ref_ex8=bsum(L & R["keep8"]), pred_ex8=bsum(P & R["keep8"]))
        for c in OTHER:
            d[f"fp_{c}"] = bsum(fp & R["cls"][c])
        df = pd.DataFrame(d)
        for k, v in dict(info, roi=roi, specimen=SPEC[roi], view=vt).items():
            df[k] = v
        frames.append(df)

# -------- no-image training-mean controls (block predictions as fractions, no masks)
fob = fold_of_blocks().ravel()
for roi in ROIS:
    L = ref(roi)["lab"]
    loso_mean = np.mean([label(r).mean() for r in ROIS if SPEC[r] != SPEC[roi]])
    within_mean = np.array([L[train_pixel_mask(k, 32)].mean() for k in range(4)])
    for cfg, fpred in (("within_g32_trainmean", within_mean[fob]), ("loso_trainmean", np.full(16, loso_mean))):
        df = pd.DataFrame(dict(bi=BI, bj=BJ, n=np.full(16, BLOCK * BLOCK), ref_pos=bsum(L), pred_frac_override=fpred))
        for k, v in dict(parse(cfg), roi=roi, specimen=SPEC[roi], view="none").items():
            df[k] = v
        frames.append(df)

blocks = pd.concat(frames, ignore_index=True)
lead = ["config", "setting", "guard", "est", "control", "fusion", "roi", "specimen", "view", "bi", "bj"]
blocks = blocks[lead + [c for c in blocks.columns if c not in lead]]
blocks.to_csv(S3 / "blocks.csv", index=False)

# -------- image-level metrics (vectorised)
b = blocks.copy()
b["f_ref"] = b.ref_pos / b.n
b["f_pred"] = b.pred_frac_override.where(b.pred_frac_override.notna(), b.pred_pos / b.n)
b["err_pp"] = 100 * (b.f_pred - b.f_ref)
b["abs_err_pp"] = b.err_pp.abs()
for k in (3, 8):
    b[f"abs_err_ex{k}_pp"] = (100 * (b[f"pred_ex{k}"] / b[f"n_ex{k}"] - b[f"ref_ex{k}"] / b[f"n_ex{k}"])).abs()
b["pred_px"] = b.f_pred * b.n
keys = ["config", "setting", "guard", "est", "control", "fusion", "roi", "specimen", "view"]
g = b.groupby(keys, dropna=False)
img = g.agg(block_mae_pp=("abs_err_pp", "mean"), block_signed_mean_pp=("err_pp", "mean"),
            block_mae_ex3_pp=("abs_err_ex3_pp", "mean"), block_mae_ex8_pp=("abs_err_ex8_pp", "mean"),
            n=("n", "sum"), ref_pos=("ref_pos", "sum"), pred_px=("pred_px", "sum"),
            tp=("tp", "sum"), fp=("fp", "sum"), fn=("fn", "sum"),
            fp_band3=("fp_band3", "sum"), fn_band3=("fn_band3", "sum"),
            **{f"fp_{c}": (f"fp_{c}", "sum") for c in OTHER}).reset_index()
img["f_ref"] = img.ref_pos / img.n
img["f_pred"] = img.pred_px / img.n
img["pooled_signed_err_pp"] = 100 * (img.f_pred - img.f_ref)
img["pooled_abs_err_pp"] = img.pooled_signed_err_pp.abs()
mask_based = img.est != "trainmean"
img["iou"] = np.where(mask_based, img.tp / (img.tp + img.fp + img.fn), np.nan)
img["dice"] = np.where(mask_based, 2 * img.tp / (2 * img.tp + img.fp + img.fn), np.nan)
img["bal_acc"] = np.where(mask_based, 0.5 * img.tp / img.ref_pos + 0.5 * (img.n - img.ref_pos - img.fp) / (img.n - img.ref_pos), np.nan)
img["fp_pp"] = np.where(mask_based, 100 * img.fp / img.n, np.nan)
img["fn_pp"] = np.where(mask_based, 100 * img.fn / img.n, np.nan)
img["fp_frac_band3"] = np.where(mask_based & (img.fp > 0), img.fp_band3 / img.fp.replace(0, np.nan), np.nan)
img["fn_frac_band3"] = np.where(mask_based & (img.fn > 0), img.fn_band3 / img.fn.replace(0, np.nan), np.nan)
for c in OTHER:
    img[f"fp_pp_{c}"] = np.where(mask_based, 100 * img[f"fp_{c}"] / img.n, np.nan)
img.loc[~mask_based, ["block_mae_ex3_pp", "block_mae_ex8_pp"]] = np.nan
img["kind"] = img.roi.str.split("_").str[-2]
img["etchant"] = img.roi.str.split("_").str[-1]
img.to_csv(S3 / "image_metrics.csv", index=False)
print(len(blocks), "block rows;", len(img), "image rows")
