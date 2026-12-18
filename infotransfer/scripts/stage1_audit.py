"""Stage 1 — data and reference audit (no model fitting, no held-out evaluation).

Outputs (results/stage1/):
  reference_fractions.csv   target fraction per ROI: processed label, recomputed from raw RGB mask (crop and full frame)
  class_distribution.csv    7-class pixel fractions per ROI (crop and full frame)
  acquisition_metadata.csv  physical metadata for all 48 images joined to ROI/view
  confound_table.csv        etchant x dwell x specimen x scale x detector cross-tabulation
  mask_image_alignment.csv  per-view offset maximising image-gradient along mask boundary (registration diagnostic)
  overlap_tests.csv         template-matching tests: Detail inside Overview, and Nital vs Vilella fields
  representativity.csv      sub-block variability of the target fraction within each full frame
"""
import sys
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.signal import fftconvolve

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import *  # noqa

OUT = RES / "stage1"
OUT.mkdir(parents=True, exist_ok=True)
REG = regions()
meta = pd.read_excel(RAW / "Metadata_All_Samples.xlsx")
sel = pd.read_csv(DATA / "selection.csv")

# ---------------------------------------------------------------- reference fractions + class distributions
rows, crows = [], []
full_maps = {}
for r in REG:
    roi = r["roi"]
    lab = label(roi)
    fids = [v["file_id"] for v in r["views"].values()]
    maps = [raw_class_map(f) for f in fids]
    identical = all(np.array_equal(maps[0], m) for m in maps[1:])
    full = maps[0]
    full_maps[roi] = full
    t, l, h, w = r["crop_yxhw"]
    crop = full[t:t + h, l:l + w]
    tk = CLASS_NAMES.index(TARGET)
    rows.append(dict(
        roi=roi, specimen=r["specimen"], kind=roi.split("_")[-2], etchant=roi.split("_")[-1],
        frame_h=full.shape[0], frame_w=full.shape[1], crop_top=t, crop_left=l, crop_px=h * w,
        f_processed_label=float(lab.mean()), f_raw_crop=float((crop == tk).mean()),
        f_raw_fullframe=float((full == tk).mean()), unknown_px_full=int((full < 0).sum()),
        masks_identical_across_4_views=identical,
        processed_equals_raw=bool(np.array_equal(lab, crop == tk)),
    ))
    for scope, m in (("crop", crop), ("fullframe", full)):
        d = dict(roi=roi, scope=scope, n_px=int(m.size))
        for k, n in enumerate(CLASS_NAMES):
            d[n] = float((m == k).mean())
        d["unknown"] = float((m < 0).mean())
        crows.append(d)
ref = pd.DataFrame(rows)
ref.to_csv(OUT / "reference_fractions.csv", index=False)
pd.DataFrame(crows).to_csv(OUT / "class_distribution.csv", index=False)

# ---------------------------------------------------------------- metadata + confounds
md = sel.merge(meta, left_on="file_id", right_on="File Name", how="left")
md["kind"] = md.roi.str.split("_").str[-2]
md["etchant"] = md.roi.str.split("_").str[-1]
cols = ["file_id", "roi", "specimen", "view", "Detector", "Voltage", "Magnification", "Etching", "Kind",
        "Pixel Size", "Beam Current", "Dwell Time", "Dwell Time cat", "Chamber Pressure", "Working Distance"]
md[cols].to_csv(OUT / "acquisition_metadata.csv", index=False)
conf = md.groupby(["etchant", "kind", "Detector", "Dwell Time cat"]).agg(
    n=("file_id", "size"), dwell_us=("Dwell Time", lambda x: sorted(set(np.round(x * 1e6, 3)))),
    magnification=("Magnification", lambda x: sorted(set(x))),
    pixel_nm=("Pixel Size", lambda x: sorted(set(np.round(x * 1e9, 2)))),
    wd_mm=("Working Distance", lambda x: sorted(set(np.round(x * 1e3, 2)))),
    beam_nA=("Beam Current", lambda x: sorted(set(np.round(x * 1e9, 3))))).reset_index()
conf.to_csv(OUT / "confound_table.csv", index=False)

# ---------------------------------------------------------------- mask/image boundary alignment per view
def boundary_offset(img, lab, rng=8):
    g = ndi.gaussian_gradient_magnitude(normalize(img), 1.5)
    edge = lab ^ ndi.binary_erosion(lab)
    ys, xs = np.nonzero(edge[rng:-rng, rng:-rng])
    ys += rng; xs += rng
    best, scores = None, {}
    for dy in range(-rng, rng + 1):
        for dx in range(-rng, rng + 1):
            s = float(g[ys + dy, xs + dx].mean())
            scores[(dy, dx)] = s
    (by, bx), bs = max(scores.items(), key=lambda kv: kv[1])
    s0 = scores[(0, 0)]
    allv = np.array(list(scores.values()))
    return by, bx, bs, s0, float(allv.mean()), float(allv.std())

arows = []
for r in REG:
    lab = label(r["roi"])
    for v in VIEWS:
        by, bx, bs, s0, mu, sd = boundary_offset(image(r["roi"], v), lab)
        arows.append(dict(roi=r["roi"], view=v, best_dy=by, best_dx=bx, peak_score=bs, score_at_0=s0,
                          peak_z=(bs - mu) / sd if sd > 0 else np.nan, zero_z=(s0 - mu) / sd if sd > 0 else np.nan))
pd.DataFrame(arows).to_csv(OUT / "mask_image_alignment.csv", index=False)

# ---------------------------------------------------------------- overlap tests via normalised cross-correlation of carbide masks
def ncc_max(big, tmpl):
    """Max zero-mean NCC of template over all fully-contained positions."""
    big = big.astype(np.float32); tmpl = tmpl.astype(np.float32)
    th, tw = tmpl.shape
    t0 = tmpl - tmpl.mean(); tn = np.sqrt((t0 ** 2).sum())
    if tn == 0:
        return np.nan, (0, 0)
    num = fftconvolve(big, t0[::-1, ::-1], mode="valid")
    ones = np.ones_like(tmpl)
    s1 = fftconvolve(big, ones, mode="valid"); s2 = fftconvolve(big ** 2, ones, mode="valid")
    var = np.maximum(s2 - s1 ** 2 / tmpl.size, 1e-6)
    ncc = num / (np.sqrt(var) * tn)
    i = np.unravel_index(np.nanargmax(ncc), ncc.shape)
    return float(ncc[i]), i

def zoom_to(m, scale):
    return ndi.zoom(m.astype(np.float32), scale, order=1)

px = md.drop_duplicates("roi").set_index("roi")["Pixel Size"]
DS = 4  # work on overview frames downsampled 4x for speed
orows = []
tk = CLASS_NAMES.index(TARGET)
for spec in sorted(ref.specimen.unique()):
    for et in ("Nital", "Vilella"):
        det = f"{spec}_Detail_{et}"
        nominal = px[det] / px[f"{spec}_Overview_{et}"]
        dmask = (full_maps[det] == tk)
        for ov_spec in sorted(ref.specimen.unique()):
            for ov_et in ("Nital", "Vilella"):
                ov = f"{ov_spec}_Overview_{ov_et}"
                big = zoom_to(full_maps[ov] == tk, 1 / DS)
                best = (-1, None, None)
                for sf in (0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15):
                    t = zoom_to(dmask, nominal * sf / DS)
                    if t.shape[0] >= big.shape[0] or t.shape[1] >= big.shape[1]:
                        continue
                    v, pos = ncc_max(big, t)
                    if v > best[0]:
                        best = (v, sf, pos)
                orows.append(dict(test="detail_in_overview", template=det, search=ov,
                                  matched=(ov_spec == spec and ov_et == et), same_specimen=(ov_spec == spec),
                                  nominal_scale=nominal, best_scale_factor=best[1], max_ncc=best[0],
                                  pos_y_full=None if best[2] is None else best[2][0] * DS,
                                  pos_x_full=None if best[2] is None else best[2][1] * DS))
# Nital vs Vilella overview: is the same field imaged after re-etching? template = central half of one overview
for a in ref.roi[ref.kind == "Overview"]:
    ma = full_maps[a] == tk
    H, W = ma.shape
    tmpl = zoom_to(ma[H // 4: 3 * H // 4, W // 4: 3 * W // 4], 1 / DS)
    for b in ref.roi[ref.kind == "Overview"]:
        if a == b:
            continue
        best = (-1, None)
        for sf in (0.9, 1.0, 1.1):
            t = zoom_to(ma[H // 4: 3 * H // 4, W // 4: 3 * W // 4], sf / DS)
            big = zoom_to(full_maps[b] == tk, 1 / DS)
            if t.shape[0] >= big.shape[0] or t.shape[1] >= big.shape[1]:
                continue
            v, pos = ncc_max(big, t)
            if v > best[0]:
                best = (v, sf)
        orows.append(dict(test="overview_vs_overview", template=a, search=b,
                          matched=(a.split("_Overview")[0] == b.split("_Overview")[0]),
                          same_specimen=(a.split("_Overview")[0] == b.split("_Overview")[0]),
                          nominal_scale=1.0, best_scale_factor=best[1], max_ncc=best[0]))
pd.DataFrame(orows).to_csv(OUT / "overlap_tests.csv", index=False)

# ---------------------------------------------------------------- representativity: target fraction in 1024 windows across the full frame
rrows = []
for r in REG:
    m = full_maps[r["roi"]] == tk
    H, W = m.shape
    vals = []
    for y in range(0, H - 1024 + 1, 128):
        for x in range(0, W - 1024 + 1, 128):
            vals.append(m[y:y + 1024, x:x + 1024].mean())
    vals = np.array(vals)
    rrows.append(dict(roi=r["roi"], n_windows=len(vals), f_window_mean=vals.mean(), f_window_sd=vals.std(),
                      f_window_min=vals.min(), f_window_max=vals.max(),
                      f_crop=ref.set_index("roi").loc[r["roi"], "f_raw_crop"]))
pd.DataFrame(rrows).to_csv(OUT / "representativity.csv", index=False)
print(ref[["roi", "f_processed_label", "f_raw_crop", "f_raw_fullframe", "masks_identical_across_4_views", "processed_equals_raw"]].to_string())
print(conf.to_string())
print(pd.DataFrame(rrows).round(3).to_string())
