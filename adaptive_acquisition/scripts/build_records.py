"""Assemble per-(region, view) prediction records.
records_inner.csv : inner-CV records (training specimens only) per outer fold -> used for fitting/choosing.
records_outer.csv : outer LOSO records -> used by policies (features only) and by the evaluator (errors).
estimator_metrics.csv : Phase-2 segmentation metrics on outer folds (evaluation only).
"""
import numpy as np, pandas as pd
from aa_common import *

REG = regions(); SPECS = sorted({r["specimen"] for r in REG}); SPEC = {r["roi"]: r["specimen"] for r in REG}
ref = {r["roi"]: float(label(r["roi"]).mean()) for r in REG}
f5 = pd.read_csv(RES / "image_features.csv")


def unet_mask(tag, roi, v):
    return np.unpackbits(np.load(RES / "unet" / tag / "mask" / f"{roi}__{v}.npy")).astype(bool).reshape(1024, 1024)


def seg_metrics(m, y):
    tp = np.count_nonzero(m & y); fp = np.count_nonzero(m & ~y); fn = np.count_nonzero(~m & y); tn = m.size - tp - fp - fn
    bm = np.abs(block_fracs(m) - block_fracs(y)).mean() * 100
    return dict(iou=tp / max(tp + fp + fn, 1), bal_acc=0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1)), block_mae_pp=bm,
                signed_pp=100 * (m.mean() - y.mean()), abs_pp=100 * abs(m.mean() - y.mean()))


# ---------------- outer
uo = pd.concat([pd.read_csv(RES / "unet" / f"outer_{s}" / "preds.csv") for s in SPECS])
rows, em = [], []
for r in REG:
    roi = r["roi"]; y = label(roi)
    for v in VIEWS:
        mu = unet_mask(f"outer_{r['specimen']}", roi, v)
        mr = load_info_mask("loso_rf", roi, v); mf = load_info_mask("loso_fitted", roi, v); mo = load_info_mask("loso_otsu", roi, v)
        u = uo[(uo.roi == roi) & (uo.view == v)].iloc[0]
        rows.append(dict(roi=roi, specimen=r["specimen"], view=v, f_unet=mu.mean(), f_rf=mr.mean(), f_fit=mf.mean(), f_otsu=mo.mean(),
                         ent=u.ent, tta=u.tta_sd_pp,
                         het_unet=100 * block_fracs(mu).std(), het_rf=100 * block_fracs(mr).std(), ref=ref[roi]))
        for est, m in (("unet", mu), ("rf", mr), ("fitted", mf), ("otsu", mo)):
            em.append(dict(roi=roi, specimen=r["specimen"], view=v, estimator=est, **seg_metrics(m, y)))
outer = pd.DataFrame(rows).merge(f5, on=["roi", "view"])
outer.to_csv(RES / "records_outer.csv", index=False)
em = pd.DataFrame(em); em.to_csv(RES / "estimator_metrics.csv", index=False)

# ---------------- inner (per outer fold h: ordered pairs a->b with a,b != h)
irf = pd.read_csv(RES / "inner" / "inner_rf_fit.csv")
rows = []
for h in SPECS:
    tr = [s for s in SPECS if s != h]
    for a_s, b_s in ((tr[0], tr[1]), (tr[1], tr[0])):
        tag = f"inner_tr-{a_s}_pr-{b_s}"
        ui = pd.read_csv(RES / "unet" / tag / "preds.csv")
        for r in REG:
            if r["specimen"] != b_s:
                continue
            for v in VIEWS:
                mu = unet_mask(tag, r["roi"], v); u = ui[(ui.roi == r["roi"]) & (ui.view == v)].iloc[0]
                q = irf[(irf.train_spec == a_s) & (irf.roi == r["roi"]) & (irf.view == v)].iloc[0]
                rows.append(dict(outer_fold=h, train_spec=a_s, roi=r["roi"], specimen=b_s, view=v, f_unet=mu.mean(), f_rf=q.f_rf,
                                 f_fit=q.f_fit, ent=u.ent, tta=u.tta_sd_pp, het_unet=100 * block_fracs(mu).std(),
                                 het_rf=q.rf_block_sd_pp, ref=ref[r["roi"]]))
inner = pd.DataFrame(rows).merge(f5, on=["roi", "view"])
assert not any((inner.outer_fold == inner.specimen) | (inner.outer_fold == inner.train_spec)), "leak"
inner.to_csv(RES / "records_inner.csv", index=False)

# ---------------- primary estimator choice (inner only)
ch = []
for h in SPECS:
    d = inner[inner.outer_fold == h]
    mu = (100 * (d.f_unet - d.ref).abs()).mean(); mr = (100 * (d.f_rf - d.ref).abs()).mean()
    mf = (100 * (d.f_fit - d.ref).abs()).mean()
    ch.append(dict(outer_fold=h, inner_mae_unet=mu, inner_mae_rf=mr, inner_mae_fit=mf, primary="unet" if mu <= mr else "rf"))
pd.DataFrame(ch).to_csv(RES / "primary_choice.csv", index=False)
print(pd.DataFrame(ch))
s = em.groupby(["estimator", "view", "specimen"])[["abs_pp", "block_mae_pp", "iou", "signed_pp", "bal_acc"]].mean()
s = s.groupby(["estimator", "view"]).mean()
s.to_csv(RES / "estimator_summary.csv"); print(s.round(2))
