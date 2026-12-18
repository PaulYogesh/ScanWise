"""Inner grouped CV records for RF and fitted threshold (protocol §2): train on ONE training specimen,
predict the other. Each ordered pair (a -> b) is used only in the outer fold whose held-out specimen is neither.
RF fractions on a stride-2 grid (declared). Also label-free image features F5 for all 48 images.
"""
import sys, time
import numpy as np, pandas as pd
from aa_common import *
sys.path.insert(0, str(INFO / "scripts"))
from estimators import features, make_rf, seed_of, N_PER_TRAIN_IMAGE  # frozen infotransfer definitions
from reliable_sem.core import ThresholdModel
from scipy.ndimage import gaussian_filter

REG = regions(); SPECS = sorted({r["specimen"] for r in REG})
OUT = RES / "inner"; OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time()

# F5 image features (image only)
f5 = []
for r in REG:
    for v in VIEWS:
        a = normalize(image(r["roi"], v)).astype(float)
        f5.append(dict(roi=r["roi"], view=v, con=float(a.std()), noi=float(np.std(a - gaussian_filter(a, 1)))))
pd.DataFrame(f5).to_csv(RES / "image_features.csv", index=False)

rows = []
grid = np.zeros((1024, 1024), bool); grid[::2, ::2] = True; gidx = np.flatnonzero(grid.ravel())
for a_s in SPECS:
    for b_s in SPECS:
        if a_s == b_s:
            continue
        tr = [r for r in REG if r["specimen"] == a_s]; te = [r for r in REG if r["specimen"] == b_s]
        tm = ThresholdModel("fitted").fit(tr, image, label)
        for v in VIEWS:
            Xs, ys = [], []
            for r in tr:
                sel = np.random.default_rng(seed_of("inner-sample", a_s, r["roi"], v)).choice(1024 * 1024, N_PER_TRAIN_IMAGE, replace=False)
                X = features(image(r["roi"], v)); Xs.append(X[sel]); ys.append(label(r["roi"]).ravel()[sel]); del X
            rf = make_rf().fit(np.concatenate(Xs), np.concatenate(ys))
            for r in te:
                X = features(image(r["roi"], v))[gidx]
                pr = rf.predict_proba(X)[:, list(rf.classes_).index(True)]
                mrf = (pr >= 0.5).reshape(512, 512)
                fit = tm.predict(image(r["roi"], v), v)
                rows.append(dict(train_spec=a_s, pred_spec=b_s, roi=r["roi"], view=v, f_rf=float(mrf.mean()),
                                 rf_block_sd_pp=100 * float(mrf.reshape(4, 128, 4, 128).mean(axis=(1, 3)).std()),
                                 f_fit=fit.fraction))
            print(a_s, "->", b_s, v, f"{time.time()-t0:.0f}s", flush=True)
pd.DataFrame(rows).to_csv(OUT / "inner_rf_fit.csv", index=False)
print("done", time.time() - t0)
