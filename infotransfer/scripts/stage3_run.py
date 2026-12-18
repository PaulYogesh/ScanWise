"""Stage 3/4/5 prediction runner (protocol §2–§6). Writes predicted masks only; evaluation is in metrics.py.

Examples
  python3 scripts/stage3_run.py --group within --est rf --guard 32 --views bse_low
  python3 scripts/stage3_run.py --group loso --est otsu --views bse_low bse_high se_low se_high
  python3 scripts/stage3_run.py --group within --est rf --guard 32 --control permpix --views bse_low
  python3 scripts/stage3_run.py --group loso --est rf --fuse bse_low+se_low

Checkpointing: each (config, roi, view) mask is saved as soon as it exists; existing outputs are skipped.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa
from estimators import *  # noqa

p = argparse.ArgumentParser()
p.add_argument("--group", choices=["within", "loso"], required=True)
p.add_argument("--est", choices=["otsu", "fitted", "rf"], required=True)
p.add_argument("--guard", type=int, default=32)
p.add_argument("--control", choices=["none", "permpix", "mismatch"], default="none")
p.add_argument("--views", nargs="+", default=list(VIEWS))
p.add_argument("--fuse", default=None, help="viewA+viewB (RF only); overrides --views")
p.add_argument("--max-seconds", type=float, default=520)
a = p.parse_args()

REG = regions()
ROIS = [r["roi"] for r in REG]
SPEC = {r["roi"]: r["specimen"] for r in REG}
t_start = time.time()

name = f"within_g{a.guard}_{a.est}" if a.group == "within" else f"loso_{a.est}"
if a.control != "none":
    name += f"_{a.control}"
if a.fuse:
    assert a.est == "rf"
    name += f"_fuse-{a.fuse}"
    view_sets = [tuple(a.fuse.split("+"))]
else:
    view_sets = [(v,) for v in a.views]
OUTD = RES / "stage3" / "masks" / name
OUTD.mkdir(parents=True, exist_ok=True)
FITLOG = RES / "stage3" / "fits" / f"{name}.jsonl"
FITLOG.parent.mkdir(parents=True, exist_ok=True)


def vtag(vs):
    return "+".join(vs)


def save_mask(roi, vs, m):
    np.save(OUTD / f"{roi}__{vtag(vs)}.npy", np.packbits(m.astype(bool).ravel()))


def done(roi, vs):
    return (OUTD / f"{roi}__{vtag(vs)}.npy").exists()


def log_fit(d):
    with FITLOG.open("a") as f:
        f.write(json.dumps(d, default=float) + "\n")


def feats_any(roi, vs):
    # duplicated-input control: vs = (v, v) -> features concatenated twice (same dimensionality as fusion)
    return np.concatenate([features(image(roi, v)) for v in vs], axis=1)


def train_labels(roi, idx_flat, rng):
    """Labels used for training (true, pixel-permuted, or mismatched mask from another specimen)."""
    if a.control == "mismatch":
        src = ROIS[(ROIS.index(roi) + 4) % 12]
        assert SPEC[src] != SPEC[roi]
        y = label(src).ravel()[idx_flat]
    else:
        y = label(roi).ravel()[idx_flat]
    if a.control == "permpix":
        y = rng.permutation(y)
    return y


def out_of_time():
    return time.time() - t_start > a.max_seconds


# ====================================================================== within-image
if a.group == "within":
    for vs in view_sets:
        for roi in ROIS:
            if done(roi, vs):
                continue
            if out_of_time():
                print("time budget reached; stopping (checkpointed)"); sys.exit(0)
            pred = np.zeros((1024, 1024), bool)
            if a.est == "rf":
                X = feats_any(roi, vs)
            else:
                aimg = normalize(image(roi, vs[0]))
                ot_full = otsu(aimg)
            for k in range(4):
                test = fold_pixel_mask(k)
                trainm = train_pixel_mask(k, a.guard)
                assert not (trainm & test).any()
                rng = np.random.default_rng(seed_of(name, roi, vtag(vs), k))
                tr_idx = np.flatnonzero(trainm.ravel())
                if a.est == "rf":
                    sel = rng.choice(tr_idx, size=min(N_WITHIN, tr_idx.size), replace=False)
                    y = train_labels(roi, sel, rng)
                    rf = make_rf().fit(X[sel], y)
                    te_idx = np.flatnonzero(test.ravel())
                    pr = rf.predict_proba(X[te_idx])
                    pos = pr[:, list(rf.classes_).index(True)] if True in rf.classes_ else np.zeros(len(te_idx))
                    pf = pred.ravel(); pf[te_idx] = pos >= 0.5; pred = pf.reshape(1024, 1024)
                    log_fit(dict(config=name, roi=roi, views=vtag(vs), fold=k, n_train=int(sel.size),
                                 train_pos_frac=float(np.mean(y)), guard=a.guard))
                else:
                    y = train_labels(roi, tr_idx, rng)
                    t, bright = fit_threshold([(aimg.ravel()[tr_idx], y, ot_full)], a.est)
                    m = predict_threshold(aimg, t, bright)
                    pred[test] = m[test]
                    log_fit(dict(config=name, roi=roi, views=vtag(vs), fold=k, threshold=t, bright=bright,
                                 otsu_full=ot_full, guard=a.guard))
            save_mask(roi, vs, pred)
            print(f"{name} {roi} {vtag(vs)} done ({time.time()-t_start:.0f}s)", flush=True)

# ====================================================================== leave-one-specimen-out
else:
    for vs in view_sets:
        for held in sorted(set(SPEC.values())):
            test_rois = [r for r in ROIS if SPEC[r] == held]
            if all(done(r, vs) for r in test_rois):
                continue
            if out_of_time():
                print("time budget reached; stopping (checkpointed)"); sys.exit(0)
            train_rois = [r for r in ROIS if SPEC[r] != held]
            assert held not in {SPEC[r] for r in train_rois} and len(train_rois) == 8
            if a.est == "rf":
                Xs, ys = [], []
                for i, r in enumerate(train_rois):
                    rng = np.random.default_rng(seed_of("loso-sample", r, vtag(vs)))
                    sel = rng.choice(1024 * 1024, size=N_PER_TRAIN_IMAGE, replace=False)
                    X = feats_any(r, vs)
                    if a.control == "mismatch":
                        src = train_rois[(i + 4) % 8]; assert SPEC[src] != SPEC[r]
                        y = label(src).ravel()[sel]
                    else:
                        y = label(r).ravel()[sel]
                    if a.control == "permpix":
                        y = np.random.default_rng(seed_of("perm", r, vtag(vs))).permutation(y)
                    Xs.append(X[sel]); ys.append(y)
                    del X
                rf = make_rf().fit(np.concatenate(Xs), np.concatenate(ys))
                log_fit(dict(config=name, held_out=held, views=vtag(vs), train_rois=train_rois,
                             n_train=int(sum(len(y) for y in ys)), train_pos_frac=float(np.mean(np.concatenate(ys)))))
                for r in test_rois:
                    X = feats_any(r, vs)
                    pr = rf.predict_proba(X)[:, list(rf.classes_).index(True)]
                    save_mask(r, vs, (pr >= 0.5).reshape(1024, 1024))
                    del X
                    print(f"{name} {r} {vtag(vs)} done ({time.time()-t_start:.0f}s)", flush=True)
            else:
                v = vs[0]
                pairs = []
                for r in train_rois:
                    ai = normalize(image(r, v)).ravel()
                    pairs.append((ai, label(r).ravel(), otsu(ai)))
                t, bright = fit_threshold(pairs, a.est)
                log_fit(dict(config=name, held_out=held, views=v, train_rois=train_rois, threshold=t, bright=bright))
                for r in test_rois:
                    save_mask(r, vs, predict_threshold(normalize(image(r, v)), t, bright))
                print(f"{name} held={held} {v} done ({time.time()-t_start:.0f}s)", flush=True)
print("finished", name, f"{time.time()-t_start:.0f}s")
