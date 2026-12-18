"""Phase 3-4: fit error models on inner records, run policies on outer folds, controls, oracle, signals.
Evaluator reads held-out labels only AFTER all decisions of a fold are made.
"""
import itertools, json
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from aa_common import *
from policy import ErrorModel, LabelFreeOracleCache, run_sequential, final_from_set, add_features
from reliable_sem.core import Dataset, QualityGate, ThresholdModel

OUT = RES / "policy"; OUT.mkdir(parents=True, exist_ok=True)
REG = regions(); RD = {r["roi"]: r for r in REG}; SPECS = sorted({r["specimen"] for r in REG})
outer = pd.read_csv(RES / "records_outer.csv"); inner = pd.read_csv(RES / "records_inner.csv")
assert set(pd.read_csv(RES / "primary_choice.csv").primary) == {"unet"}  # P = U-Net in every fold (inner choice)
CAPS = {"C0": 0.0, "C1": 0.06, "C2": 1.06, "C3": 2.06}
SEEDS = range(20)
_mcache = {}


def mask(est, roi, v):
    k = (est, roi, v)
    if k not in _mcache:
        if est == "unet":
            m = np.unpackbits(np.load(RES / "unet" / f"outer_{RD[roi]['specimen']}" / "mask" / f"{roi}__{v}.npy")).astype(bool).reshape(1024, 1024)
        else:
            m = load_info_mask({"fitted": "loso_fitted", "rf": "loso_rf"}[est], roi, v)
        _mcache[k] = m
    return _mcache[k]


_lab = {}
def lab(roi):
    if roi not in _lab:
        _lab[roi] = label(roi)
    return _lab[roi]


def score(roi, est, view, f=None):
    """Evaluator: error metrics of a final measurement (labels used here only)."""
    y = lab(roi)
    if est == "trainmean":
        bm = np.abs(f - block_fracs(y)).mean() * 100
        return dict(err_pp=100 * abs(f - y.mean()), signed_pp=100 * (f - y.mean()), block_mae_pp=bm, iou=np.nan, bal_acc=np.nan)
    m = mask(est, roi, view)
    tp = np.count_nonzero(m & y); fp = np.count_nonzero(m & ~y); fn = np.count_nonzero(~m & y); tn = m.size - tp - fp - fn
    return dict(err_pp=100 * abs(m.mean() - y.mean()), signed_pp=100 * (m.mean() - y.mean()),
                block_mae_pp=100 * np.abs(block_fracs(m) - block_fracs(y)).mean(),
                iou=tp / max(tp + fp + fn, 1), bal_acc=0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1)))


rows = []          # one row per (policy, roi)
def emit(policy, family, cap, roi, est, view, acquired, accepted, ehat=np.nan, f=None, decision=None, trace="", seed=-1):
    r = RD[roi]
    s = score(roi, est, view, f)
    rows.append(dict(policy=policy, family=family, cap=cap, seed=seed, roi=roi, specimen=r["specimen"], estimator=est,
                     acquired="+".join(acquired), final_view=view, decision=decision or ("accept" if accepted else "flag_unresolved"),
                     accepted=bool(accepted), ehat_pp=ehat, cost_he=set_cost(r, acquired) / HE,
                     tol_ok=s["err_pp"] <= TOL_PP, wrong_accept=bool(accepted) and s["err_pp"] > TOL_PP, trace=trace, **s))


ehat_rows = []
models_json = {}
ds = Dataset(PROC)
for h in SPECS:
    test = [r for r in REG if r["specimen"] == h]; troi = [r["roi"] for r in test]
    inn = inner[inner.outer_fold == h]
    models = {k: ErrorModel(k).fit(inn) for k in ("R", "U", "D")}
    models_json[h] = {k: dict(cols=getattr(m, "cols", ["dis"]), coef=list(map(float, getattr(m, "coef", [])))) for k, m in models.items()}
    cache = LabelFreeOracleCache(outer, troi)
    feat_rows = {roi: {r["view"]: r for _, r in add_features(outer[outer.roi == roi]).drop(columns=["ref"]).iterrows()} for roi in troi}
    for roi in troi:
        for v in VIEWS:
            ehat_rows.append(dict(outer_fold=h, roi=roi, view=v, **{f"ehat_{k}": m.predict(feat_rows[roi][v]) for k, m in models.items()}))
    trainmean = float(np.mean([lab(r["roi"]).mean() for r in REG if r["specimen"] != h]))

    # ---------- sequential policies (decisions first, scoring inside emit happens after decision per ROI;
    # decisions never depend on scores)
    seq = {}
    for k in ("R", "U", "D"):
        for cname, cap in CAPS.items():
            for r in test:
                out = run_sequential(r, models[k], cache, cap)
                seq[(k, cname, r["roi"])] = out
    # ---------- fixed controls
    for r in test:
        roi = r["roi"]
        emit("never_acquire", "control", "C0", roi, "unet", "bse_low", ("bse_low",), True)
        emit("trainmean", "control", "C0", roi, "trainmean", None, ("bse_low",), True, f=trainmean)
        emit("always_se_low", "control", "C1", roi, "unet", "se_low", ("bse_low", "se_low"), True)
        emit("always_bse_high", "control", "C2", roi, "unet", "bse_high", ("bse_low", "bse_high"), True)
        v, e, acc = final_from_set(r, VIEWS, models["R"], feat_rows[roi])
        emit("always_all_argminR", "control", "C3", roi, "unet", v, VIEWS, acc, e)
        for est in ("fitted", "rf"):
            emit(f"never_acquire_{est}", "estimator_ref", "C0", roi, est, "bse_low", ("bse_low",), True)
    # ---------- emit sequential + matched random + oracles
    for k in ("R", "U", "D"):
        for cname in CAPS:
            sets = []
            for r in test:
                o = seq[(k, cname, r["roi"])]
                emit(f"seq_{k}", "policy", cname, r["roi"], "unet", o["final_view"], o["acquired"], o["accepted"], o["ehat"],
                     decision=o["decision"], trace=o["trace"])
                sets.append(o["acquired"])
            for sd in SEEDS:
                perm = np.random.default_rng(1000 * sd + SPECS.index(h)).permutation(len(test))
                for i, r in enumerate(test):
                    acq = sets[perm[i]]
                    v, e, acc = final_from_set(r, acq, models[k], feat_rows[r["roi"]])
                    emit(f"random_matched_{k}", "random", cname, r["roi"], "unet", v, acq, acc, e, seed=sd)
            # final-view-only oracle given the policy's own acquisitions
            for r, acq in zip(test, sets):
                v = min(acq, key=lambda x: score(r["roi"], "unet", x)["err_pp"])
                emit(f"oracle_finalview_{k}", "oracle", cname, r["roi"], "unet", v, acq, True)
            # cost-constrained oracle at the policy's realised extra spend in this specimen
            spend = sum(set_cost(r, a) - view_cost(r, "bse_low") for r, a in zip(test, sets)) / HE
            opts = []
            for r in test:
                o = []
                for s in ACQ_SETS:
                    v = min(s, key=lambda x: score(r["roi"], "unet", x)["err_pp"])
                    o.append(((set_cost(r, s) - view_cost(r, "bse_low")) / HE, score(r["roi"], "unet", v)["err_pp"], s, v))
                opts.append(o)
            best = min((c for c in itertools.product(*opts) if sum(x[0] for x in c) <= spend + 1e-9),
                       key=lambda c: (sum(x[1] for x in c), sum(x[0] for x in c)))
            for r, x in zip(test, best):
                emit(f"oracle_costmatched_{k}", "oracle", cname, r["roi"], "unet", x[3], x[2], True)

    # ---------- official-form batch allocation (k high-BSE upgrades per specimen)
    gate = {m: QualityGate().fit([r for r in REG if r["specimen"] != h], ds, m) for m in ("fitted",)}
    tm_fit = ThresholdModel("fitted").fit([r for r in REG if r["specimen"] != h], ds.image, ds.label)
    risk = {"R": [models["R"].predict(feat_rows[r["roi"]]["bse_low"]) for r in test],
            "gate": [gate["fitted"].error_score(tm_fit.predict(ds.image(r["roi"], "bse_low"), "bse_low")) for r in test]}
    for K in range(5):
        for est in ("unet", "fitted"):
            for rk in ("R", "gate"):
                up = set(np.argsort(-np.array(risk[rk]), kind="stable")[:K])
                for i, r in enumerate(test):
                    acq = ("bse_low", "bse_high") if i in up else ("bse_low",)
                    emit(f"batch_{rk}_{est}", "batch", f"k{K}", r["roi"], est, acq[-1], acq, True)
                    if est == "unet" and rk == "R":
                        v, e, acc = final_from_set(r, acq, models["R"], feat_rows[r["roi"]])
                        emit("batch_R_unet_argmin", "batch", f"k{K}", r["roi"], est, v, acq, acc, e)
            for sd in SEEDS:
                up = set(np.random.default_rng(sd * 7 + SPECS.index(h)).choice(len(test), K, replace=False))
                for i, r in enumerate(test):
                    acq = ("bse_low", "bse_high") if i in up else ("bse_low",)
                    emit(f"batch_random_{est}", "batch_random", f"k{K}", r["roi"], est, acq[-1], acq, True, seed=sd)
            errs = [(score(r["roi"], est, "bse_low")["err_pp"] - score(r["roi"], est, "bse_high")["err_pp"]) for r in test]
            up = set(np.argsort(-np.array(errs), kind="stable")[:K])
            for i, r in enumerate(test):
                acq = ("bse_low", "bse_high") if i in up else ("bse_low",)
                emit(f"batch_oracle_{est}", "oracle", f"k{K}", r["roi"], est, acq[-1], acq, True)

res = pd.DataFrame(rows); res.to_csv(OUT / "roi_decisions.csv", index=False)
pd.DataFrame(ehat_rows).to_csv(OUT / "predicted_errors_outer.csv", index=False)
save_json(models_json, OUT / "error_models.json")


# ---------- summaries: ROI mean within specimen, macro over specimens; random = per seed then median
def summarise(d):
    g = d.groupby(["policy", "family", "cap", "seed", "specimen"]).agg(
        mae=("err_pp", "mean"), block_mae=("block_mae_pp", "mean"), iou=("iou", "mean"), bias=("signed_pp", "mean"),
        bal_acc=("bal_acc", "mean"), tol_n=("tol_ok", "sum"), accepted_n=("accepted", "sum"), wrong_acc_n=("wrong_accept", "sum"),
        cost=("cost_he", "mean"), n=("roi", "count")).reset_index()
    acc_mae = d[d.accepted].groupby(["policy", "cap", "seed", "specimen"]).err_pp.mean().rename("acc_mae").reset_index()
    g = g.merge(acc_mae, how="left", on=["policy", "cap", "seed", "specimen"])
    return g


spec = summarise(res); spec.to_csv(OUT / "summary_per_specimen.csv", index=False)
mac = spec.groupby(["policy", "family", "cap", "seed"]).agg(
    mae=("mae", "mean"), block_mae=("block_mae", "mean"), iou=("iou", "mean"), bias=("bias", "mean"), bal_acc=("bal_acc", "mean"),
    tol_n=("tol_n", "sum"), accepted_n=("accepted_n", "sum"), wrong_acc_n=("wrong_acc_n", "sum"), acc_mae=("acc_mae", "mean"),
    cost=("cost", "mean")).reset_index()
mac.to_csv(OUT / "summary_macro_by_seed.csv", index=False)
agg = mac.groupby(["policy", "family", "cap"]).agg(
    mae=("mae", "median"), mae_q10=("mae", lambda x: np.quantile(x, 0.1)), mae_q90=("mae", lambda x: np.quantile(x, 0.9)),
    block_mae=("block_mae", "median"), iou=("iou", "median"), bias=("bias", "median"), bal_acc=("bal_acc", "median"),
    tol_n=("tol_n", "median"), accepted_n=("accepted_n", "median"), wrong_acc_n=("wrong_acc_n", "median"),
    acc_mae=("acc_mae", "median"), cost=("cost", "median"), n_seeds=("seed", "count")).reset_index()
agg.to_csv(OUT / "summary_macro.csv", index=False)
pd.set_option("display.width", 250)
print(agg.round(2).to_string())

# ---------- prespecified descriptive decision (§9)
dec = []
for k in ("R", "U", "D"):
    for c in ("C1", "C2", "C3"):
        pol = spec[(spec.policy == f"seq_{k}") & (spec.cap == c)].set_index("specimen")
        rnd = spec[(spec.policy == f"random_matched_{k}") & (spec.cap == c)].groupby("specimen").mae.median()
        rnd_macro = mac[(mac.policy == f"random_matched_{k}") & (mac.cap == c)].mae.median()
        c0 = mac[(mac.policy == "never_acquire")]; tmn = mac[mac.policy == "trainmean"].mae.iloc[0]
        p_mac = pol.mae.mean()
        dec.append(dict(policy=f"seq_{k}", cap=c, mae=p_mac, random_median=rnd_macro, gain_vs_random=rnd_macro - p_mac,
                        specimens_better=int((pol.mae < rnd).sum()), wrong_acc=int(pol.wrong_acc_n.sum()),
                        wrong_acc_C0_accept_all=int(c0.wrong_acc_n.iloc[0]), trainmean=tmn,
                        never_acquire=c0.mae.iloc[0], cost=pol.cost.mean(),
                        supported=(rnd_macro - p_mac >= 2) and ((pol.mae < rnd).sum() >= 2) and
                                  (pol.wrong_acc_n.sum() <= c0.wrong_acc_n.iloc[0]) and (p_mac < tmn)))
dec = pd.DataFrame(dec); dec.to_csv(OUT / "decision_criteria.csv", index=False); print(dec.round(2).to_string())

# estimator criterion
e = spec[spec.policy.isin(["never_acquire", "never_acquire_fitted", "trainmean"])].pivot(index="specimen", columns="policy", values="mae")
est_dec = dict(per_specimen=e.round(2).to_dict(), macro=e.mean().round(2).to_dict(),
               unet_beats_fit_specimens=int((e.never_acquire < e.never_acquire_fitted).sum()),
               unet_beats_trainmean_specimens=int((e.never_acquire < e.trainmean).sum()))
est_dec["supported"] = bool(e.never_acquire.mean() < e.never_acquire_fitted.mean() and e.never_acquire.mean() < e.trainmean.mean()
                            and est_dec["unet_beats_fit_specimens"] >= 2 and est_dec["unet_beats_trainmean_specimens"] >= 2)
save_json(est_dec, OUT / "estimator_criterion.json"); print(est_dec)

# ---------- signal evaluation (Spearman, descriptive)
sig = []
eh = pd.DataFrame(ehat_rows)
for name, d in (("inner", inner), ("outer", outer)):
    d = add_features(d); d["err"] = 100 * (d.f_unet - d.ref).abs(); d["fail"] = (d.err > TOL_PP).astype(int)
    lo = d[d.view == "bse_low"].set_index(["roi"] + (["outer_fold"] if name == "inner" else []))
    for nv in ("se_low", "bse_high"):
        nx = d[d.view == nv].set_index(lo.index.names)
        lo[f"impr_{nv}"] = lo.err - nx.err
    for f in ["dis", "ent", "tta", "het_unet", "con", "noi"]:
        r1 = spearmanr(d[f], d.err)[0]; r2 = spearmanr(d[f], d.fail)[0]
        r3 = spearmanr(lo[f], lo.impr_se_low)[0]; r4 = spearmanr(lo[f], lo.impr_bse_high)[0]
        sig.append(dict(records=name, feature=f, rho_abs_err=r1, rho_fail=r2, rho_impr_next_se_low_bselow_only=r3,
                        rho_impr_bse_high_bselow_only=r4, n=len(d)))
    if name == "outer":
        o = d.merge(eh, on=["roi", "view"])
        for k in ("R", "U", "D"):
            sig.append(dict(records="outer", feature=f"ehat_{k}", rho_abs_err=spearmanr(o[f"ehat_{k}"], o.err)[0],
                            rho_fail=spearmanr(o[f"ehat_{k}"], o.fail)[0], n=len(o)))
pd.DataFrame(sig).to_csv(OUT / "signal_evaluation.csv", index=False)
print(pd.DataFrame(sig).round(2).to_string())
