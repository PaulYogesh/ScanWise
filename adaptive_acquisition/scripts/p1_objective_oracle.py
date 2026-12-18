"""Phase 1: verify prior numbers, reproduce official baselines, compute oracle error-cost frontiers.

Oracle = retrospective bound using reference labels; NOT a deployable policy.
Inputs: infotransfer/results/stage3/image_metrics.csv (existing LOSO predictions), starter benchmark.
"""
import itertools, json, subprocess, sys
import numpy as np, pandas as pd
from aa_common import *

OUT = RES / "phase1"; OUT.mkdir(parents=True, exist_ok=True)
REG = {r["roi"]: r for r in regions()}

# ---- 1. reproduce official starter baselines (fitted, otsu), writing only into our results dir
for m in ("fitted", "otsu"):
    subprocess.run([sys.executable, "-c",
                    f"import sys; sys.path.insert(0, r'{STARTER / 'src'}');"
                    f"from reliable_sem.benchmark import run; run(r'{PROC}', r'{OUT / ('official_' + m)}', '{m}', 0.5, 5.0, 17, True)"],
                   check=True)
off = {m: json.loads((OUT / f"official_{m}" / "summary.json").read_text())["policies"] for m in ("fitted", "otsu")}
rows = []
for m, pol in off.items():
    for k, v in pol.items():
        rows.append(dict(method=m, policy=k, mae_pp=v["mae_pp"], coverage=v["coverage"], cost_he=v["cost_proxy"] / HE))
pd.DataFrame(rows).to_csv(OUT / "official_baselines_reproduced.csv", index=False)

# ---- 2. verify claimed RF numbers from existing predictions
im = pd.read_csv(INFO / "results" / "stage3" / "image_metrics.csv")
err = {}
for est in ("fitted", "otsu", "rf"):
    e = im[im.config == f"loso_{est}"].pivot(index="roi", columns="view", values="pooled_abs_err_pp")
    err[est] = e
rf = err["rf"]
claims = dict(
    always_bse_low=(rf.bse_low.mean(), 17.95), always_se_low=(rf.se_low.mean(), 10.58),
    oracle_bselow_selow=(rf[["bse_low", "se_low"]].min(1).mean(), 8.59),
    oracle_4view=(rf.min(1).mean(), 6.39),
    n_tol_bse_low=(int((rf.bse_low <= TOL_PP).sum()), 1), n_tol_oracle4=(int((rf.min(1) <= TOL_PP).sum()), 6))
ver = [dict(claim=k, recomputed=round(float(a), 2), stated=b, match=abs(a - b) < 0.006) for k, (a, b) in claims.items()]
pd.DataFrame(ver).to_csv(OUT / "claim_verification.csv", index=False)
print(pd.DataFrame(ver))

# ---- 3. oracle frontiers under official actions & costs
# action = acquisition set containing bse_low; oracle final view = argmin error among acquired views.
BUDGETS = [0, 0.25, 1, 2, 2.25, 3, 4, 4.25, 8.25]  # extra high-equivalents per specimen (4 ROIs)
front = []
per_roi_best = []
for est, e in err.items():
    for spec in sorted({r["specimen"] for r in REG.values()}):
        rois = sorted(r for r in REG if REG[r]["specimen"] == spec)
        opts = []
        for roi in rois:
            o = []
            for s in ACQ_SETS:
                extra = (set_cost(REG[roi], s) - view_cost(REG[roi], "bse_low")) / HE
                v = min(s, key=lambda x: e.loc[roi, x])
                o.append((extra, float(e.loc[roi, v]), s, v))
            opts.append(o)
        combos = []
        for c in itertools.product(*opts):
            combos.append((sum(x[0] for x in c), np.mean([x[1] for x in c]), sum(x[1] <= TOL_PP for x in c), c))
        for B in BUDGETS:
            feas = [c for c in combos if c[0] <= B + 1e-9]
            best = min(feas, key=lambda c: (c[1], c[0]))
            bestcov = max(feas, key=lambda c: (c[2], -c[1]))
            front.append(dict(estimator=est, specimen=spec, budget_extra_he=B, oracle_mae_pp=best[1],
                              spent_he=best[0], oracle_max_tol_count=bestcov[2],
                              choice=" | ".join(f"{roi}:{'+'.join(x[2][1:]) or '-'}->{x[3]}" for roi, x in zip(rois, best[3]))))
fr = pd.DataFrame(front)
fr.to_csv(OUT / "oracle_frontier_per_specimen.csv", index=False)
agg = fr.groupby(["estimator", "budget_extra_he"]).agg(oracle_mae_pp=("oracle_mae_pp", "mean"),
                                                       spent_he=("spent_he", "mean"),
                                                       oracle_tol_regions=("oracle_max_tol_count", "sum")).reset_index()
agg.to_csv(OUT / "oracle_frontier.csv", index=False)
print(agg.to_string())

# fixed (non-oracle) always-acquire references with per-view errors
fx = []
for est, e in err.items():
    for v in VIEWS:
        fx.append(dict(estimator=est, view=v, mae_pp=e[v].mean(), n_tol=int((e[v] <= TOL_PP).sum())))
pd.DataFrame(fx).to_csv(OUT / "single_view_reference.csv", index=False)
print(pd.DataFrame(fx).to_string())
