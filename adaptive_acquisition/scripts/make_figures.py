"""Figures for the adaptive-acquisition sprint (descriptive; 3 specimens)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from aa_common import *

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
P = RES / "policy"; FIG.mkdir(exist_ok=True)
mac = pd.read_csv(P / "summary_macro.csv"); bys = pd.read_csv(P / "summary_macro_by_seed.csv")
spec = pd.read_csv(P / "summary_per_specimen.csv"); dec = pd.read_csv(P / "roi_decisions.csv")
off = pd.read_csv(RES / "phase1" / "official_baselines_reproduced.csv")
g = lambda pol, cap=None: mac[(mac.policy == pol) & ((mac.cap == cap) if cap else True)]
COL = dict(R="#c0392b", U="#2980b9", D="#8e44ad", rnd="#7f8c8d", orc="#27ae60", ctl="#34495e")

# ---------------- Fig 1: error-cost trade-off (sequential | batch)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
a = ax[0]
for k in ("R", "U", "D"):
    d = g(f"seq_{k}").sort_values("cost"); a.plot(d.cost, d.mae, "-o", color=COL[k], ms=3.5, label=f"sequential {k}" + (" (proposed)" if k == "R" else ""))
d = g("random_matched_R").sort_values("cost")
a.errorbar(d.cost, d.mae, yerr=[d.mae - d.mae_q10, d.mae_q90 - d.mae], fmt="s", color=COL["rnd"], ms=3, capsize=2, label="matched random (R sets), median, 10–90%")
d = g("oracle_costmatched_R").sort_values("cost"); a.plot(d.cost, d.mae, "--^", color=COL["orc"], ms=3.5, label="oracle at R's spend (labels)")
for pol, mk, lab in (("never_acquire", "o", "never acquire"), ("always_se_low", "D", "always SE-low"), ("always_bse_high", "*", "always BSE-high"),
                     ("always_all_argminR", "P", "all views, argmin ê_R"), ("trainmean", "x", "training mean")):
    d = g(pol); a.plot(d.cost, d.mae, mk, color="k", ms=6 if mk == "*" else 4.5, label=lab, mfc="none" if mk in "oD" else None)
a.set_xscale("symlog", linthresh=0.1); a.set_xlabel("cost per ROI (high-dwell equivalents, incl. BSE-low)"); a.set_ylabel("fraction MAE (pp, specimen macro)")
a.set_title("a  Sequential extension (U-Net estimator)", loc="left"); a.axhline(TOL_PP, color="grey", lw=0.6, ls=":")
a.legend(fontsize=5.6, frameon=False, loc="upper right")
a = ax[1]
for pol, c, lab in (("batch_R_unet", COL["R"], "U-Net, rank by ê_R"), ("batch_gate_unet", COL["U"], "U-Net, official gate rank"),
                    ("batch_oracle_unet", COL["orc"], "U-Net, oracle best-k (labels)"), ("batch_gate_fitted", "#e67e22", "official: fitted + gate"),
                    ("batch_oracle_fitted", "#a3e4a1", "fitted, oracle best-k")):
    d = g(pol).sort_values("cost"); a.plot(d.cost, d.mae, "-o", color=c, ms=3, label=lab)
for pol, c, lab in (("batch_random_unet", COL["rnd"], "U-Net, random k (20 seeds)"), ("batch_random_fitted", "#d5a6bd", "fitted, random k")):
    d = g(pol).sort_values("cost"); a.fill_between(d.cost, d.mae_q10, d.mae_q90, color=c, alpha=0.25); a.plot(d.cost, d.mae, ":", color=c, label=lab)
d = g("trainmean"); a.axhline(float(d.mae.iloc[0]), color="k", lw=0.7, ls="--", label="training mean")
a.set_xlabel("cost per ROI (HE); k = 0…4 BSE-high upgrades of 4 ROIs"); a.set_title("b  Official batch allocation", loc="left")
a.axhline(TOL_PP, color="grey", lw=0.6, ls=":"); a.legend(fontsize=5.6, frameon=False, loc="upper right")
fig.tight_layout(); fig.savefig(FIG / "fig1_cost_error_tradeoff.png", dpi=300); plt.close(fig)

# ---------------- Fig 2: official baselines vs proposed vs oracle (bars = macro, dots = specimens)
items = [("Training mean", "trainmean", "C0"), ("Always low · fitted (official)", "never_acquire_fitted", "C0"),
         ("Always high · fitted (official)", "batch_gate_fitted", "k4"), ("Random k=2 · fitted (official)", "batch_random_fitted", "k2"),
         ("Quality gate k=2 · fitted (official)", "batch_gate_fitted", "k2"), ("Always low · RF", "never_acquire_rf", "C0"),
         ("Always low · U-Net", "never_acquire", "C0"), ("Always SE-low · U-Net", "always_se_low", "C1"),
         ("Always high · U-Net", "always_bse_high", "C2"), ("Batch ê_R k=2 · U-Net", "batch_R_unet", "k2"),
         ("Sequential R, cap C2 (proposed)", "seq_R", "C2"), ("Matched random for R, C2", "random_matched_R", "C2"),
         ("Oracle at R's spend (labels)", "oracle_costmatched_R", "C2")]
fig, a = plt.subplots(figsize=(7.2, 3.1))
for i, (lab, pol, cap) in enumerate(items):
    m = g(pol, cap); s = spec[(spec.policy == pol) & (spec.cap == cap)]
    s = s.groupby("specimen").mae.median()
    c = COL["orc"] if "Oracle" in lab else COL["R"] if "proposed" in lab else "#e67e22" if "official" in lab else "#5d6d7e"
    a.bar(i, m.mae.iloc[0], color=c, alpha=0.85)
    for j, (sp, v) in enumerate(s.items()):
        a.plot(i - 0.2 + 0.2 * j, v, "o", ms=3, color=["#111", "#666", "#bbb"][j], mec="k", mew=0.4, label=sp if i == 0 else None)
    a.text(i, m.mae.iloc[0] + 0.4, f"{m.mae.iloc[0]:.1f}\n{m.cost.iloc[0]:.2f} HE", ha="center", fontsize=5.5)
a.set_xticks(range(len(items))); a.set_xticklabels([x[0] for x in items], rotation=35, ha="right", fontsize=6)
a.axhline(TOL_PP, color="grey", lw=0.6, ls=":"); a.set_ylabel("fraction MAE (pp)"); a.legend(fontsize=6, frameon=False, title="held-out specimen", title_fontsize=6)
a.set_title("Official baselines, new estimator, proposed policy and label oracle (bar = macro; dots = specimens; text = MAE, cost)", fontsize=7, loc="left")
fig.tight_layout(); fig.savefig(FIG / "fig2_baselines_policy_oracle.png", dpi=300); plt.close(fig)

# ---------------- Fig 3: region-by-region decisions
cols = [("never_acquire", "C0", "never"), ("always_bse_high", "C2", "always BSE-hi"), ("seq_R", "C1", "R · C1"), ("seq_R", "C2", "R · C2"),
        ("seq_R", "C3", "R · C3"), ("seq_U", "C2", "U · C2"), ("seq_D", "C2", "D · C2"), ("oracle_costmatched_R", "C2", "oracle@R C2")]
rois = [r["roi"] for r in regions()]
ab = {"bse_low": "BL", "se_low": "SL", "bse_high": "BH", "se_high": "SH"}
E = np.zeros((len(rois), len(cols))); T = [[""] * len(cols) for _ in rois]
for j, (pol, cap, _) in enumerate(cols):
    d = dec[(dec.policy == pol) & (dec.cap == cap) & (dec.seed == -1)].set_index("roi")
    for i, roi in enumerate(rois):
        r = d.loc[roi]; E[i, j] = r.err_pp
        acq = "+".join(ab[v] for v in r.acquired.split("+")[1:]) or "–"
        mark = "" if pol in ("never_acquire", "always_bse_high") or pol.startswith("oracle") else (" ✓" if r.accepted else " ⚑")
        T[i][j] = f"{acq}→{ab[r.final_view]}{mark}\n{r.err_pp:.1f}"
fig, a = plt.subplots(figsize=(7.2, 4.6))
im = a.imshow(np.minimum(E, 30), cmap="RdYlGn_r", vmin=0, vmax=30, aspect="auto")
for i in range(len(rois)):
    for j in range(len(cols)):
        a.text(j, i, T[i][j], ha="center", va="center", fontsize=5.2)
a.set_xticks(range(len(cols))); a.set_xticklabels([c[2] for c in cols], fontsize=6.5)
a.set_yticks(range(len(rois))); a.set_yticklabels(rois, fontsize=6)
for y in (3.5, 7.5):
    a.axhline(y, color="k", lw=0.8)
cb = fig.colorbar(im, ax=a, fraction=0.03); cb.set_label("|fraction error| (pp, clipped 30)", fontsize=6.5)
a.set_title("Per-region acquisitions (BL start; SL/BH/SH requested) → final view, ✓ accepted / ⚑ flagged unresolved; cell = error (pp)", fontsize=6.5, loc="left")
fig.tight_layout(); fig.savefig(FIG / "fig3_region_decisions.png", dpi=300); plt.close(fig)

# ---------------- Fig 4: predicted vs observed error (why the policy fails)
e = pd.read_csv(P / "predicted_errors_outer.csv"); o = pd.read_csv(RES / "records_outer.csv")
o["err"] = 100 * (o.f_unet - o.ref).abs(); d = o.merge(e, on=["roi", "view"])
inn = pd.read_csv(RES / "records_inner.csv"); inn["err"] = 100 * (inn.f_unet - inn.ref).abs()
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
mk = dict(bse_low="o", bse_high="s", se_low="^", se_high="v")
for sp, c in zip(sorted(d.specimen.unique()), ["#1b9e77", "#d95f02", "#7570b3"]):
    for v in VIEWS:
        q = d[(d.specimen == sp) & (d.view == v)]
        ax[0].scatter(q.ehat_R, q.err, c=c, marker=mk[v], s=16, label=f"{sp}" if v == "bse_low" else None, edgecolors="k", linewidths=0.3)
    ax[1].bar(sorted(d.specimen.unique()).index(sp) - 0.2, inn[inn.outer_fold == sp].err.mean(), 0.4, color=c, alpha=0.5)
    ax[1].bar(sorted(d.specimen.unique()).index(sp) + 0.2, d[d.specimen == sp].err.mean(), 0.4, color=c)
lim = [0, max(d.err.max(), d.ehat_R.max()) + 2]
ax[0].plot(lim, lim, "k:", lw=0.6); ax[0].axhline(TOL_PP, color="grey", lw=0.5); ax[0].axvline(TOL_PP, color="grey", lw=0.5)
ax[0].set_xlabel("predicted error ê_R (pp; fitted on inner records)"); ax[0].set_ylabel("observed |error| (pp)")
ax[0].legend(fontsize=6, frameon=False); ax[0].set_title("a  Outer records, 4 views (marker) × 12 ROIs", loc="left")
ax[1].set_xticks(range(3)); ax[1].set_xticklabels(sorted(d.specimen.unique()), fontsize=6.5)
ax[1].set_ylabel("mean U-Net |error| (pp)"); ax[1].set_title("b  Inner-CV error (pale) vs outer error (solid), by outer fold", loc="left", fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "fig4_predicted_vs_observed_error.png", dpi=300); plt.close(fig)
print("figures written")
