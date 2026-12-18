"""Stage 4/5/6 analysis of image_metrics.csv (protocol §1, §5, §6, §7). Descriptive only; no significance tests.

Outputs (results/analysis/): primary_by_view.csv, per_roi_decomposition.csv, hypotheses_and_decision.json,
ranking_consistency.csv, anatomy_summary.csv, detector_by_stratum.csv, fusion_effects.csv,
controls_summary.csv, sensitivity.csv
"""
import itertools, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa

A = RES / "analysis"; A.mkdir(parents=True, exist_ok=True)
m = pd.read_csv(RES / "stage3" / "image_metrics.csv")
m["fusion"] = m.fusion.fillna("")
SPECS = sorted(m.specimen.unique())
OTHER = [c for c in CLASS_NAMES if c != TARGET]


def macro(d, col):
    return d.groupby("specimen")[col].mean().reindex(SPECS)


# ------------------------------------------------------------------ primary table
base = m[(m.control == "none") & (m.fusion == "")]
rows = []
for (cfg, est, setting, view), d in base.groupby(["config", "est", "setting", "view"]):
    r = dict(config=cfg, est=est, setting=setting, view=view)
    for col in ("block_mae_pp", "pooled_abs_err_pp", "iou", "bal_acc"):
        s = macro(d, col)
        r[f"{col}_macro"] = s.mean()
        for sp in SPECS:
            r[f"{col}_{sp}"] = s[sp]
    rows.append(r)
primary = pd.DataFrame(rows)
primary.to_csv(A / "primary_by_view.csv", index=False)

# ------------------------------------------------------------------ decomposition per ROI
W = base[base.config.str.startswith("within_g32")].set_index(["est", "roi", "view"])
L = base[base.setting == "loso"].set_index(["est", "roi", "view"])
dec = []
for est in ("otsu", "fitted", "rf"):
    for (e, roi, view), w in W.loc[[est]].iterrows():
        l = L.loc[(est, roi, view)]
        dec.append(dict(est=est, roi=roi, specimen=w.specimen, kind=w.kind, etchant=w.etchant, view=view,
                        within_block_mae=w.block_mae_pp, loso_block_mae=l.block_mae_pp,
                        gap_block=l.block_mae_pp - w.block_mae_pp,
                        within_pooled=w.pooled_abs_err_pp, loso_pooled=l.pooled_abs_err_pp,
                        within_iou=w.iou, loso_iou=l.iou, f_ref=w.f_ref))
dec = pd.DataFrame(dec)
dec.to_csv(A / "per_roi_decomposition.csv", index=False)

# ------------------------------------------------------------------ hypotheses (RF)
rf = dec[dec.est == "rf"]
spread = rf.groupby("roi").within_block_mae.agg(lambda s: s.max() - s.min())
best_view_spec = rf.groupby(["specimen", "view"]).within_block_mae.mean().unstack().idxmin(axis=1)
h_info_spread_n = int((spread >= 5).sum())
h_info_bestview_consistent = int(best_view_spec.value_counts().max())
H = dict(
    H_info=dict(n_regions_spread_ge_5pp=h_info_spread_n, needed=9,
                spread_by_roi=spread.round(3).to_dict(),
                best_view_by_specimen=best_view_spec.to_dict(),
                max_specimens_sharing_best_view=h_info_bestview_consistent,
                supported=bool(h_info_spread_n >= 9 and h_info_bestview_consistent >= 2)),
    H_transfer=dict(median_gap_pp=float(rf.gap_block.median()), median_spread_pp=float(spread.median()),
                    n_cells_gap_ge_10=int((rf.gap_block >= 10).sum()), n_cells=int(len(rf)),
                    supported=bool(rf.gap_block.median() >= 10 and spread.median() < 2)),
)
# gap per estimator (descriptive)
H["gap_median_by_est"] = dec.groupby("est").gap_block.median().round(3).to_dict()
H["gap_median_by_est_view"] = dec.groupby(["est", "view"]).gap_block.median().round(3).unstack().to_dict()

# ------------------------------------------------------------------ Stage 6 decision criteria (RF, LOSO)
lrf = m[(m.setting == "loso") & (m.est == "rf") & (m.control == "none")].copy()
lrf["cand"] = np.where(lrf.fusion != "", lrf.fusion, lrf.view)
piv = lrf.pivot_table(index=["roi", "specimen"], columns="cand", values="block_mae_pp").reset_index()
tm_loso = m[m.config == "loso_trainmean"].set_index("roi").block_mae_pp
crit = {}
for cand in ("bse_high", "se_low", "se_high", "bse_low+se_low", "bse_low+bse_high", "bse_high+se_high"):
    imp = piv["bse_low"] - piv[cand]                     # positive = improvement over bse_low
    by_spec = imp.groupby(piv.specimen).mean()
    final = piv.set_index("roi")[cand]
    spec_below_tm = int((final.groupby(piv.set_index("roi").specimen).mean() <
                         tm_loso.groupby(m[m.config == "loso_trainmean"].set_index("roi").specimen).mean()).sum())
    crit[cand] = dict(n_regions_improve_ge_5pp=int((imp >= 5).sum()), n_regions_worse=int((imp < 0).sum()),
                      mean_improvement_by_specimen=by_spec.round(3).to_dict(),
                      same_direction_all_specimens=bool((by_spec > 0).all() or (by_spec < 0).all()),
                      specimens_below_no_image_control=spec_below_tm,
                      criterion_b=bool((imp >= 5).sum() >= 8 and (by_spec > 0).all()))
dup = piv["bse_low"] - piv["bse_low+bse_low"]
crit["duplicate_control_bse_low+bse_low"] = dict(n_regions_improve_ge_5pp=int((dup >= 5).sum()),
                                                 mean_improvement=float(dup.mean()))
any_b = [c for c, v in crit.items() if isinstance(v, dict) and v.get("criterion_b")]
decision = dict(a_H_info=H["H_info"]["supported"], b_candidates_passing=any_b,
                c_duplicate_reproduces=bool((dup >= 5).sum() >= 8),
                d_checked_for=any_b,
                develop_policy=bool(H["H_info"]["supported"] and len(any_b) > 0 and not (dup >= 5).sum() >= 8 and
                                    any(crit[c]["specimens_below_no_image_control"] >= 2 for c in any_b)))
save_json(dict(hypotheses=H, stage6_criteria=crit, decision=decision), A / "hypotheses_and_decision.json")

# ------------------------------------------------------------------ ranking consistency across estimators
def kendall(a, b):
    n, s = len(a), 0
    for i, j in itertools.combinations(range(n), 2):
        s += np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
    return s / (n * (n - 1) / 2)

rk = []
for setting, col in (("within", "within_block_mae"), ("loso", "loso_block_mae")):
    for roi, d in dec.groupby("roi"):
        p = d.pivot_table(index="view", columns="est", values=col).reindex(list(VIEWS))
        for e1, e2 in (("otsu", "fitted"), ("otsu", "rf"), ("fitted", "rf")):
            rk.append(dict(setting=setting, roi=roi, pair=f"{e1}-{e2}", kendall_tau=kendall(p[e1].values, p[e2].values),
                           best_view_e1=p[e1].idxmin(), best_view_e2=p[e2].idxmin()))
pd.DataFrame(rk).to_csv(A / "ranking_consistency.csv", index=False)

# ------------------------------------------------------------------ error anatomy
an = base[base.est != "trainmean"].copy()
an["fp_other_phase_pp"] = an[[f"fp_pp_{c}" for c in OTHER]].sum(axis=1)
cols = ["fp_pp", "fn_pp", "fp_frac_band3", "fn_frac_band3"] + [f"fp_pp_{c}" for c in OTHER]
anat = an.groupby(["setting", "est", "view"])[cols].mean().reset_index()
anat.to_csv(A / "anatomy_summary.csv", index=False)
an[["config", "setting", "est", "roi", "specimen", "view"] + cols].to_csv(A / "anatomy_per_image.csv", index=False)

# ------------------------------------------------------------------ detector effect by etchant / scale (RF, paired within ROI)
dr = []
for setting, col in (("within", "within_block_mae"), ("loso", "loso_block_mae")):
    for dwell in ("low", "high"):
        p = rf.pivot_table(index=["roi", "specimen", "kind", "etchant"], columns="view", values=col).reset_index()
        p["se_minus_bse"] = p[f"se_{dwell}"] - p[f"bse_{dwell}"]
        p["high_minus_low_bse"] = p["bse_high"] - p["bse_low"]
        for strat in ("etchant", "kind"):
            for lvl, d in p.groupby(strat):
                dr.append(dict(setting=setting, dwell=dwell, stratum=strat, level=lvl, n_regions=len(d),
                               mean_se_minus_bse=d.se_minus_bse.mean(), n_se_better=int((d.se_minus_bse < 0).sum()),
                               mean_high_minus_low_bse=d.high_minus_low_bse.mean()))
pd.DataFrame(dr).to_csv(A / "detector_by_stratum.csv", index=False)

# ------------------------------------------------------------------ fusion effects with duplicated-input control
fe = []
for setting in ("within", "loso"):
    d = m[(m.setting == setting) & (m.est == "rf") & (m.control == "none") & ((m.guard == 32) | (m.guard == -1))].copy()
    d["cand"] = np.where(d.fusion != "", d.fusion, d.view)
    p = d.pivot_table(index=["roi", "specimen"], columns="cand", values="block_mae_pp").reset_index()
    for fus, single, dupc in (("bse_low+se_low", "bse_low", "bse_low+bse_low"),
                              ("bse_high+se_high", "bse_high", "bse_high+bse_high"),
                              ("bse_low+bse_high", "bse_low", "bse_low+bse_low")):
        gain = p[single] - p[fus]; gdup = p[single] - p[dupc]
        for sp, idx in list(p.groupby("specimen").groups.items()) + [("ALL", p.index)]:
            fe.append(dict(setting=setting, fusion=fus, reference_single=single, duplicate_control=dupc, specimen=sp,
                           mean_gain_fusion_pp=gain.loc[idx].mean(), mean_gain_duplicate_pp=gdup.loc[idx].mean(),
                           n_regions_fusion_better=int((gain.loc[idx] > 0).sum()), n_regions=len(idx)))
pd.DataFrame(fe).to_csv(A / "fusion_effects.csv", index=False)

# ------------------------------------------------------------------ controls summary
cs = []
for (cfg, view), d in m[(m.est == "rf") & (m.fusion == "") & ((m.guard == 32) | (m.guard == -1))].groupby(["config", "view"]):
    cs.append(dict(config=cfg, view=view, block_mae_macro=macro(d, "block_mae_pp").mean(),
                   pooled_macro=macro(d, "pooled_abs_err_pp").mean(), iou_macro=macro(d, "iou").mean(),
                   bal_acc_macro=macro(d, "bal_acc").mean()))
for cfg in ("within_g32_trainmean", "loso_trainmean"):
    d = m[m.config == cfg]
    cs.append(dict(config=cfg, view="none", block_mae_macro=macro(d, "block_mae_pp").mean(),
                   pooled_macro=macro(d, "pooled_abs_err_pp").mean(), iou_macro=np.nan, bal_acc_macro=np.nan))
pd.DataFrame(cs).to_csv(A / "controls_summary.csv", index=False)

# ------------------------------------------------------------------ sensitivity: guard, boundary exclusion, registration exclusion
se = []
for g in (0, 32, 64):
    d = m[(m.config == f"within_g{g}_rf")]
    for view, dv in d.groupby("view"):
        se.append(dict(analysis="guard_band", level=g, setting="within", est="rf", view=view,
                       block_mae_macro=macro(dv, "block_mae_pp").mean(), iou_macro=macro(dv, "iou").mean()))
for cfg in ("within_g32_rf", "loso_rf", "within_g32_otsu", "loso_otsu"):
    d = m[m.config == cfg]
    for view, dv in d.groupby("view"):
        for k, col in ((0, "block_mae_pp"), (3, "block_mae_ex3_pp"), (8, "block_mae_ex8_pp")):
            se.append(dict(analysis="boundary_exclusion", level=k, setting=dv.setting.iloc[0], est=dv.est.iloc[0],
                           view=view, block_mae_macro=macro(dv, col).mean()))
        dx = dv[~dv.roi.isin(["AsCast_Overview_Nital", "Q980_0h_WC_Overview_Nital"])]
        se.append(dict(analysis="registration_exclusion_2_flagged_rois", level=1, setting=dv.setting.iloc[0],
                       est=dv.est.iloc[0], view=view, block_mae_macro=macro(dx, "block_mae_pp").mean(),
                       iou_macro=macro(dx, "iou").mean()))
pd.DataFrame(se).to_csv(A / "sensitivity.csv", index=False)
print(pd.Series(H["H_info"]).to_string()); print(pd.Series(H["H_transfer"]).to_string()); print(decision)
