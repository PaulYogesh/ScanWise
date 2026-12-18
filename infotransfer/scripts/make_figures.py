"""Figures for the information-vs-transfer study. Image panels derive from the CC BY 4.0 HCCI dataset
(Bachmann, Stiefel, Müller, Mücklich; doi:10.5281/zenodo.21931379); crop and normalisation are changes."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8})
FIG.mkdir(exist_ok=True)
S1, S3, A = RES / "stage1", RES / "stage3", RES / "analysis"
m = pd.read_csv(S3 / "image_metrics.csv"); m["fusion"] = m.fusion.fillna("")
SPECS = ["AsCast", "Q980_0h_WC", "Q980_9h_AC"]
SCOL = {"AsCast": "#1b9e77", "Q980_0h_WC": "#d95f02", "Q980_9h_AC": "#7570b3"}
VL = {"bse_low": "BSE low", "bse_high": "BSE high", "se_low": "SE low", "se_high": "SE high"}
short = lambda r: r.replace("Q980_0h_WC", "Q0h").replace("Q980_9h_AC", "Q9h").replace("AsCast", "AC") \
    .replace("_Detail", " D").replace("_Overview", " O").replace("_Nital", " Nit").replace("_Vilella", " Vil")

# ---------------------------------------------------------------- Fig 1: data audit
ref = pd.read_csv(S1 / "reference_fractions.csv"); rep = pd.read_csv(S1 / "representativity.csv")
ov = pd.read_csv(S1 / "overlap_tests.csv")
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.6, 1]))
rr = ref.merge(rep, on="roi").reset_index(drop=True)
x = np.arange(len(rr))
for i, r in rr.iterrows():
    ax[0].plot([i, i], [100 * r.f_window_min, 100 * r.f_window_max], color="0.75", lw=4, solid_capstyle="butt")
    ax[0].plot(i, 100 * r.f_window_mean, "_", color="0.3", ms=10)
ax[0].scatter(x, 100 * rr.f_raw_crop, c=[SCOL[s] for s in rr.specimen], s=28, zorder=3, label="1024² challenge crop")
ax[0].scatter(x, 100 * rr.f_raw_fullframe, marker="D", facecolor="none", edgecolor="k", s=18, zorder=3, label="full registered frame")
ax[0].set_xticks(x); ax[0].set_xticklabels([short(r) for r in rr.roi], rotation=60, ha="right")
ax[0].set_ylabel("Eutectic-carbide area fraction (%)")
ax[0].set_title("a  Reference fraction depends on the sampled window")
ax[0].legend(fontsize=6.5, loc="upper right", frameon=False)
ax[0].text(0.01, 0.02, "grey bar: range of all 1024² windows in the frame (stride 128); dash: their mean",
           transform=ax[0].transAxes, fontsize=6)
d = ov[ov.test == "detail_in_overview"].copy()
d["group"] = np.select([d.matched, d.same_specimen], ["same specimen,\nsame etchant", "same specimen,\nother etchant"], "other\nspecimen")
o2 = ov[ov.test == "overview_vs_overview"].copy()
o2["group"] = np.where(o2.matched, "Overview Nital vs\nVilella, same spec.", "Overview vs\nother specimen")
groups = ["same specimen,\nsame etchant", "same specimen,\nother etchant", "other\nspecimen", "Overview Nital vs\nVilella, same spec.", "Overview vs\nother specimen"]
allg = pd.concat([d, o2])
for k, g in enumerate(groups):
    v = allg[allg.group == g].max_ncc.values
    ax[1].scatter(np.full(len(v), k) + np.random.default_rng(k).uniform(-0.15, 0.15, len(v)), v, s=12,
                  color="k" if k in (0, 1, 3) else "0.6")
ax[1].set_xticks(range(len(groups))); ax[1].set_xticklabels(groups, rotation=60, ha="right", fontsize=6.5)
ax[1].set_ylabel("max NCC of carbide masks"); ax[1].set_ylim(0, 1.02)
ax[1].set_title("b  Detail fields nest in Overview")
ax[1].axvline(2.5, color="0.8", lw=0.8)
fig.tight_layout(); fig.savefig(FIG / "fig1_data_audit.png", dpi=220); plt.close(fig)

# ---------------------------------------------------------------- Fig 2: within vs LOSO by estimator and view
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
tmL = m[m.config == "loso_trainmean"].groupby("specimen").block_mae_pp.mean().mean()
tmW = m[m.config == "within_g32_trainmean"].groupby("specimen").block_mae_pp.mean().mean()
for ax, est, title in zip(axs, ("otsu", "fitted", "rf"), ("Otsu (unsupervised threshold)", "Fitted threshold", "Random forest")):
    for vi, v in enumerate(VIEWS):
        w = m[(m.config == f"within_g32_{est}") & (m.view == v)].set_index("roi")
        l = m[(m.config == f"loso_{est}") & (m.view == v)].set_index("roi")
        for roi in w.index:
            ax.plot([vi - 0.17, vi + 0.17], [w.loc[roi, "block_mae_pp"], l.loc[roi, "block_mae_pp"]], color=SCOL[w.loc[roi, "specimen"]], lw=0.6, alpha=0.55)
        wm = w.groupby("specimen").block_mae_pp.mean().mean(); lm = l.groupby("specimen").block_mae_pp.mean().mean()
        ax.plot(vi - 0.17, wm, "o", color="k", ms=5, zorder=4); ax.plot(vi + 0.17, lm, "s", color="crimson", ms=5, zorder=4)
    ax.axhline(tmL, color="crimson", ls=":", lw=1); ax.axhline(tmW, color="k", ls=":", lw=1)
    ax.set_xticks(range(4)); ax.set_xticklabels([VL[v] for v in VIEWS], rotation=30)
    ax.set_title(title)
axs[0].set_ylabel("Block-level MAE (pp)")
axs[0].plot([], [], "o", color="k", label="within-image (g=32), specimen macro")
axs[0].plot([], [], "s", color="crimson", label="leave-one-specimen-out, macro")
axs[0].plot([], [], ":", color="crimson", label="no-image control (LOSO)")
axs[0].plot([], [], ":", color="k", label="no-image control (within)")
for s in SPECS:
    axs[0].plot([], [], color=SCOL[s], lw=0.8, label=f"region pair, {s}")
axs[0].legend(fontsize=5.5, loc="upper left", frameon=False)
fig.tight_layout(); fig.savefig(FIG / "fig2_within_vs_loso.png", dpi=220); plt.close(fig)

# ---------------------------------------------------------------- Fig 3: per-region RF heatmaps + worst-case example
rf = pd.read_csv(A / "per_roi_decomposition.csv"); rf = rf[rf.est == "rf"]
fig = plt.figure(figsize=(7.4, 3.4))
gs = fig.add_gridspec(1, 6, width_ratios=[1.0, 1.0, 0.08, 1.15, 1.15, 1.15], wspace=0.30)
rois = sorted(rf.roi.unique())
for k, (col, title) in enumerate((("within_block_mae", "RF within-image"), ("loso_block_mae", "RF LOSO"))):
    ax = fig.add_subplot(gs[k])
    M = rf.pivot_table(index="roi", columns="view", values=col).reindex(index=rois, columns=list(VIEWS))
    im = ax.imshow(M.values, cmap="magma_r", vmin=0, vmax=60, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M.values[i, j]:.0f}", ha="center", va="center", fontsize=5.5,
                    color="w" if M.values[i, j] > 35 else "k")
    ax.set_xticks(range(4)); ax.set_xticklabels([VL[v] for v in VIEWS], rotation=45, ha="right", fontsize=6)
    ax.set_yticks(range(len(rois))); ax.set_yticklabels([short(r) for r in rois] if k == 0 else [], fontsize=6)
    ax.set_title(title, fontsize=7.5)
cax = fig.add_subplot(gs[2]); cb = fig.colorbar(im, cax=cax); cb.set_label("block MAE (pp)", fontsize=7); cb.ax.tick_params(labelsize=6)
roi = "AsCast_Detail_Nital"
img = normalize(image(roi, "bse_low")); lab = label(roi)
def unpack(cfg, v):
    return np.unpackbits(np.load(S3 / "masks" / cfg / f"{roi}__{v}.npy"))[:1024 * 1024].reshape(1024, 1024).astype(bool)
for k, (arr, t) in enumerate(((None, "BSE low + reference\n(f = 62.0 %)"), (unpack("within_g32_rf", "bse_low"), "within-image RF\n(f̂ = 65.8 %)"),
                              (unpack("loso_rf", "bse_low"), "LOSO RF\n(f̂ = 2.5 %)"))):
    ax = fig.add_subplot(gs[3 + k])
    ax.imshow(img[::2, ::2], cmap="gray")
    edge = lab ^ ndi.binary_erosion(lab, iterations=5)
    if arr is None:
        ov_ = np.zeros((*edge.shape, 4)); ov_[edge] = (1, 0, 1, 1)
    else:
        ov_ = np.zeros((*arr.shape, 4)); ov_[arr] = (0, 1, 1, 0.45)
    ax.imshow(ov_[::2, ::2]); ax.set_axis_off(); ax.set_title(t, fontsize=6.5)
fig.text(0.50, 0.08, "AsCast Detail Nital (low BSE). Data: HCCI dataset, CC BY 4.0, Bachmann et al.; crop/normalisation changed.", fontsize=5)
fig.savefig(FIG / "fig3_per_region_and_example.png", dpi=220, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- Fig 4: error anatomy and controls
an = pd.read_csv(A / "anatomy_per_image.csv")
OTHER = [c for c in CLASS_NAMES if c != TARGET]
fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.3))
sub = an[an.est == "rf"]
grp = sub.groupby(["setting", "view"])[["fp_pp", "fn_pp", "fp_frac_band3", "fn_frac_band3"] + [f"fp_pp_{c}" for c in OTHER]].mean()
order = [(s, v) for s in ("within", "loso") for v in VIEWS]
lab_ = [f"{'W' if s=='within' else 'L'} {VL[v]}" for s, v in order]
bottom = np.zeros(len(order))
cols = ["#4575b4", "#91bfdb", "#fee090", "#fc8d59", "#d73027", "#999999"]
for c, col in zip(OTHER, cols):
    vals = np.array([grp.loc[o, f"fp_pp_{c}"] for o in order])
    ax[0].bar(range(len(order)), vals, bottom=bottom, color=col, label=c.replace("_", " ")); bottom += vals
ax[0].bar(range(len(order)), [-grp.loc[o, "fn_pp"] for o in order], color="0.25", label="missed carbide (FN)")
ax[0].axhline(0, color="k", lw=0.6)
ax[0].set_xticks(range(len(order))); ax[0].set_xticklabels(lab_, rotation=60, ha="right", fontsize=6)
ax[0].set_ylabel("% of crop pixels (FP up, FN down)"); ax[0].set_title("a  RF errors by phase")
h0, l0 = ax[0].get_legend_handles_labels()
ax[1].bar(np.arange(len(order)) - 0.2, [grp.loc[o, "fp_frac_band3"] for o in order], 0.4, label="FP", color="#d73027")
ax[1].bar(np.arange(len(order)) + 0.2, [grp.loc[o, "fn_frac_band3"] for o in order], 0.4, label="FN", color="0.3")
ax[1].set_xticks(range(len(order))); ax[1].set_xticklabels(lab_, rotation=60, ha="right", fontsize=6)
ax[1].set_ylabel("share of errors ≤ 3 px from boundary"); ax[1].set_title("b  Boundary share"); ax[1].legend(fontsize=6, frameon=False)
cs = pd.read_csv(A / "controls_summary.csv")
items = [("within_g32_rf", "RF within"), ("within_g32_rf_mismatch", "within, mismatched mask"), ("within_g32_rf_permpix", "within, permuted pixels"),
         ("loso_rf", "RF LOSO"), ("loso_rf_mismatch", "LOSO, mismatched"), ("loso_rf_permpix", "LOSO, permuted")]
for k, (cfg, nm) in enumerate(items):
    d = cs[cs.config == cfg]
    ax[2].scatter(d.iou_macro, d.pooled_macro, s=14, label=nm, marker="o" if "within" in cfg else "s",
                  color=["k", "#e08214", "#b2abd2"][k % 3])
for cfg, nm, mk in (("within_g32_trainmean", "no-image (within)", "x"), ("loso_trainmean", "no-image (LOSO)", "+")):
    d = cs[cs.config == cfg]; ax[2].scatter([0.0], d.pooled_macro, marker=mk, color="crimson", s=30, label=nm)
ax[2].set_xlabel("IoU (macro)"); ax[2].set_ylabel("pooled crop-fraction error (pp)")
ax[2].set_title("c  Controls (fraction vs IoU)"); ax[2].legend(fontsize=5, frameon=False, loc="upper right")
fig.legend(h0, l0, loc="lower center", ncol=4, fontsize=5.5, frameon=False)
fig.tight_layout(rect=(0, 0.12, 1, 1)); fig.savefig(FIG / "fig4_anatomy_controls.png", dpi=220); plt.close(fig)

# ---------------------------------------------------------------- Fig 5: does more information help under transfer?
lrf = m[(m.setting == "loso") & (m.est == "rf") & (m.control == "none")].copy()
lrf["cand"] = np.where(lrf.fusion != "", lrf.fusion, lrf.view)
wrf = m[(m.config.str.startswith("within_g32_rf")) & (m.control == "none")].copy()
wrf["cand"] = np.where(wrf.fusion != "", wrf.fusion, wrf.view)
cands = ["bse_high", "se_low", "se_high", "bse_low+se_low", "bse_low+bse_high", "bse_low+bse_low"]
names = ["BSE high", "SE low", "SE high", "BSE low+SE low", "BSE low+high", "dup. BSE low\n(control)"]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=False)
for ax, d, title in ((axs[0], wrf, "a  Within-image: gain vs BSE low"), (axs[1], lrf, "b  Leave-one-specimen-out: gain vs BSE low")):
    p = d.pivot_table(index=["roi", "specimen"], columns="cand", values="block_mae_pp").reset_index()
    for k, c in enumerate(cands):
        gain = p["bse_low"] - p[c]
        ax.scatter(np.full(len(p), k) + np.linspace(-0.2, 0.2, len(p)), gain, c=[SCOL[s] for s in p.specimen], s=10)
        ax.plot([k - 0.3, k + 0.3], [gain.mean()] * 2, color="k", lw=1.2)
    ax.axhline(0, color="k", lw=0.6); ax.axhline(5, color="0.5", ls="--", lw=0.7); ax.axhline(-5, color="0.5", ls="--", lw=0.7)
    ax.set_xticks(range(len(cands))); ax.set_xticklabels(names, rotation=40, ha="right", fontsize=6)
    ax.set_ylabel("block-MAE reduction (pp; >0 = better)"); ax.set_title(title)
for s in SPECS:
    axs[1].scatter([], [], color=SCOL[s], s=10, label=s)
axs[1].legend(fontsize=6, frameon=False)
fig.tight_layout(); fig.savefig(FIG / "fig5_additional_information.png", dpi=220); plt.close(fig)
print("figures written")
