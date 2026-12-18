"""Presentation only; reads frozen CSV outputs and does not change analysis."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)


def load(name):
    with (RES / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    summaries = load("measurement_summary.csv")
    curve = load("budget_curve.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), gridspec_kw={"width_ratios": [1, 1.25]})
    models = [("compact_prior", "Compact prior"), ("resnet_random_s11", "ResNet random"),
              ("resnet_micronet_s11", "MicroNet seed 11"),
              ("resnet_micronet_ensemble", "MicroNet ensemble")]
    x = np.arange(len(models))
    for j, view in enumerate(("bse_low", "bse_high")):
        vals = [float(next(r["macro_mae_pp"] for r in summaries if
                           (r["model"], r["view"], r["fraction_kind"]) == (m, view, "hard")))
                for m, _ in models]
        axes[0].bar(x + (j - .5) * .34, vals, width=.33, label=view.replace("bse_", "BSE "))
    axes[0].axhline(14.259, color="#555", ls=":", lw=1.5, label="Training mean")
    axes[0].set_xticks(x, [label for _, label in models], rotation=25, ha="right")
    axes[0].set_ylabel("Whole-image fraction MAE (pp)")
    axes[0].set_title("A. Measurement, hard masks")
    axes[0].legend(fontsize=7)
    sub = [r for r in curve if r["policy"] == "ensemble_uncertainty"]
    xx = [float(r["cost_he_per_roi"]) for r in sub]
    axes[1].fill_between(xx, [float(r["random_min_pp"]) for r in sub],
                         [float(r["random_max_pp"]) for r in sub], color="#aaa", alpha=.25,
                         label="Exact random range")
    axes[1].plot(xx, [float(r["random_median_pp"]) for r in sub], color="#666", ls="--", label="Random median")
    for policy, label, color in (("ensemble_uncertainty", "Ensemble disagreement", "#0b77a5"),
                                  ("direct_benefit", "Direct benefit", "#c74b35"),
                                  ("current_error", "Current error", "#9b69a5"),
                                  ("official_gate", "Official gate ranking", "#a8872d"),
                                  ("oracle_retrospective", "Label oracle", "#222")):
        rows = [r for r in curve if r["policy"] == policy]
        axes[1].plot([float(r["cost_he_per_roi"]) for r in rows],
                     [float(r["mae_pp"]) for r in rows], marker="o", ms=3, lw=1.5,
                     ls=":" if policy == "oracle_retrospective" else "-", color=color, label=label)
    axes[1].set_xlabel("Official proxy cost (high-view equivalents per ROI)")
    axes[1].set_ylabel("Whole-image fraction MAE (pp)")
    axes[1].set_title("B. Batch allocation, same ensemble estimator")
    axes[1].legend(fontsize=6, ncol=2)
    axes[1].grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(FIG / "measurement_and_allocation.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
