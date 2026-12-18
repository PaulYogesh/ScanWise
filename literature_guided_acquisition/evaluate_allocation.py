"""Frozen low-view-only batch rankings, exact random subsets, and retrospective oracle."""

import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
DATA = BASE / "starter/data/processed"
RES = ROOT / "results"
SPECS = ("AsCast", "Q980_0h_WC", "Q980_9h_AC")
FEATURES = ("fraction", "entropy", "rf_disagreement_pp", "contrast")
POLICIES = ("official_gate", "current_error", "ensemble_uncertainty", "direct_benefit")


def loadcsv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def writecsv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fraction(path):
    p = np.load(path, allow_pickle=False).astype(np.float32)
    t = torch.from_numpy(p)[None, None]
    q = F.interpolate(t, size=(1024, 1024), mode="bilinear", align_corners=False)[0, 0].numpy()
    return float((q >= .5).mean())


def entropy(path):
    p = np.clip(np.load(path, allow_pickle=False).astype(np.float32), 1e-6, 1 - 1e-6)
    return float(np.mean(-(p * np.log2(p) + (1 - p) * np.log2(1 - p))))


def ridge(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    center, scale = x.mean(0), np.maximum(x.std(0), 1e-6)
    z = np.column_stack((np.ones(len(x)), (x - center) / scale))
    penalty = np.diag([0, 10, 10, 10, 10])
    coef = np.linalg.solve(z.T @ z + penalty, z.T @ y)
    return center, scale, coef


def score(model, x):
    center, scale, coef = model
    return float(np.r_[1, (np.asarray(x) - center) / scale] @ coef)


def inner_training(outer, index, inner_rf):
    trains = [r for r in index if r["specimen"] != outer]
    assert len(trains) == 8
    candidates = list((RES / "models").glob(f"inner_outer_{outer}_*"))
    by_predict = {}
    for folder in candidates:
        meta = json.loads((folder / "run.json").read_text())
        assert meta["init"] == "micronet" and meta["seed"] == 11
        assert outer not in meta["train"] + meta["predict"]
        assert len(meta["train"]) == len(meta["predict"]) == 1
        by_predict[meta["predict"][0]] = folder
    assert set(by_predict) == {r["specimen"] for r in trains}
    x, err, benefit, details = [], [], [], []
    for r in trains:
        roi, spec = r["roi"], r["specimen"]
        folder = by_predict[spec]
        low_path = folder / "prob" / f"{roi}__bse_low.npy"
        high_path = folder / "prob" / f"{roi}__bse_high.npy"
        low, high = fraction(low_path), fraction(high_path)
        ref = float(np.load(DATA / "labels" / f"{roi}.npy", allow_pickle=False).mean())
        rf = inner_rf[outer, roi]
        feat = (low, entropy(low_path), 100 * abs(low - rf["f_rf"]), rf["con"])
        x.append(feat)
        err.append(100 * abs(low - ref))
        benefit.append(100 * (abs(low - ref) - abs(high - ref)))
        details.append({"outer": outer, "roi": roi, "train_specimen": spec,
                        "inner_model_train": json.loads((folder / "run.json").read_text())["train"][0],
                        "low_abs_pp": err[-1], "high_abs_pp": 100 * abs(high - ref),
                        "benefit_pp": benefit[-1]})
    return ridge(x, err), ridge(x, benefit), details


def main():
    index = json.loads((DATA / "index.json").read_text())["regions"]
    assert len(index) == 12
    signals = loadcsv(RES / "low_view_signals.csv")
    assert len(signals) == 12
    signal_by_roi = {r["roi"]: r for r in signals}
    # Select only allowed inner RF fields. Prior records include references, but these are not exposed as features.
    inner_rf = {(r["outer_fold"], r["roi"]): {"f_rf": float(r["f_rf"]), "con": float(r["con"])}
                for r in loadcsv(BASE / "adaptive_acquisition/results/records_inner.csv")
                if r["view"] == "bse_low"}
    outer_rf = {r["roi"]: float(r["f_rf"])
                for r in loadcsv(BASE / "adaptive_acquisition/results/records_outer.csv")
                if r["view"] == "bse_low"}
    assert len(inner_rf) == 24 and len(outer_rf) == 12
    scores, inner_details = [], []
    for outer in SPECS:
        error_model, benefit_model, details = inner_training(outer, index, inner_rf)
        inner_details.extend(details)
        for r in index:
            if r["specimen"] != outer:
                continue
            roi = r["roi"]
            s = signal_by_roi[roi]
            low_path = RES / "models" / f"outer_{outer}_micronet_s11" / "prob" / f"{roi}__bse_low.npy"
            f = fraction(low_path)
            feat = (f, entropy(low_path), 100 * abs(f - outer_rf[roi]), float(s["contrast"]))
            scores.append({"roi": roi, "specimen": outer,
                           "official_gate": float(s["official_gate_score_pp"]),
                           "current_error": score(error_model, feat),
                           "ensemble_uncertainty": float(s["ensemble_frac_sd_pp"]),
                           "direct_benefit": score(benefit_model, feat)})
    assert len(scores) == 12 and len(inner_details) == 24
    writecsv(RES / "policy_scores_no_labels.csv", scores)
    writecsv(RES / "inner_training_targets.csv", inner_details)
    # Evaluation boundary: held-out outcomes first loaded only after all scores are saved.
    measurements = loadcsv(RES / "measurement_per_roi.csv")
    chosen_model = "resnet_micronet_ensemble"
    lookup = {(r["roi"], r["view"]): r for r in measurements
              if r["model"] == chosen_model and r["fraction_kind"] == "hard"}
    assert len(lookup) == 24
    by_score = {r["roi"]: r for r in scores}
    random_rows, policy_rows, decision_rows = [], [], []
    per_spec_random = {}
    for spec in SPECS:
        group = sorted((r for r in index if r["specimen"] == spec), key=lambda r: r["roi"])
        assert len(group) == 4
        rois = [r["roi"] for r in group]
        low = np.array([float(lookup[roi, "bse_low"]["abs_pp"]) for roi in rois])
        high = np.array([float(lookup[roi, "bse_high"]["abs_pp"]) for roi in rois])
        base_cost = np.mean([r["views"]["bse_low"]["dwell_s"] / 1e-5 for r in group])
        for k in range(5):
            subsets = []
            for idx in itertools.combinations(range(4), k):
                selected = {rois[i] for i in idx}
                mae = float(np.mean([high[i] if rois[i] in selected else low[i] for i in range(4)]))
                subsets.append((mae, selected))
                random_rows.append({"specimen": spec, "k": k, "subset": ";".join(sorted(selected)),
                                    "mae_pp": mae, "cost_he_per_roi": base_cost + k / 4})
            per_spec_random[spec, k] = sorted(mae for mae, _ in subsets)
            oracle = min(subsets, key=lambda x: (x[0], sorted(x[1])))[1]
            choices = {"oracle_retrospective": oracle}
            for policy in POLICIES:
                ranked = sorted(rois, key=lambda roi: (-float(by_score[roi][policy]), roi))
                choices[policy] = set(ranked[:k])
            for policy, selected in choices.items():
                rows = []
                for i, roi in enumerate(rois):
                    upgraded = roi in selected
                    view = "bse_high" if upgraded else "bse_low"
                    result = lookup[roi, view]
                    rows.append(float(result["abs_pp"]))
                    decision_rows.append({"policy": policy, "specimen": spec, "k": k, "roi": roi,
                                          "upgraded": int(upgraded), "view": view,
                                          "pred_fraction": result["prediction_fraction"],
                                          "reference_fraction": result["reference_fraction"],
                                          "signed_pp": result["signed_pp"], "abs_pp": result["abs_pp"],
                                          "cost_he": group[i]["views"]["bse_low"]["dwell_s"] / 1e-5 + int(upgraded)})
                policy_rows.append({"policy": policy, "specimen": spec, "k": k,
                                    "mae_pp": float(np.mean(rows)), "cost_he_per_roi": base_cost + k / 4,
                                    "subset": ";".join(sorted(selected))})
    writecsv(RES / "random_subsets.csv", random_rows)
    writecsv(RES / "policy_per_region.csv", decision_rows)
    writecsv(RES / "policy_per_specimen.csv", policy_rows)
    curve = []
    for k in range(5):
        random_macro = sorted(float(np.mean(vals)) for vals in itertools.product(
            *(per_spec_random[spec, k] for spec in SPECS)))
        assert len(random_macro) == len(per_spec_random[SPECS[0], k]) ** 3
        for policy in (*POLICIES, "oracle_retrospective"):
            group = [r for r in policy_rows if r["policy"] == policy and r["k"] == k]
            curve.append({"policy": policy, "k": k, "mae_pp": float(np.mean([r["mae_pp"] for r in group])),
                          "cost_he_per_roi": float(np.mean([r["cost_he_per_roi"] for r in group])),
                          "random_min_pp": random_macro[0], "random_median_pp": float(np.median(random_macro)),
                          "random_max_pp": random_macro[-1], "random_n": len(random_macro)})
    writecsv(RES / "budget_curve.csv", curve)
    # Descriptive signal associations, with explicit 12-ROI denominator and no calibration claim.
    associations = []
    lows = {roi: lookup[roi, "bse_low"] for roi in by_score}
    highs = {roi: lookup[roi, "bse_high"] for roi in by_score}
    for field in ("ensemble_frac_sd_pp", "pixel_prob_variance", "tta_sd_pp", "entropy",
                  "rf_disagreement_pp", "domain_distance"):
        x = [float(signal_by_roi[r][field]) for r in sorted(by_score)]
        targets = {"abs_low_error_pp": [float(lows[r]["abs_pp"]) for r in sorted(by_score)],
                   "violation_gt5": [float(lows[r]["abs_pp"]) > 5 for r in sorted(by_score)],
                   "benefit_pp": [float(lows[r]["abs_pp"]) - float(highs[r]["abs_pp"]) for r in sorted(by_score)]}
        for name, y in targets.items():
            rho = spearmanr(x, y).statistic
            associations.append({"signal": field, "target": name, "n_regions": 12,
                                 "spearman_rho": "" if not np.isfinite(rho) else float(rho)})
    writecsv(RES / "signal_associations.csv", associations)
    print("saved exact batch curves; 48 specimen subsets,", len(decision_rows), "decision rows")


if __name__ == "__main__":
    main()
