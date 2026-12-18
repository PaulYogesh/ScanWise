"""One fixed view-specific threshold/polarity estimator trained for fraction MAE."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


VIEWS = ("bse_low", "bse_high")
THRESHOLDS = tuple(float(x) for x in np.linspace(0.1, 0.9, 17))
POLARITIES = (True, False)  # bright target first; deterministic tie order


def normalize(image):
    a = np.asarray(image, dtype=float)
    lo, hi = np.percentile(a, [1, 99])
    return np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)


def fraction(image, threshold, bright):
    return float(((normalize(image) > threshold) == bright).mean())


def fit_view(train, image_loader, label_loader, view):
    """Only declared training ROIs can be loaded; equal ROI weights."""
    assert view in VIEWS and len(train) == 8
    assert len({r["roi"] for r in train}) == 8
    assert len({r["specimen"] for r in train}) == 2
    pairs = [(normalize(image_loader(r["roi"], view)), float(label_loader(r["roi"]).mean()))
             for r in train]
    candidates = []
    for threshold in THRESHOLDS:
        for bright in POLARITIES:
            mae = float(np.mean([abs(float(((image > threshold) == bright).mean()) - truth)
                                 for image, truth in pairs]))
            candidates.append((mae, threshold, bright))
    # First candidate wins exact ties: threshold ascending, bright before dark.
    index = min(range(len(candidates)), key=lambda i: candidates[i][0])
    return candidates[index]


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(starter, out):
    sys.path.insert(0, str(starter / "src"))
    from reliable_sem.core import Dataset

    dataset = Dataset(starter / "data/processed")
    assert not dataset.synthetic and len(dataset.regions) == 12
    baseline_path = starter / "results/public_otsu/roi_results.csv"
    with baseline_path.open(newline="") as handle:
        controls = {(r["roi"], r["policy"]): r for r in csv.DictReader(handle)}
    rows, folds = [], []
    for held_out, train, test in dataset.folds():
        assert len(train) == 8 and len(test) == 4
        assert {r["specimen"] for r in test} == {held_out}
        assert held_out not in {r["specimen"] for r in train}
        allowed = {r["roi"] for r in train}

        def train_image(roi, view):
            assert roi in allowed and view in VIEWS
            return dataset.image(roi, view)

        def train_label(roi):
            assert roi in allowed
            return dataset.label(roi)

        params = {view: fit_view(train, train_image, train_label, view) for view in VIEWS}
        folds.append(dict(held_out=held_out, train_specimens=sorted({r["specimen"] for r in train}),
                          low_threshold=params["bse_low"][1], low_bright=params["bse_low"][2],
                          low_train_mae_pp=100 * params["bse_low"][0],
                          high_threshold=params["bse_high"][1], high_bright=params["bse_high"][2],
                          high_train_mae_pp=100 * params["bse_high"][0]))
        # Complete all test predictions before reading any held-out label.
        predictions = {}
        for r in test:
            predictions[r["roi"]] = {
                view: fraction(dataset.image(r["roi"], view), params[view][1], params[view][2])
                for view in VIEWS
            }
        train_mean = float(np.mean([train_label(r["roi"]).mean() for r in train]))
        for r in test:
            roi = r["roi"]
            truth = float(dataset.label(roi).mean())  # evaluator only
            low, high = predictions[roi]["bse_low"], predictions[roi]["bse_high"]
            low_control = controls[roi, "always_low"]
            high_control = controls[roi, "always_high"]
            mean_control = controls[roi, "training_mean"]
            assert all(x["specimen"] == held_out for x in
                       (low_control, high_control, mean_control))
            assert all(abs(float(x["reference_fraction"]) - truth) < 1e-12 for x in
                       (low_control, high_control, mean_control))
            assert abs(float(mean_control["prediction_fraction"]) - train_mean) < 1e-12
            row = dict(specimen=held_out, roi=roi, scale=roi.split("_")[-2],
                       etchant=roi.split("_")[-1], reference_pct=100 * truth)
            for name, pred in (("new_low", low), ("new_high", high),
                               ("otsu_low", float(low_control["prediction_fraction"])),
                               ("otsu_high", float(high_control["prediction_fraction"])),
                               ("training_mean", train_mean)):
                row[f"{name}_pct"] = 100 * pred
                row[f"{name}_signed_pp"] = 100 * (pred - truth)
                row[f"{name}_abs_pp"] = abs(row[f"{name}_signed_pp"])
            rows.append(row)
    assert len(rows) == 12 and len(folds) == 3
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "per_region.csv", rows)
    write_csv(out / "fold_parameters.csv", folds)
    summary = []
    names = ("new_low", "new_high", "otsu_low", "otsu_high", "training_mean")
    for specimen in sorted({r["specimen"] for r in rows}):
        group = [r for r in rows if r["specimen"] == specimen]
        summary.append(dict(specimen=specimen, n=len(group),
                            **{f"{name}_mae_pp": float(np.mean([r[f"{name}_abs_pp"] for r in group]))
                               for name in names}))
    write_csv(out / "per_specimen.csv", summary)
    macro = {f"{name}_mae_pp": float(np.mean([r[f"{name}_mae_pp"] for r in summary]))
             for name in names}
    (out / "summary.json").write_text(json.dumps({"n_regions": 12, "n_specimens": 3,
                                                   "metric": "fraction MAE in percentage points",
                                                   "macro": macro}, indent=2) + "\n")
    print(json.dumps(macro, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--starter", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.starter.resolve(), a.out)


if __name__ == "__main__":
    main()
