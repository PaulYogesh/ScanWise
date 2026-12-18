"""Independent saved-CSV arithmetic and control audit; no estimator code imported."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path


NAMES = ("new_low", "new_high", "otsu_low", "otsu_high", "training_mean")
FROZEN_HASH = "687b25855370060ee8ca690004bfb52a4af651c7d402ebc662f0f2a68280fc41"


def load(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def mean(values):
    return sum(values) / len(values)


def close(actual, expected):
    assert abs(actual - expected) <= 1e-8, (actual, expected)


def run(starter, out):
    script = Path(__file__).with_name("fraction_mae_estimator.py")
    assert hashlib.sha256(script.read_bytes()).hexdigest() == FROZEN_HASH
    rows = load(out / "per_region.csv")
    specimens = load(out / "per_specimen.csv")
    folds = load(out / "fold_parameters.csv")
    summary = json.loads((out / "summary.json").read_text())
    assert len(rows) == 12 and len(specimens) == len(folds) == 3
    assert len({r["roi"] for r in rows}) == 12
    group = defaultdict(list)
    for r in rows:
        group[r["specimen"]].append(r)
        assert r["roi"].startswith(r["specimen"] + "_")
        assert r["scale"] in ("Detail", "Overview")
        assert r["etchant"] in ("Nital", "Vilella")
        truth = float(r["reference_pct"])
        for name in NAMES:
            signed = float(r[f"{name}_pct"]) - truth
            close(float(r[f"{name}_signed_pp"]), signed)
            close(float(r[f"{name}_abs_pp"]), abs(signed))
            assert 0 <= float(r[f"{name}_pct"]) <= 100
    assert len(group) == 3 and all(len(g) == 4 for g in group.values())
    assert all(len({(r["scale"], r["etchant"]) for r in g}) == 4 for g in group.values())
    assert {r["held_out"] for r in folds} == set(group)
    for fold in folds:
        train = fold["train_specimens"]
        assert fold["held_out"] not in train
        for view in ("low", "high"):
            threshold = float(fold[f"{view}_threshold"])
            assert min(abs(threshold - (0.1 + .05 * i)) for i in range(17)) < 1e-12
            assert fold[f"{view}_bright"] in ("True", "False")
            assert float(fold[f"{view}_train_mae_pp"]) >= 0
    by_name = {r["specimen"]: r for r in specimens}
    assert set(by_name) == set(group)
    for specimen, g in group.items():
        assert int(by_name[specimen]["n"]) == 4
        for name in NAMES:
            close(float(by_name[specimen][f"{name}_mae_pp"]),
                  mean([float(r[f"{name}_abs_pp"]) for r in g]))
    for name in NAMES:
        close(summary["macro"][f"{name}_mae_pp"],
              mean([float(s[f"{name}_mae_pp"]) for s in specimens]))
    controls = {(r["roi"], r["policy"]): r for r in load(starter / "results/public_otsu/roi_results.csv")}
    for r in rows:
        for name, policy in (("otsu_low", "always_low"), ("otsu_high", "always_high"),
                             ("training_mean", "training_mean")):
            control = controls[r["roi"], policy]
            close(float(r[f"{name}_pct"]), 100 * float(control["prediction_fraction"]))
            close(float(r[f"{name}_abs_pp"]), float(control["error_pp"]))
    (out / "audit.json").write_text(json.dumps({
        "status": "passed", "source_sha256": FROZEN_HASH,
        "checked_regions": 12, "checked_specimens": 3,
        "checked_control_rows": 36,
        "macro_recomputed_pp": {name: mean([float(s[f"{name}_mae_pp"]) for s in specimens])
                                 for name in NAMES}}, indent=2) + "\n")
    print("Audit passed: 12 regions, 3 folds, 36 control rows; frozen source hash unchanged")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--starter", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.starter, a.out)


if __name__ == "__main__":
    main()
