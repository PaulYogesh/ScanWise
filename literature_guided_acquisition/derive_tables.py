"""Descriptive tables from frozen CSVs; no model or policy selection."""

import csv
import itertools
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"


def load(name):
    with (RES / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def save(name, rows):
    with (RES / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    measurement = load("measurement_per_roi.csv")
    groups = defaultdict(list)
    for r in measurement:
        groups[r["model"], r["view"], r["fraction_kind"], r["specimen"]].append(r)
    per_spec = []
    for (model, view, kind, specimen), group in sorted(groups.items()):
        assert len(group) == 4
        per_spec.append({"model": model, "view": view, "fraction_kind": kind,
                         "specimen": specimen, "n": 4,
                         "mae_pp": np.mean([float(r["abs_pp"]) for r in group]),
                         "signed_pp": np.mean([float(r["signed_pp"]) for r in group]),
                         "block_mae_pp": np.mean([float(r["block_mae_pp"]) for r in group]),
                         "iou": np.mean([float(r["iou"]) for r in group]) if kind == "hard" else ""})
    save("measurement_per_specimen.csv", per_spec)
    subsets = load("random_subsets.csv")
    specs = sorted({r["specimen"] for r in subsets})
    policies = load("budget_curve.csv")
    macro = []
    tails = []
    for k in range(5):
        choices = [[r for r in subsets if r["specimen"] == spec and int(r["k"]) == k] for spec in specs]
        for i, combo in enumerate(itertools.product(*choices)):
            macro.append({"k": k, "combination_id": i,
                          "subsets": "|".join(r["subset"] for r in combo),
                          "mae_pp": np.mean([float(r["mae_pp"]) for r in combo]),
                          "cost_he_per_roi": np.mean([float(r["cost_he_per_roi"]) for r in combo])})
        dist = np.array([float(r["mae_pp"]) for r in macro if r["k"] == k])
        for p in (r for r in policies if int(r["k"]) == k):
            v = float(p["mae_pp"])
            tails.append({"policy": p["policy"], "k": k, "n_random_combinations": len(dist),
                          "fraction_random_at_or_below_policy": float(np.mean(dist <= v + 1e-10)),
                          "count_random_at_or_below_policy": int(np.sum(dist <= v + 1e-10))})
    assert len(macro) == 346
    save("random_macro_distribution.csv", macro)
    save("random_tail_descriptive.csv", tails)


if __name__ == "__main__":
    main()
