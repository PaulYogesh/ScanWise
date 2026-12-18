"""Independent standard-library recalculation from saved per-region CSV."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def mean(values):
    return sum(values) / len(values)


def close(actual, expected):
    assert abs(actual - expected) < 1e-8, (actual, expected)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--starter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    paired = rows(args.out / "per_region.csv")
    specimen = rows(args.out / "per_specimen.csv")
    assert len(paired) == 24 and len(specimen) == 6
    assert len({(r["method"], r["roi"]) for r in paired}) == 24
    for r in paired:
        close(float(r["low_signed_pp"]), float(r["low_pct"]) - float(r["reference_pct"]))
        close(float(r["high_signed_pp"]), float(r["high_pct"]) - float(r["reference_pct"]))
        close(float(r["low_abs_pp"]), abs(float(r["low_signed_pp"])))
        close(float(r["high_abs_pp"]), abs(float(r["high_signed_pp"])))
        close(float(r["benefit_pp"]), float(r["low_abs_pp"]) - float(r["high_abs_pp"]))
    for s in specimen:
        group = [r for r in paired if r["method"] == s["method"] and r["specimen"] == s["specimen"]]
        assert len(group) == 4
        for field, column in (("low_mae_pp", "low_abs_pp"), ("high_mae_pp", "high_abs_pp"),
                              ("mean_mae_pp", "mean_abs_pp"), ("mean_benefit_pp", "benefit_pp")):
            close(float(s[field]), mean([float(r[column]) for r in group]))
        close(float(s["oracle_mae_pp"]), mean([min(float(r["low_abs_pp"]), float(r["high_abs_pp"])) for r in group]))
        assert int(s["helpful_count"]) == sum(float(r["benefit_pp"]) > 0 for r in group)
    verified = {}
    for method, folder in (("fitted", "public_fitted"), ("otsu", "public_otsu")):
        baseline = rows(args.starter / "results" / folder / "roi_results.csv")
        summary = json.loads((args.starter / "results" / folder / "summary.json").read_text())
        assert summary["method"] == method and len(baseline) == 72
        for policy, published in summary["policies"].items():
            selected = [r for r in baseline if r["policy"] == policy]
            assert len(selected) == 12
            groups = defaultdict(list)
            for r in selected:
                groups[r["specimen"]].append(r)
                close(float(r["error_pp"]), 100 * abs(float(r["prediction_fraction"]) - float(r["reference_fraction"])))
            assert len(groups) == 3 and all(len(g) == 4 for g in groups.values())
            # Starter summary conditions MAE on accepted regions; an empty fold is skipped.
            per_fold = []
            for name, group in sorted(groups.items()):
                accepted = [r for r in group if r["accepted"] == "True"]
                stats = next(s for s in published["per_specimen"] if s["specimen"] == name)
                close(stats["coverage"], len(accepted) / 4)
                close(stats["cost_proxy"], mean([float(r["cost_proxy"]) for r in group]))
                if accepted:
                    close(stats["mae_pp"], mean([float(r["error_pp"]) for r in accepted]))
                    close(stats["wrong_stop_fraction_of_all"], sum(float(r["error_pp"]) > 5 for r in accepted) / 4)
                    close(stats["wrong_stop_fraction_of_accepted"], sum(float(r["error_pp"]) > 5 for r in accepted) / len(accepted))
                    per_fold.append(stats["mae_pp"])
                else:
                    assert stats["mae_pp"] is None
            close(published["mae_pp"], mean(per_fold))
            verified[f"{method}/{policy}"] = published["mae_pp"]
    (args.out / "audit.json").write_text(json.dumps({"status": "passed", "verified_mae_pp": verified}, indent=2) + "\n")
    print("Independent CSV audit passed: 24 paired rows, six specimen summaries, 12 official policies")


if __name__ == "__main__":
    main()
