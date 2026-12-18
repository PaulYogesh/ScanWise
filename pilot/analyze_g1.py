"""Read frozen official baseline CSVs and audit paired BSE view benefit."""

import argparse
import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def read_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--starter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    index = json.loads((args.starter / "data/processed/index.json").read_text())
    regions = {r["roi"]: r for r in index["regions"]}
    assert not index["synthetic"] and len(regions) == 12
    assert len({r["specimen"] for r in regions.values()}) == 3
    assert all(len([r for r in regions.values() if r["specimen"] == s]) == 4
               for s in {r["specimen"] for r in regions.values()})
    out = []
    policies = []
    for method, folder in (("fitted", "public_fitted"), ("otsu", "public_otsu")):
        source = read_rows(args.starter / "results" / folder / "roi_results.csv")
        assert len(source) == 72  # Six policies with --abstain, 12 ROIs each.
        by_key = {(r["roi"], r["policy"]): r for r in source}
        assert len(by_key) == len(source)
        for roi, region in sorted(regions.items()):
            low, high, mean = (by_key[roi, p] for p in
                               ("always_low", "always_high", "training_mean"))
            assert low["specimen"] == high["specimen"] == region["specimen"]
            assert low["held_out_specimen"] == region["specimen"]
            assert low["requested"] == "bse_low"
            assert high["requested"] == "bse_low;bse_high"
            truth = float(low["reference_fraction"])
            assert truth == float(high["reference_fraction"]) == float(mean["reference_fraction"])
            lpred, hpred = float(low["prediction_fraction"]), float(high["prediction_fraction"])
            lerr, herr = 100 * (lpred - truth), 100 * (hpred - truth)
            assert abs(abs(lerr) - float(low["error_pp"])) < 1e-8
            assert abs(abs(herr) - float(high["error_pp"])) < 1e-8
            area = region["crop_yxhw"][2] * region["crop_yxhw"][3]
            low_cost = area * region["views"]["bse_low"]["dwell_s"] * 1e6
            high_cost = area * region["views"]["bse_high"]["dwell_s"] * 1e6
            assert abs(low_cost - float(low["cost_proxy"])) < 1e-5
            assert abs(low_cost + high_cost - float(high["cost_proxy"])) < 1e-5
            out.append(dict(method=method, specimen=region["specimen"], roi=roi,
                            scale=roi.split("_")[1], etchant=roi.split("_")[2],
                            reference_pct=100 * truth, low_pct=100 * lpred,
                            high_pct=100 * hpred, low_signed_pp=lerr,
                            high_signed_pp=herr, low_abs_pp=abs(lerr),
                            high_abs_pp=abs(herr), benefit_pp=abs(lerr) - abs(herr),
                            mean_abs_pp=float(mean["error_pp"]),
                            low_cost=low_cost, high_extra_cost=high_cost))
        for policy in sorted({r["policy"] for r in source}):
            group = [r for r in source if r["policy"] == policy]
            assert len(group) == 12
            policies.append(dict(method=method, policy=policy,
                                 all_region_mae_pp=sum(float(r["error_pp"]) for r in group) / 12,
                                 coverage=sum(r["accepted"] == "True" for r in group) / 12,
                                 cost_proxy_per_region=sum(float(r["cost_proxy"]) for r in group) / 12))
    write_rows(args.out / "per_region.csv", out)
    write_rows(args.out / "official_policies.csv", policies)
    summary = []
    for method in ("fitted", "otsu"):
        for specimen in sorted({r["specimen"] for r in out}):
            group = [r for r in out if r["method"] == method and r["specimen"] == specimen]
            summary.append(dict(method=method, specimen=specimen, n=len(group),
                                low_mae_pp=sum(r["low_abs_pp"] for r in group) / 4,
                                high_mae_pp=sum(r["high_abs_pp"] for r in group) / 4,
                                mean_mae_pp=sum(r["mean_abs_pp"] for r in group) / 4,
                                mean_benefit_pp=sum(r["benefit_pp"] for r in group) / 4,
                                helpful_count=sum(r["benefit_pp"] > 0 for r in group),
                                oracle_mae_pp=sum(min(r["low_abs_pp"], r["high_abs_pp"]) for r in group) / 4))
    write_rows(args.out / "per_specimen.csv", summary)
    curve = []
    for method in ("fitted", "otsu"):
        for specimen in sorted({r["specimen"] for r in out}):
            group = [r for r in out if r["method"] == method and r["specimen"] == specimen]
            base_cost = sum(r["low_cost"] for r in group) / 4
            for count in range(5):
                for chosen in itertools.combinations(range(4), count):
                    curve.append(dict(method=method, specimen=specimen, upgrades=count,
                                      subset=";".join(group[i]["roi"] for i in chosen),
                                      mae_pp=sum(group[i]["high_abs_pp"] if i in chosen else group[i]["low_abs_pp"]
                                                 for i in range(4)) / 4,
                                      cost_proxy_per_region=base_cost + sum(group[i]["high_extra_cost"]
                                                                            for i in chosen) / 4))
    write_rows(args.out / "all_upgrade_subsets.csv", curve)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, method in zip(axes, ("fitted", "otsu")):
        rows = [r for r in curve if r["method"] == method]
        for specimen in sorted({r["specimen"] for r in rows}):
            group = [r for r in rows if r["specimen"] == specimen]
            ax.scatter([r["cost_proxy_per_region"] / 1e6 for r in group],
                       [r["mae_pp"] for r in group], s=12, alpha=.5, label=specimen)
        ax.set_title(method)
        ax.set_xlabel("Proxy cost / region (million µs·pixels)")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Fraction absolute error (pp)")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(args.out / "cost_error.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
