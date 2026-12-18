"""Independent provenance, split, saved-probability, metric and allocation audit."""

import csv
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
DATA = BASE / "starter/data/processed"
RES = ROOT / "results"


def rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def close(a, b, tol=1e-5):
    assert abs(float(a) - float(b)) < tol, (a, b)


def up2(a):
    t = torch.from_numpy(a.astype(np.float32))[None, None]
    return F.interpolate(t, size=(1024, 1024), mode="bilinear", align_corners=False)[0, 0].numpy()


def main():
    freeze = json.loads((ROOT / "protocol/FREEZE.json").read_text())
    for key, path in (("protocol_sha256", ROOT / "protocol/PROTOCOL.md"),
                      ("train_unet_sha256", ROOT / "train_unet.py"),
                      ("evaluate_measurement_sha256", ROOT / "evaluate_measurement.py"),
                      ("evaluate_allocation_sha256", ROOT / "evaluate_allocation.py"),
                      ("micronet_weights_sha256", ROOT / "weights/resnet34_micronet_weights.pth")):
        h = hashlib.sha256(path.read_bytes()).hexdigest()
        assert h == freeze[key], (key, h, freeze[key])
    index = json.loads((DATA / "index.json").read_text())["regions"]
    specimens = {r["specimen"] for r in index}
    assert len(index) == 12 and len(specimens) == 3
    folders = list((RES / "models").iterdir())
    assert len(folders) == 18
    for folder in folders:
        meta = json.loads((folder / "run.json").read_text())
        assert meta["device"] == "cuda:0" and meta["gpu"]
        assert meta["iters"] == 300 and len(meta["log"]) == 7
        assert meta["train"] and len(meta["predict"]) == 1
        assert not set(meta["train"]) & set(meta["predict"])
        assert all(s in specimens for s in meta["train"] + meta["predict"])
        if folder.name.startswith("outer_"):
            assert len(meta["train"]) == 2
        else:
            assert folder.name.startswith("inner_outer_") and len(meta["train"]) == 1
        assert len(list((folder / "prob").glob("*.npy"))) == 8
        assert (folder / "model.pt").stat().st_size > 1_000_000
    measurements = rows(RES / "measurement_per_roi.csv")
    assert len(measurements) == 264
    keys = {(r["roi"], r["view"], r["model"], r["fraction_kind"]) for r in measurements}
    assert len(keys) == 264
    truth = {r["roi"]: np.load(DATA / "labels" / f"{r['roi']}.npy", allow_pickle=False).astype(bool) for r in index}
    for r in measurements:
        y = truth[r["roi"]]
        close(r["reference_fraction"], y.mean(), 1e-8)
        close(r["signed_pp"], 100 * (float(r["prediction_fraction"]) - float(r["reference_fraction"])), 1e-8)
        close(r["abs_pp"], abs(float(r["signed_pp"])), 1e-8)
        if r["model"] == "compact_prior":
            packed = np.load(BASE / "adaptive_acquisition/results/unet" / f"outer_{r['specimen']}" /
                             "mask" / f"{r['roi']}__{r['view']}.npy", allow_pickle=False)
            hard = np.unpackbits(packed)[:1024 * 1024].reshape(1024, 1024).astype(bool)
            close(r["prediction_fraction"], hard.mean(), 1e-8)
            continue
        if r["model"] == "resnet_micronet_ensemble":
            arrays = [np.load(RES / "models" / f"outer_{r['specimen']}_micronet_s{s}" / "prob" /
                              f"{r['roi']}__{r['view']}.npy", allow_pickle=False).astype(np.float32)
                      for s in (11, 23, 37)]
            p = np.mean(arrays, axis=0)
        else:
            suffix = r["model"].removeprefix("resnet_")
            p = np.load(RES / "models" / f"outer_{r['specimen']}_{suffix}" / "prob" /
                        f"{r['roi']}__{r['view']}.npy", allow_pickle=False).astype(np.float32)
        up = up2(p)
        if r["fraction_kind"] == "hard":
            hard = up >= .5
            close(r["prediction_fraction"], hard.mean(), 1e-8)
            inter, union = np.count_nonzero(hard & y), np.count_nonzero(hard | y)
            close(r["iou"], inter / union if union else 1., 1e-8)
            pred_blocks = hard.reshape(4, 256, 4, 256).mean((1, 3))
        else:
            close(r["prediction_fraction"], up.mean(), 1e-8)
            pred_blocks = up.reshape(4, 256, 4, 256).mean((1, 3))
        ref_blocks = y.reshape(4, 256, 4, 256).mean((1, 3))
        close(r["block_mae_pp"], 100 * np.mean(abs(pred_blocks - ref_blocks)), 1e-5)
    summary = rows(RES / "measurement_summary.csv")
    for s in summary:
        subset = [r for r in measurements if (r["model"], r["view"], r["fraction_kind"]) ==
                  (s["model"], s["view"], s["fraction_kind"])]
        assert len(subset) == 12
        close(s["macro_mae_pp"], np.mean([float(r["abs_pp"]) for r in subset]), 1e-8)
    scores = rows(RES / "policy_scores_no_labels.csv")
    assert len(scores) == 12 and all("reference" not in k and "abs_pp" not in k for k in scores[0])
    scores = {r["roi"]: r for r in scores}
    decisions = rows(RES / "policy_per_region.csv")
    assert len(decisions) == 300
    lookup = {(r["roi"], r["view"]): r for r in measurements
              if r["model"] == "resnet_micronet_ensemble" and r["fraction_kind"] == "hard"}
    for r in decisions:
        assert r["view"] == ("bse_high" if int(r["upgraded"]) else "bse_low")
        source = lookup[r["roi"], r["view"]]
        close(r["abs_pp"], source["abs_pp"], 1e-8)
        close(r["cost_he"], (.03 if r["roi"].endswith("Nital") else .05) + int(r["upgraded"]), 1e-8)
    groups = defaultdict(list)
    for r in decisions:
        groups[r["policy"], r["specimen"], int(r["k"])].append(r)
    assert len(groups) == 75
    for (policy, spec, k), group in groups.items():
        assert len(group) == 4 and sum(int(r["upgraded"]) for r in group) == k
        if policy != "oracle_retrospective":
            ranked = sorted((r["roi"] for r in group), key=lambda roi: (-float(scores[roi][policy]), roi))
            assert {r["roi"] for r in group if int(r["upgraded"])} == set(ranked[:k])
    random_rows = rows(RES / "random_subsets.csv")
    assert len(random_rows) == 48
    for spec in specimens:
        for k in range(5):
            group = [r for r in random_rows if r["specimen"] == spec and int(r["k"]) == k]
            rois = sorted(r["roi"] for r in index if r["specimen"] == spec)
            expected = {tuple(c) for c in itertools.combinations(rois, k)}
            actual = {tuple(r["subset"].split(";")) if r["subset"] else () for r in group}
            assert expected == actual
            oracle = min(float(r["mae_pp"]) for r in group)
            chosen = groups["oracle_retrospective", spec, k]
            close(oracle, np.mean([float(r["abs_pp"]) for r in chosen]), 1e-8)
    curve = rows(RES / "budget_curve.csv")
    assert len(curve) == 25
    for r in curve:
        group = [d for d in decisions if d["policy"] == r["policy"] and int(d["k"]) == int(r["k"])]
        assert len(group) == 12
        close(r["mae_pp"], np.mean([float(d["abs_pp"]) for d in group]), 1e-8)
        close(r["cost_he_per_roi"], np.mean([float(d["cost_he"]) for d in group]), 1e-8)
    inner_targets = rows(RES / "inner_training_targets.csv")
    assert len(inner_targets) == 24
    for r in inner_targets:
        assert r["outer"] != r["train_specimen"] != r["inner_model_train"]
        assert r["outer"] != r["inner_model_train"]
        close(r["benefit_pp"], float(r["low_abs_pp"]) - float(r["high_abs_pp"]), 1e-8)
    per_spec = rows(RES / "measurement_per_specimen.csv")
    assert len(per_spec) == len(summary) * 3
    for r in per_spec:
        subset = [x for x in measurements if (x["model"], x["view"], x["fraction_kind"], x["specimen"]) ==
                  (r["model"], r["view"], r["fraction_kind"], r["specimen"])]
        assert len(subset) == 4
        close(r["mae_pp"], np.mean([float(x["abs_pp"]) for x in subset]), 1e-8)
    random_macro = rows(RES / "random_macro_distribution.csv")
    assert len(random_macro) == 346
    for k in range(5):
        n = len([r for r in random_macro if int(r["k"]) == k])
        assert n == [1, 64, 216, 64, 1][k]
    tails = rows(RES / "random_tail_descriptive.csv")
    assert len(tails) == 25
    for r in tails:
        group = [float(x["mae_pp"]) for x in random_macro if x["k"] == r["k"]]
        policy = next(x for x in curve if x["policy"] == r["policy"] and x["k"] == r["k"])
        close(r["fraction_random_at_or_below_policy"],
              np.mean(np.asarray(group) <= float(policy["mae_pp"]) + 1e-10), 1e-8)
    result = {"status": "pass", "frozen_hashes": "match", "cuda_models": len(folders),
              "measurement_rows": len(measurements), "decision_rows": len(decisions),
              "exact_random_subsets": len(random_rows), "macro_random_combinations": len(random_macro),
              "curve_rows": len(curve), "grouped_inner_targets": len(inner_targets)}
    (RES / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
