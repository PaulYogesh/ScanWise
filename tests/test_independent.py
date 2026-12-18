"""Cross-check the archived replay without importing the project's scoring code."""
import csv
import hashlib
import itertools
import json
import statistics
import subprocess
import tempfile
import shutil
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def rows(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class ArchiveChecks(unittest.TestCase):
    def test_derivation_and_splits(self):
        record = json.loads((ROOT / "inputs/DERIVATION.json").read_text())
        for name, digest in record["release_sha256"].items():
            data = (ROOT / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), digest)
            self.assertEqual(hashlib.sha256(data.replace(b"\n", b"\r\n")).hexdigest(),
                             record["source_sha256"][name])
        folds = rows("inputs/folds.csv")
        self.assertEqual(len({(r["estimator"], r["held_out_specimen"]) for r in folds}), 18)
        for r in folds:
            self.assertEqual(set(r["train_specimens"].split("|")),
                             {"AsCast", "Q980_0h_WC", "Q980_9h_AC"} - {r["held_out_specimen"]})
        self.assertEqual(len(rows("inputs/references.csv")), 12)
        self.assertEqual(len(rows("inputs/predictions.csv")), 480)

    def test_all_budgets_from_seed_fractions(self):
        signals = rows("inputs/ranking.csv")
        seed_rows = rows("results/literature/measurement_per_roi.csv")
        score = {}
        for r in signals:
            values = [float(a["prediction_fraction"]) for a in seed_rows
                      if a["roi"] == r["roi"] and a["view"] == "bse_low"
                      and a["fraction_kind"] == "hard"
                      and a["model"] in ("resnet_micronet_s11", "resnet_micronet_s23", "resnet_micronet_s37")]
            self.assertEqual(len(values), 3)
            score[r["roi"]] = statistics.pstdev(values) * 100
            self.assertAlmostEqual(score[r["roi"]], float(r["ensemble_uncertainty"]), places=9)
        groups = [sorted([r["roi"] for r in signals if r["specimen"] == s],
                         key=lambda x: (-score[x], x)) for s in sorted({r["specimen"] for r in signals})]
        self.assertEqual(list(map(len, groups)), [4, 4, 4])
        obs = rows("results/fusion/measurement_per_roi.csv")
        ref = {r["roi"]: float(r["reference_fraction"]) for r in rows("inputs/references.csv")}
        err = {}
        for r in obs:
            self.assertAlmostEqual(float(r["reference_fraction"]), ref[r["roi"]])
            err[r["estimator"], r["roi"], r["view"]] = 100 * abs(float(r["pred_fraction"]) - ref[r["roi"]])
        self.assertEqual(len(err), 480)
        curve = rows("results/fusion/budget_curve.csv")
        self.assertEqual(len(curve), 100)
        for r in curve:
            m, k = r["estimator"], int(r["k"])
            def errors(up):
                return [err[m, x, "bse_high" if x in up else "bse_low"] for g in groups for x in g]
            chosen = errors({x for g in groups for x in g[:k]})
            distribution = [sum(errors(set().union(*sets))) / 12
                            for sets in itertools.product(*(itertools.combinations(g, k) for g in groups))]
            self.assertEqual(len(distribution), int(r["random_n"]))
            for field, value in (("cost_he_per_roi", (0.16 + k) / 4),
                                 ("disagreement_mae_pp", sum(chosen) / 12),
                                 ("tolerance_5pp", sum(x <= 5 for x in chosen) / 12),
                                 ("random_median_pp", statistics.median(distribution)),
                                 ("random_min_pp", min(distribution)), ("random_max_pp", max(distribution))):
                self.assertAlmostEqual(float(r[field]), value, places=9, msg=(m, k, field))

    def test_archive_cannot_be_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir()
            shutil.copyfile(ROOT / "scripts/quick_replay.py", root / "scripts/quick_replay.py")
            shutil.copytree(ROOT / "src", root / "src")
            proc = subprocess.run([sys.executable, "-B", "scripts/quick_replay.py",
                               "--output", "results/fusion"], cwd=root, capture_output=True, text=True)
        self.assertIn("protected", proc.stderr)
        self.assertNotEqual(proc.returncode, 0)
