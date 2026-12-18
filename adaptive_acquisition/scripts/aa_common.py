"""Shared definitions for the adaptive-acquisition sprint (MIC 3.19).

Read-only access to ../starter (data, official code) and ../infotransfer (existing LOSO masks).
Never writes outside adaptive_acquisition/.
"""
from pathlib import Path
import json, sys, itertools
import numpy as np

ROOT = Path(__file__).resolve().parents[1]           # adaptive_acquisition/
BASE = ROOT.parent                                   # 3.19/
STARTER = BASE / "starter"
PROC = STARTER / "data" / "processed"
INFO = BASE / "infotransfer"
RES = ROOT / "results"
FIG = ROOT / "figures"
sys.path.insert(0, str(STARTER / "src"))

VIEWS = ("bse_low", "bse_high", "se_low", "se_high")
EXTRA = ("se_low", "bse_high", "se_high")            # frozen cheapest-first acquisition order
TOL_PP = 5.0                                         # official starter tolerance
HE = 10e-6 * 1e6 * 1024 * 1024                       # cost of one high-dwell 1024^2 view (proxy units)


def regions():
    return json.loads((PROC / "index.json").read_text())["regions"]


def image(roi, view):
    return np.load(PROC / "images" / f"{roi}__{view}.npy", allow_pickle=False)


def label(roi):
    return np.load(PROC / "labels" / f"{roi}.npy", allow_pickle=False).astype(bool)


def view_cost(region, view):
    """Official proxy: dwell_s * 1e6 * registered crop pixel count (benchmark.Replay)."""
    h, w = region["crop_yxhw"][-2:]
    return float(region["views"][view]["dwell_s"]) * 1e6 * h * w


def set_cost(region, views):
    return sum(view_cost(region, v) for v in set(views))


def normalize(a):
    a = np.asarray(a, dtype=np.float32)
    lo, hi = np.percentile(a, [1, 99])
    return np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)


def load_info_mask(config, roi, view):
    p = INFO / "results" / "stage3" / "masks" / config / f"{roi}__{view}.npy"
    return np.unpackbits(np.load(p)).astype(bool).reshape(1024, 1024)


def block_fracs(mask, nb=4):
    b = 1024 // nb
    return mask.reshape(nb, b, nb, b).mean(axis=(1, 3))


def save_json(obj, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float) + "\n")


ACQ_SETS = [("bse_low",) + tuple(s) for k in range(4) for s in itertools.combinations(EXTRA, k)]
