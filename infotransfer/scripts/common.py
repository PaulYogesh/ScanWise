"""Shared paths and loaders for the information-vs-transfer study (MIC 3.19).

Reads the pinned starter's prepared 48-image subset and raw full-frame masks.
Never writes into ../starter, ../pilot or ../followup (prior experiments preserved).
"""
from pathlib import Path
import json
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]          # infotransfer/
BASE = ROOT.parent                                   # 3.19/
DATA = BASE / "starter" / "data"
PROC = DATA / "processed"
RAW = DATA / "raw"
RES = ROOT / "results"
FIG = ROOT / "figures"
VIEWS = ("bse_low", "bse_high", "se_low", "se_high")

PALETTE = {
    "Austenite_AsCast": (0, 0, 255),
    "FreshMartensite_AsCast": (0, 255, 255),
    "EutecticCarbides_all": (255, 0, 255),
    "TemperedMartensite_Q980_inclSecCarb": (135, 100, 65),
    "SecondaryCarbides_Q980": (0, 255, 0),
    "TemperedMartensite_Q980_pure": (255, 255, 0),
    "RetainedAustenite_Q980_0h": (247, 148, 29),
}
CLASS_NAMES = list(PALETTE)
TARGET = "EutecticCarbides_all"


def regions():
    return json.loads((PROC / "index.json").read_text())["regions"]


def image(roi, view):
    """Processed 1024x1024 uint8 crop (identical crop for all views)."""
    return np.load(PROC / "images" / f"{roi}__{view}.npy", allow_pickle=False)


def label(roi):
    return np.load(PROC / "labels" / f"{roi}.npy", allow_pickle=False).astype(bool)


def raw_class_map(file_id):
    """Full-frame 7-class index map (0..6) from the RGB mask; -1 for unknown colours."""
    rgb = np.asarray(Image.open(RAW / "Masks" / f"{file_id}_Mask.png").convert("RGB"))
    packed = (rgb[..., 0].astype(np.int32) << 16) | (rgb[..., 1].astype(np.int32) << 8) | rgb[..., 2]
    out = np.full(packed.shape, -1, np.int8)
    for k, (r, g, b) in enumerate(PALETTE.values()):
        out[packed == ((r << 16) | (g << 8) | b)] = k
    return out


def crop_class_map(region):
    """7-class map restricted to the same central crop the starter uses."""
    fid = region["views"]["bse_high"]["file_id"]
    cm = raw_class_map(fid)
    t, l, h, w = region["crop_yxhw"]
    return cm[t:t + h, l:l + w]


def raw_image(file_id):
    im = np.asarray(Image.open(RAW / "Images" / f"{file_id}.png").convert("RGB"))
    return im[..., 0]


def normalize(a):
    a = np.asarray(a, dtype=np.float32)
    lo, hi = np.percentile(a, [1, 99])
    return np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float) + "\n")
