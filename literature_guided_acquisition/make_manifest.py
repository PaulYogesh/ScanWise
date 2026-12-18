"""Hash checkpoints, predictions, and analysis tables without copying source data."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
files = sorted(p for p in (ROOT / "results").rglob("*") if p.is_file() and p.name != "manifest.json")
files += [ROOT / "weights/resnet34_micronet_weights.pth", ROOT / "protocol/PROTOCOL.md",
          ROOT / "protocol/FREEZE.json", ROOT / "train_unet.py", ROOT / "evaluate_measurement.py",
          ROOT / "evaluate_allocation.py"]
manifest = {}
for path in files:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(2**20), b""):
            h.update(chunk)
    manifest[path.relative_to(ROOT).as_posix()] = {"bytes": path.stat().st_size, "sha256": h.hexdigest()}
(ROOT / "results/manifest.json").write_text(json.dumps({"files": manifest}, indent=2) + "\n")
print("hashed", len(manifest), "files")
