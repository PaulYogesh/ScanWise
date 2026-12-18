"""Write hashes of local inputs and derived arrays, without copying data."""

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--starter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.starter
    paths = [root / "data/selection.csv", root / "data/source.json",
             root / "data/raw/checksums.json", root / "data/processed/index.json"]
    paths += sorted((root / "data/processed/images").glob("*.npy"))
    paths += sorted((root / "data/processed/labels").glob("*.npy"))
    assert len(paths) == 64
    source_checksums = json.loads((root / "data/raw/checksums.json").read_text())
    assert len(source_checksums) == 98
    result = {p.relative_to(root).as_posix(): {"bytes": p.stat().st_size, "sha256": sha256(p)}
              for p in paths}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "manifest.json").write_text(json.dumps({
        "source_member_count": 98,
        "source_checksums_file": "starter/data/raw/checksums.json (local, excluded from sharing)",
        "processed_image_count": 48,
        "processed_label_count": 12,
        "files": result,
    }, indent=2) + "\n")
    print("Wrote manifest for 48 processed views, 12 labels, and four control files")


if __name__ == "__main__":
    main()
