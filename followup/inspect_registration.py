"""Visual and image-only low/high BSE registration audit; never alters source arrays."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.registration import phase_cross_correlation


def scaled(a):
    a = a.astype(float)
    lo, hi = np.percentile(a, [1, 99])
    return np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)


def load(root, roi, view):
    return np.load(root / "images" / f"{roi}__{view}.npy", allow_pickle=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    regions = json.loads((a.data / "index.json").read_text())["regions"]
    assert len(regions) == 12
    rows = []
    for specimen in sorted({r["specimen"] for r in regions}):
        group = [r for r in regions if r["specimen"] == specimen]
        fig, axes = plt.subplots(4, 4, figsize=(14, 14))
        for i, region in enumerate(group):
            roi = region["roi"]
            low = scaled(load(a.data, roi, "bse_low"))
            high = scaled(load(a.data, roi, "bse_high"))
            mask = np.load(a.data / "labels" / f"{roi}.npy", allow_pickle=False).astype(bool)
            assert low.shape == high.shape == mask.shape == (1024, 1024)
            # Work at half resolution for a descriptive, image-only translation diagnostic.
            sm_low = gaussian_filter(low[::2, ::2], 1)
            sm_high = gaussian_filter(high[::2, ::2], 1)
            shift, error, _ = phase_cross_correlation(sm_low, sm_high, upsample_factor=1)
            rows.append(dict(specimen=specimen, roi=roi, phase_shift_y_px=float(shift[0] * 2),
                             phase_shift_x_px=float(shift[1] * 2), phase_error=float(error),
                             original_height=region["original_hw"][0],
                             original_width=region["original_hw"][1],
                             crop_top=region["crop_yxhw"][0], crop_left=region["crop_yxhw"][1]))
            sl = np.s_[::2, ::2]
            lo, hi, ma = low[sl], high[sl], mask[sl]
            checker = lo.copy()
            checker[256:, :256] = hi[256:, :256]
            checker[:256, 256:] = hi[:256, 256:]
            rgb = np.stack([lo, hi, np.zeros_like(lo)], axis=-1)
            for j, (image, title) in enumerate(((lo, "low BSE + mask"), (hi, "high BSE + mask"),
                                                  (checker, "low/high checkerboard"), (rgb, "low red / high green"))):
                ax = axes[i, j]
                ax.imshow(image, cmap="gray" if image.ndim == 2 else None,
                          vmin=0 if image.ndim == 2 else None, vmax=1 if image.ndim == 2 else None)
                if j < 2:
                    ax.contour(ma.astype(float), levels=[.5], colors=["#ff00ff"], linewidths=.45)
                ax.set_title(f"{roi}\n{title}" if j == 0 else title, fontsize=8)
                ax.set_xticks([])
                ax.set_yticks([])
        fig.suptitle(f"{specimen}: central 1024-pixel crop (displayed 2× downsampled)", fontsize=12)
        fig.tight_layout()
        fig.savefig(a.out / f"{specimen}_overlays.png", dpi=140)
        plt.close(fig)
    with (a.out / "registration_diagnostics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
