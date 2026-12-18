# ScanWise

**Which SEM regions should be imaged again?**

Yogesh Paul · Himanshu Mishra · Vineet Kumar

Microscopy Hackathon 3 · Challenge 3.19 · v1.0.0 · [Cite ScanWise](CITATION.cff) · [Licensing](COMMERCIAL_USE.md)

A microscope has time to rescan two of four regions. This project objective is , "Can disagreement between segmentation models tell us where to spend that time?" 

![As-cast replay. Detail Nital and Detail Vilella were selected for high dwell. Both overview regions kept their original measurements.](figures/readme/selection.png)

*The images show compact U-Net predictions from the initial scans. Brighter pixels indicate higher predicted carbide probability. The numbers below each image come from a separate three-run MicroNet ensemble. They show the spread of its fraction estimates in percentage points (pp). [Ranking data](inputs/ranking.csv) · [Data attribution](docs/THIRD_PARTY_NOTICES.md)*

**In this replay, choosing two regions by disagreement reduced mean absolute error from 7.54 pp for the median random allocation to 5.28 pp.** We tested 12 regions across three specimens. The budget was fixed in advance.

[Two-page project summary](docs/MIC_319_Project_Summary.pdf) · [Methods](docs/METHODS.md) · [Reproduction guide](docs/REPRODUCIBILITY.md) · [Verification](docs/RELEASE_AUDIT.md)

## From four initial scans to two rescans

![Scan four regions, rank by the standard deviation of three MicroNet estimates, rescan the top two, then measure each region from its chosen view.](figures/readme/workflow.png)

The initial backscattered-electron (BSE) scan uses a short dwell time per pixel. The selected regions receive a longer scan. For the **pixel median**, three segmentation models predict a carbide probability at each pixel of the chosen image. We take the median probability, count pixels at or above 0.5 and divide by the number of pixels in the crop.

**Example from the first region above.** The estimated carbide area changed from 28.89% to 52.74% after rescanning. The reference mask measured 62.05%. The absolute error fell from 33.16 to 9.31 pp, still outside the ±5 pp tolerance. [Inspect the paired predictions](results/fusion/measurement_per_roi.csv).

## How many regions should we rescan?

![Pixel median error at zero through four additional scans per specimen was 7.97, 5.74, 5.28, 6.22 and 7.11 pp.](figures/readme/budget.png)

Two additional scans gave the lowest observed error for this estimator. At zero and four rescans there is only one possible selection, so the two curves meet. [Compare all methods on the full cost–error plot](figures/fusion/cost_error_curves.png).

## What changed across specimens?

![Selected and median random error respectively. AsCast 3.92 and 9.88, Q980 0h WC 8.67 and 9.19, Q980 9h AC 3.25 and 3.54 pp.](figures/readme/specimens.png)

Most of the gain came from the as-cast specimen. Each model was evaluated on a specimen held out from training. The overall random median uses all 216 possible combinations across specimens. [Per-specimen data](results/fusion/allocation_per_specimen.csv).

## Accuracy and tolerance

| Measurement method | Upgrades per four regions | Cost¹ | Selected MAE² | Random median² | Within ±5 pp |
|---|---:|---:|---:|---:|---:|
| Single MicroNet | 0 | 0.04 | 6.64 | 6.64 | 6/12 |
| View-specific experts | 1 | 0.29 | 5.51 | 6.68 | 7/12 |
| Pixel median | 2 | 0.54 | **5.28** | 7.54 | 7/12 |
| Single MicroNet | 2 | 0.54 | 6.00 | 7.72 | **8/12** |
| Three-seed MicroNet | 2 | 0.54 | 6.90 | 7.88 | **8/12** |

¹ Mean dwell × pixels per region in high-view equivalents. This proxy excludes microscope overhead.
² Mean absolute error in percentage points (pp), averaged within each specimen and then across specimens. At two upgrades there are 216 possible allocations across the three specimens. Some random allocations beat the selected one.

[All 20 estimators and five budgets](results/fusion/budget_curve.csv) · [Individual measurements](results/fusion/measurement_per_roi.csv) · [Region selections](results/fusion/allocation_per_roi.csv)

### Limits of the evidence

The pixel median gave the lowest observed mean error. Single MicroNet at the same budget put one more region within tolerance. Earlier outcomes were known, regions overlap and only three specimens were available. The only region accepted by the existing quality gate exceeded the tolerance under both leading strategies. This experiment evaluates fixed-budget prioritisation. Individual stopping, transfer to new material states and microscope time savings remain unvalidated. See [limitations](docs/LIMITATIONS.md).

## 1. Replay the recorded experiment

Run from the repository root with Python 3.10 or newer. On Windows, use `py -3` if needed. On macOS or Linux, use `python3` if that is your Python command. No packages, internet connection, image downloads or GPU are required.

~~~sh
python -B scripts/quick_replay.py
python -B -m unittest discover -s tests -v
~~~

The first command reads the [saved inputs](inputs/DERIVATION.json), ranks regions, enumerates every possible allocation and compares 2,560 output rows against the archived results. Expect a PASS message and **nine passing tests**. Open `replay_results/cost_error.svg` for the plot or `replay_results/budget_curve.csv` for the values. Repeating the command refreshes these generated files.

## 2. Retrain from microscopy images

Use a separate disposable checkout and follow the [full workflow](docs/REPRODUCIBILITY.md#level-2-full-data-and-model-reproduction-documented-not-run-for-this-release). It requires the pinned [challenge starter](https://github.com/DL4EM/michack3-reliable-sem), [HCCI dataset](https://doi.org/10.5281/zenodo.21931379), external [MicroNet encoder](https://huggingface.co/jstuckner/microscopy-resnet34-micronet), CPU and CUDA environments. The study scripts write fresh outputs inside their own folders. Compare them with the archived tables under `results/`.

**Verification scope.** The offline replay starts from derived fractions. It can verify selection and scoring. Recreating the segmentation masks and checking the pixel-level fusion require the external data and fresh model runs. The full training route has not been tested end to end from this release.

## Repository guide and credits

- `inputs/`, `src/mic319/`, `scripts/` and `tests/` contain the portable replay, training launchers and checks.
- `pilot/`, `followup/`, `infotransfer/` and `adaptive_acquisition/` contain earlier measurement and policy code.
- `literature_guided_acquisition/` and `ensemble_fusion_analysis/` contain the model and fusion studies. The [provenance map](docs/PROVENANCE_MAP.md) explains the layout and [correction ledger](ensemble_fusion_analysis/RUN_LEDGER.md).
- `results/` and `figures/` contain archived tables and plots. The repository excludes raw images, masks, training checkpoints and third-party weights.

The derived measurements use the HCCI data of Bachmann, Stiefel, Müller and Mücklich (CC BY 4.0 as reported by the starter). Processing included cropping, binary carbide extraction, model prediction, fusion and scoring. See [citations](docs/CITATIONS.md) and [third-party notices](docs/THIRD_PARTY_NOTICES.md). The starter's MIT notice applies to that upstream work. AI tools assisted with code, analysis and drafting.

## Citation and licensing

If you use ScanWise in research, please cite the [software release](CITATION.cff) and the original dataset as appropriate.

Paul, Y., Mishra, H., & Kumar, V. (2026). *ScanWise: Ensemble-guided adaptive acquisition for quantitative scanning electron microscopy* (v1.0.0) [Computer software]. https://github.com/PaulYogesh/ScanWise

- Original software is source-available under [PolyForm Noncommercial 1.0.0](LICENSE).
- Original report, documentation and graphics are covered by [CC BY-NC 4.0](LICENSE-DOCUMENTATION).
- Other materials retain their own terms. See [third-party notices](docs/THIRD_PARTY_NOTICES.md).

For commercial use outside the permissions already granted, please [request written permission](COMMERCIAL_USE.md) before proceeding.
