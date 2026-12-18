# Reproducibility

## Level 1: quick derived-data replay (tested)

The [README commands](../README.md#1-replay-the-recorded-experiment) run the offline replay and nine tests. No third-party installation is needed. The replay reads only [`inputs/predictions.csv`](../inputs/predictions.csv), [`inputs/references.csv`](../inputs/references.csv), [`inputs/ranking.csv`](../inputs/ranking.csv) and [`inputs/folds.csv`](../inputs/folds.csv). References are in a distinct file and are loaded only after low-view upgrade choices are formed. The small inputs were projected row-by-row from archived per-ROI tables, not reconstructed from rounded report numbers; the source CSV hashes and derivation are in [`inputs/DERIVATION.json`](../inputs/DERIVATION.json).

Expected quick outputs: `replay_results/budget_curve.csv` (100 rows), `allocation_per_specimen.csv` (300), `allocation_per_roi.csv` (1,200), `random_subsets.csv` (960) and `cost_error.svg`. The replay compares 2,560 rows against [`results/fusion/`](../results/fusion/budget_curve.csv) and stops on a discrepancy. It verifies the 3×4 grouping, cost, signed and absolute whole-fraction errors, exact random macro medians and the fixed ranking. It cannot verify training, mask registration, pixel fusion, block MAE or IoU without excluded arrays.

The release was also extracted as a ZIP into a separate clean location and tested there in an isolated virtual environment; details are in the [release audit](RELEASE_AUDIT.md). The published PNG figures are direct copies of the saved analysis figures, with their original scientific plots; the quick replay independently writes a simple SVG curve without plotting dependencies.

## Level 2: full data and model reproduction (documented, not run for this release)

Run only in a **new disposable checkout**. The steps download data and train models and can take substantial time and disk. They will write model outputs inside that disposable copy. The local release and original research source were not used for retraining during packaging.

### Inputs and software

1. Clone the [starter](https://github.com/DL4EM/michack3-reliable-sem) into `starter/` at commit `9521d94c5ecef9b7bf823643dae11a317b577593`. Its own [MIT notice](STARTER_MIT_LICENSE.txt) is retained here. The starter downloader prepares 48 public views and 12 masks from [HCCI Zenodo record 21931379](https://doi.org/10.5281/zenodo.21931379), originally a 4.3 GB archive. No raw image or mask ships in this release.
2. Obtain the [MicroNet ResNet34 encoder](https://huggingface.co/jstuckner/microscopy-resnet34-micronet/tree/main) as `literature_guided_acquisition/weights/resnet34_micronet_weights.pth`. Required size: **85,274,938 bytes**; SHA256: `b01700015c2fe5e24e77be7125e9a0dbf2e5ee1c8cdf2389fa8878a7fb904dfc`. The weight is not bundled. The pretrained image-level manifest is insufficient to exclude HCCI overlap.
3. Use a CPU environment for RF and the original compact U-Net. The historical CPU stack was Python 3.10.12 with versions in [`requirements-full-cpu.txt`](../requirements-full-cpu.txt). Use a CUDA environment for the ResNet study: the actual run used Windows Python 3.13.18, PyTorch 2.14.1+cu126, torchvision 0.29.1+cu126 and versions in [`requirements-full-gpu.txt`](../requirements-full-gpu.txt). The ResNet trainer refuses CPU fallback. A representative batch and all 18 original ResNet runs executed on `cuda:0` with ~4.7 GiB peak allocation; allow more VRAM for other drivers. These requirement sets are records of working stage-specific stacks, not a single combined lockfile. Full installation was not re-tested for this release. Obtain PyTorch CPU/CUDA wheels from the [official PyTorch installer](https://pytorch.org/get-started/locally/) for the matching platform; `+cpu`/`+cu126` build tags may require its wheel index.

### Commands (PowerShell; from a disposable repository copy)

Set `$CPU` and `$GPU` to Python executables in the separately prepared CPU and CUDA environments. The commands below require their pinned dependencies and the starter source on `PYTHONPATH`.

```powershell
git clone https://github.com/DL4EM/michack3-reliable-sem.git starter
git -C starter checkout 9521d94c5ecef9b7bf823643dae11a317b577593
$env:PYTHONPATH = (Resolve-Path starter/src).Path
Push-Location starter
& $CPU scripts/download_data.py
& $CPU scripts/run_baseline.py --data data/processed --output results/public_fitted --abstain
Pop-Location
& $GPU scripts/check_full_inputs.py

Push-Location infotransfer
foreach ($est in @('otsu','fitted','rf')) {
  & $CPU scripts/stage3_run.py --group loso --est $est --max-seconds 999999
}
Pop-Location
& $CPU scripts/run_compact_models.py
& $CPU adaptive_acquisition/scripts/inner_rf_fit.py
& $CPU adaptive_acquisition/scripts/build_records.py

& $GPU scripts/run_literature_models.py
& $GPU literature_guided_acquisition/evaluate_measurement.py
& $GPU literature_guided_acquisition/evaluate_allocation.py
& $GPU literature_guided_acquisition/derive_tables.py
& $GPU literature_guided_acquisition/audit.py
& $GPU literature_guided_acquisition/make_figures.py
& $GPU literature_guided_acquisition/make_manifest.py

& $GPU ensemble_fusion_analysis/train_inner_random.py
& $GPU ensemble_fusion_analysis/analyze.py
& $GPU ensemble_fusion_analysis/audit.py
& $GPU ensemble_fusion_analysis/make_figures.py
```

The CPU stage creates LOSO RF/fitted/Otsu masks and grouped compact U-Net/inner-RF records needed by later code. The GPU stage creates 12 outer and six grouped-inner ResNet runs, then six grouped-inner random ResNets for fusion. The checkpoint-writing scripts stop if an output tag already exists; use a clean copy. Before any full run, [`scripts/check_full_inputs.py`](../scripts/check_full_inputs.py) checks processed input presence and weight SHA256. The script does not read mask contents. Original source code lives under the corresponding top-level study directories; the archived result CSVs were moved to `results/` for public clarity, and a full run creates fresh `study/results/` directories. [Provenance map](PROVENANCE_MAP.md) lists the mappings and two portable audit changes.

The full route has **not** been executed from this package, and exact checkpoint bits may vary across platforms. The original source reports are [historical outputs](../results/literature/budget_curve.csv). A new run should compare definitions, splits and rounded outcome ranges, then investigate any mismatch rather than replace numbers with expected values. In particular, if the original compact model's inner-choice assertion changes on new hardware, the adaptive policy source may stop; that is a reproducibility finding to report. The later fusion quick replay does not depend on resolving it.
