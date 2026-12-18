# Frozen exploratory protocol — literature-guided acquisition

Frozen 17 December 2026 **before any new outer-fold training/evaluation**. The official aggregate and per-region outcomes, the follow-up threshold failure, the information-transfer analysis, and the previous compact U-Net/adaptive-policy results have all been seen. This experiment is neither blind nor confirmatory. No prior files or results will be changed. All new outputs stay under `literature_guided_acquisition/`.

## Units and folds

Three outer leave-one-specimen-out folds; each test specimen contributes four ROIs. The two BSE views per ROI are registered 1024² central crops, with one propagated carbide mask. Specimen and material state are confounded. Reference is mask agreement, not material truth. The official simulator cost is dwell µs × 1024² pixels per distinct requested view. Express it in **HE** where 1 HE = 10 µs × 1024² pixels: initial low BSE 0.03 HE (Nital) or 0.05 HE (Vilella), high upgrade +1 HE. This is not instrument time or dose.

## Measurement models

1. Reuse the existing compact U-Net's frozen BSE-low/high predictions as a contextual baseline. It trained on all four views for 500 CPU iterations with a 0.48 M-parameter model; it is **not** an architecture-matched control.
2. Train a ResNet34-encoder U-Net with random encoder initialization, seed 11, on the two BSE views of the eight training ROIs in each outer fold.
3. Train the identical architecture, preprocessing, augmentation, optimizer and 300-iteration budget using the pinned MicroNet encoder weights, seed 11.
4. If the run finishes with time for audit, train two further MicroNet seeds 23 and 37 per fold. Average their probability maps with seed 11 for the three-seed ensemble. Every attempted seed and failure remains in the ledger. Do not select a seed using outer results.

For 2–4, input is per-image 1st/99th percentile normalized grayscale replicated into RGB, area downsampled 2× to 512². A torchvision ResNet34 encoder at strides 2/4/8/16/32 feeds a five-stage bilinear-upsample/conv decoder. Training uses random 256² patches at 512 scale, batch 4, 8 dihedral augmentations, gamma U[0.7,1.4], contrast U[0.75,1.25], brightness ±0.1 and Gaussian noise σ U[0,0.05]. Soft 2×-averaged labels, BCE-with-logits plus soft Dice, AdamW lr 3e-4 cosine decay to zero over 300 steps. All encoder and decoder parameters train; no early stopping. The full held-out 512² image is inferred without labels. Probabilities are upsampled bilinearly to 1024² for scoring. **Primary measurement** is hard mask at p≥0.5; secondary, fixed in advance, is the mean probability. Report both regardless of ordering; do not choose a better one after seeing results. Save maps and checkpoints.

Whole-image signed and absolute fraction errors (pp), 16 nonoverlapping 256² block absolute fraction errors, and binary IoU are computed against all four held-out masks. Aggregate within specimen, then mean across three specimens. Per-ROI and per-specimen results remain visible.

## Uncertainty and benefit signals

On each *currently available low BSE* image, compute: three-seed SD of whole-image hard fraction (pp); mean pixelwise variance of three probability maps; seed-11 eight-dihedral TTA SD of hard fraction; mean binary entropy of ensemble mean probability; |ensemble hard fraction − previously fitted LOSO RF low-view fraction| (pp); and Euclidean distance of the low image's prespecified intensity mean, SD and high-frequency residual SD from training-specimen feature mean, standardized using training specimens only. These are heuristic scores, not calibrated uncertainty. Evaluate descriptive Spearman association with absolute low error, 5-pp violation and realised upgrade benefit. If the ensemble is incomplete, record those signals as unavailable rather than replacing them with a single-model surrogate.

## Primary batch allocation

Fix **one measurement estimator** for all allocation arms: the three-seed MicroNet ensemble hard mask if completed, otherwise the single seed-11 MicroNet hard mask. A policy first sees all four low BSE images of its held-out specimen and decides which `k∈{0,1,2,3,4}` to upgrade to high BSE. Final fraction is the same estimator's low fraction if not upgraded, high fraction if upgraded. No held-out mask, high image, other unacquired view or future observation is used to rank.

For each outer fold, obtain strictly grouped inner predictions by training seed-11 MicroNet models on each one of the two training specimens and predicting the other (two inner models per outer fold). Compute cross-fitted low and high errors and realised benefit `|e_low|−|e_high|` using only the two training specimens' labels. Fit two fixed ridge regressions (α=10; standardized train features; intercept unpenalized) on eight inner ROIs: one targets current low absolute error, one targets benefit. Both use only low-view `[hard fraction, entropy, |hard fraction−existing inner RF fraction| in pp, normalized-image contrast]`. No hyperparameter search. The inner RF fractions come from the previous grouped inner records, whose source/specimen IDs must be checked. These models rank test low views by predicted current error or predicted benefit. Also rank by ensemble fraction disagreement. The official fitted-threshold quality-gate low-risk score supplies an additional ranking control, but **all arms are rescored with the same MicroNet estimator**. Ranking ties are broken by ROI ID.

For each specimen and k, enumerate all `C(4,k)` upgrade subsets: report the exact random MAE distribution (min, median, max, all values), plus never/always, official-gate ranking, current-error ranking, ensemble-disagreement ranking, direct-benefit ranking, and a retrospective label-informed best subset as an unattainable oracle. Costs are the official proxy and matched at fixed k. Distinguish estimator gain (fixed views) from selection gain (same estimator, same k). The prior compact U-Net and training mean are separate measurement controls. Do not claim a policy gain based on a single favorable k.

## Gates

If CUDA fails, stop training and document it; do not silently use CPU. If MicroNet checkpoint keys cannot be matched unambiguously, stop the pretrained comparison. If initial models show no measurement advantage, still finish all **already frozen** random/pretrained measurement runs and audit, then stop policy work if remaining time or scientific evidence does not justify it. No sequential multi-detector policy until the batch analysis is complete. No upload, publication or submission without the user's instruction.
