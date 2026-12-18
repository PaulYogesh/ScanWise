# Adaptive-acquisition sprint — frozen exploratory protocol (MIC 3.19 "Know when to stop")

Frozen 17 Dec 2026 before any new U-Net / inner-fold / policy evaluation was run. SHA-256 in `PROTOCOL.sha256`.
Status: **exploratory**. Motivated by previously seen pooled-fraction results (infotransfer LOSO RF), so it is
not a confirmatory test. The infotransfer diagnostic gate (NO GO) is unchanged and not re-litigated here.

## 0. Known contamination (declared up front)
* Before freezing, the following outer-fold quantities were already known: per-view LOSO fraction errors of the
  fitted, Otsu and RF estimators (infotransfer `image_metrics.csv`), incl. that RF on SE-low has the lowest
  mean error (10.58 pp) and the oracle numbers in `results/phase1/`. The cheapest-first acquisition order below
  (SE-low first) is justified by cost alone, but its choice is not blind to these results.
* Phase-1 verification (all 6 user-stated numbers reproduced exactly) and the official baselines
  (reproduced exactly) are in `results/phase1/`.

## 1. Official objective (from starter `docs/challenge.md`, `docs/evaluation.md`, `benchmark.py`)
* Start: low-dwell BSE of a region. Permitted requests: `bse_high`, `se_low`, `se_high` (README / challenge.md).
  Output: fraction in [0,1], optional mask, reliability, decision accept / acquire / abstain; record sequence & cost.
* Cost proxy: Σ over distinct requested views of `dwell_s·1e6·crop_pixels`. Here reported in high-equivalents
  (HE = 10 µs × 1024² = 1.048·10⁷ units). Low views cost 0.03 HE (Nital, 0.3 µs) or 0.05 HE (Vilella, 0.5 µs).
* Tolerance 5 pp. Official implemented policy = **batch allocation** (all low views first, then k high-BSE
  upgrades per held-out specimen; default k = 2 of 4). Sequential per-frame policies are an explicitly welcomed
  extension. Both are evaluated here and labelled separately.
* Primary metric: fraction MAE (pp), ROI-mean within specimen, then macro-average over the 3 held-out specimens;
  report IoU, accepted coverage, wrong stops (both denominators), cost, per-specimen results.

## 2. Estimators (outer folds = the 3 LOSO folds, identical to starter/infotransfer)
* E_fit, E_otsu: official starter ThresholdModel (unchanged). E_rf: infotransfer LOSO RF masks (reused, unchanged).
* **E_unet (new)**: compact U-Net, one model per outer fold, trained on all 4 views of the 8 training ROIs.
  - Input: per-image 1/99-percentile normalisation (as starter), 2× area-downsampled to 512², plus two constant
    channels (is_SE, is_high; metadata available at inference). Output upsampled bilinearly to 1024², mask = p ≥ 0.5.
  - Architecture: 3 down / 3 up levels, base 16 channels, BatchNorm+ReLU, ≈0.48 M parameters.
  - Training: random 256² patches (512 scale), batch 8, **500 iterations fixed**, Adam lr 1e-3 cosine to 0,
    loss BCE + soft Dice, soft targets = area-downsampled labels. Regions and views sampled uniformly. Seed 0.
  - Training-only augmentation: 8 dihedral transforms; gamma U[0.7,1.4]; contrast ×U[0.75,1.25] about mean;
    brightness ±0.1; Gaussian noise σ~U[0,0.05]; clip [0,1].
  - No early stopping, no tuning, no validation on the held-out specimen. No held-out patches.
  - Deviation (environment): the analysis sandbox has no GPU (CPU, 4 cores). The fixed budget above was chosen to
    fit CPU time; the same script runs on GPU unchanged.
* Inner grouped CV (training-only records for fitting policy parameters): for each outer fold and each of its two
  training specimens s, train E_unet, E_rf (same RF config, 2500 px/training image, per view) and E_fit on the
  other training specimen only and predict all 4 views of s's ROIs. Inner RF fractions are computed on a stride-2
  pixel grid (speed). Inner models see 1 specimen (outer: 2) — a known optimism/pessimism mismatch.
* **Primary estimator P per outer fold** = whichever of {E_unet, E_rf} has lower inner-CV fraction MAE (mean over
  8 training ROIs × 4 views); the other is secondary S. Decided from inner records only.

## 3. Reliability features (per acquired view; image + model output only)
F1 `dis` |f_P − f_S| (pp, same view) · F2 `ent` mean binary entropy of U-Net probability map ·
F3 `tta` SD (pp) of U-Net fraction over 24 test-time variants (8 dihedral × gamma {1, 0.8, 1.25}) ·
F4 `het` SD (pp) of P's 4×4 block fractions · F5 `con` std of normalised image, `noi` std(a − Gaussian₁(a)).

## 4. Error models (fitted on inner records only; 32 rows = 8 ROIs × 4 views per outer fold)
* R (reliability-aware, **proposed**): ridge (α = 10, standardised) of |error_P| on F1–F5 (+3 view indicators).
* U (simple uncertainty): OLS of |error_P| on F2 alone.
* D (fitting-free secondary): ê = F1 (disagreement in pp), no fitting.
Predicted error ê_v is clipped at ≥ 0.

## 5. Sequential policy (extension; identical skeleton for R, U, D)
A = {bse_low}. Loop: v* = argmin_{v∈A} ê_v; report f_P(v*). If ê_{v*} ≤ 5 pp → **accept**. Else request the first
view in the frozen order `se_low → bse_high → se_high` not yet in A whose cost fits the per-region extra cap; if
none fits → **flag unresolved** (estimate still reported; accepted = False). Per-region extra caps (HE beyond
bse_low): C1 = 0.06 (SE-low only), C2 = 1.06 (+ one high view), C3 = 2.06 (all views). C0 = never acquire.
Policies only see acquired images (via official `Replay`, which charges cost and never exposes labels).

## 6. Batch policy (official form)
Per held-out specimen: acquire all bse_low; rank ROIs by ê_R(bse_low); upgrade top-k with bse_high,
k ∈ {0,1,2,3,4}. Final estimate: (a) official semantics (report upgraded view); (b) argmin-ê over acquired.
Run with E_fit (official estimator) and P. Compared with official quality gate (starter code), always-low,
always-high, training mean, random upgrades (seeds 0–19, exactly k upgrades), and label oracle (best k ROIs).

## 7. Controls and bounds
* Never acquire (C0); fixed always-acquire policies: always-SE-low (report SE-low), always-high-BSE (report
  high), always-all (argmin ê_R); training mean.
* **Matched random control** for each sequential policy & cap: permute realised acquisition sets among ROIs within
  the held-out specimen (seeds 0–19); same final-estimate and flag rule. Same multiset of acquisitions → equal
  cost up to the 0.3/0.5 µs low-dwell difference (reported). Isolates *selection* from *what is acquired*.
* Retrospective oracle (labels; bound only): per specimen, choose acquisition sets + final views minimising MAE
  s.t. total extra cost ≤ that spent by the policy; also final-view-only oracle given the policy's acquisitions.

## 8. Metrics
Fraction MAE (official, macro over specimens, all ROIs incl. flagged); signed bias; block MAE (16 × 256² blocks);
IoU; balanced accuracy; tolerance count (≤ 5 pp); accepted coverage; conditional MAE of accepted; wrong
acceptance = accepted ∧ error > 5 pp (÷ all, ÷ accepted); cost (HE per ROI incl. bse_low); per ROI and specimen.
Signal evaluation: Spearman ρ (descriptive) of each feature vs |error|, vs fail (> 5 pp), and vs realised
improvement of the next acquisition, on inner records and on outer records (outer = descriptive only).
Benefit decomposition: estimator gain (always-low P vs always-low E_fit); acquisition gain (policy vs C0, same P);
selection gain (policy vs matched-random median).

## 9. Descriptive decision rule (prespecified; 3 specimens → no inferential claim)
Acquisition-policy prototype **supported** at a cap only if proposed R (i) has lower macro MAE than the median
matched-random control by ≥ 2 pp, (ii) is better than it in ≥ 2/3 specimens, (iii) has no more wrong acceptances
than C0-accept-all, and (iv) beats training mean. Improved measurement estimation supported if always-low P beats
always-low E_fit and training mean in macro MAE and in ≥ 2/3 specimens. Otherwise reported as negative.

## 10. Stopping rules
Hard stop 4.5 h after start (start 08:08 CET); ≥ 45 min reserved for deliverables. If U-Net training exceeds
40 min total CPU, outer models are kept and inner U-Net records replaced by RF/fit-only features (deviation).
No post-hoc changes to thresholds, caps, features, α or order; any deviation logged in `ledger/RUN_LEDGER.md`.
Nothing is uploaded or submitted.
