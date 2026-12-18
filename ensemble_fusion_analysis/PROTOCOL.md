# Frozen exploratory protocol — ensemble fusion

Frozen 17 December 2026 before calculating any new fusion outcome. All previous outer outcomes are known. This is post-hoc exploration, not independent validation. No existing experiment file will be changed.

## Inventory and units

Use the 12 central 1024×1024 ROIs, one propagated reference mask per ROI, and the same three leave-one-specimen-out outer folds. Inputs: compact U-Net probability maps from adaptive_acquisition; ResNet34 random seed 11 and MicroNet seeds 11, 23, 37 maps from literature_guided_acquisition; LOSO RF hard masks from infotransfer. Verify specimen training exclusions and matching reference fractions. Resize ResNet 512 maps bilinearly to 1024 before threshold/fusion. Pixel fusion of RF is excluded because no probability map exists; its hard mask may be used for fraction fusion only. No high view is available to a selection ranking.

## Candidates, fixed before scoring

For each BSE view, base fractions are compact, random ResNet, MicroNet seed 11, and RF. Report MicroNet seeds 23/37 and its fixed three-seed probability ensemble as separate comparators. A: arithmetic mean of four base fractions. B: median of four. C: four-model weights proportional to 1/(inner MAE in pp + 1), normalized. D: nonnegative simplex weights fitted by minimizing inner mean squared fraction error in pp² plus 25 times squared distance from equal weights. C/D use eight grouped inner ROIs per outer fold (two train specimens × four ROIs), fitted separately per view. Generate six missing one-specimen-train random ResNet inner predictions using the previously frozen 300-step code, seed 11. Existing inner compact, MicroNet seed 11 and RF predictions remain unchanged. No outer-result weight choice.

Pixel A/B/C/D analogues use the compact, random ResNet and MicroNet seed-11 probability maps only; C/D are refitted with the same rule on these three inner fraction predictors. Fuse probabilities then threshold at 0.5. E: MicroNet seed-11 low and random ResNet high, fixed by the prior exploratory comparison. F: MicroNet seed-11 low, then equal mean of MicroNet low and random ResNet high fractions after upgrade. G: the same inputs, with low/high weights inversely proportional to their grouped-inner MAE plus 1 pp, fitted per outer fold. Pixel F/G fuse the two corresponding probability maps with equal or G weights and threshold. F/G at k=0 use MicroNet low alone. Include the prior MicroNet three-seed ensemble as the policy reference.

The primary error is hard-mask fraction MAE in percentage points, except fraction-level A–D and F/G, which directly predict a fraction and have no spatial mask. For pixel candidates report block MAE and IoU; for fraction-only candidates mark these unavailable. Also report signed bias, 5-pp tolerance coverage, and incorrect acceptance conditional on the frozen official low-view gate score ≤5 pp (post-decision error >5 pp among accepted ROIs). This gate is descriptive and not a new policy.

## Allocation and oracle

For every candidate, fix low/high estimates independently of acquisition ranking. At k=0–4 upgrades per specimen, compare no upgrade/always upgrade endpoints, exact random allocation over every C(4,k) subset, and the **existing frozen ensemble-disagreement ranking** from literature_guided_acquisition/policy_scores_no_labels.csv with ROI-ID tie break. Compute a retrospective oracle by choosing the subset minimizing held-out absolute error; never label it deployable. Use the same candidate estimator for each arm at a given k. Use official cost HE/ROI = 0.04 + 0.25k. A low-only or high-only fixed view is a separate measurement baseline, not an allocation strategy at intermediate k. Compare against prior 6.64 pp low single MicroNet, 6.58 pp high random ResNet, 6.90 pp disagreement k=2, 6.51 pp disagreement k=3.

Compute macro means across three specimens, specimen-level curves, exact random macro distribution, nondominated cost-error points, and leave-one-region-out sensitivity of the k=2 advantage over each candidate's random median and over fixed MicroNet low. Oracles for model selection and convex fusion are separate: per-ROI best base fraction and per-ROI convex hull clipping of reference to model fraction range. They use held-out labels and are upper bounds, not deployable estimates.

No method or weight search follows outcome inspection. All attempted candidates remain in results. No external upload or submission.
