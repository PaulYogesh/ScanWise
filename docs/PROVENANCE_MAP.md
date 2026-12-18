# Public provenance map

The research root was read-only during this release build. An explicit allowlist copied 79 source files (including two later-added notices/utilities), and their pre/post SHA256 values are in the **private handoff**, not the public tree because that manifest contains local machine paths. The old literature experiment's 218-file manifest also passed before release assembly. No raw array, mask, weight, checkpoint, previous release tree, cache or Git history was copied.

| Public path | Research source path | Treatment |
|---|---|---|
| `pilot/*.py`, `followup/*.py`, `infotransfer/scripts/*.py`, `adaptive_acquisition/scripts/*.py` | Same relative paths | Byte-identical allowlisted method source. |
| `literature_guided_acquisition/{train_unet,evaluate_measurement,evaluate_allocation,derive_tables,make_figures,make_manifest}.py` | Same relative paths | Byte-identical allowlisted source; frozen training/evaluation source hashes remain valid. |
| `ensemble_fusion_analysis/{analyze,make_figures,train_inner_random}.py`, protocol, ledger | Same relative paths | Byte-identical source; protocol SHA256 stays frozen. |
| `results/fusion/` | `ensemble_fusion_analysis/results/` | Selected archived CSV/JSON outputs relocated with Git line-ending normalisation. No models/maps. |
| `results/literature/` | `literature_guided_acquisition/results/` | Selected archived CSV/JSON outputs relocated with Git line-ending normalisation. No models/maps. |
| `results/prior_adaptive/`, `results/prior_pilot/`, `results/prior_followup/` | Corresponding study `results/` | Selected historical CSV/JSON outputs relocated with Git line-ending normalisation. They are separate from current fusion results. |
| `figures/fusion/`, `figures/literature/` | Corresponding study `figures/` | Three byte-identical plot PNGs. |
| `inputs/predictions.csv`, `references.csv`, `ranking.csv`, `folds.csv` | Per-ROI fusion table, prior low-view policy score table and saved model run metadata | New row projections for offline replay. References are kept separate from ranking. [Derivation record](../inputs/DERIVATION.json). |
| `src/mic319/`, `scripts/`, `tests/` | Adapted numerical definitions from `ensemble_fusion_analysis/analyze.py`; new portable packaging code | New/reviewed code, not falsely labelled as frozen source. |
| `docs/STARTER_MIT_LICENSE.txt` | `starter/LICENSE` | Byte-identical upstream notice, not a project licence. |

**Two release-copy audit adaptations.** `literature_guided_acquisition/audit.py` checks that all saved model runs used `cuda:0` and a named GPU, without requiring the original RTX 4070 hardware string. `ensemble_fusion_analysis/audit.py` verifies all entries in the freshly generated literature manifest without requiring the original run's count of exactly 218 files; its JSON field is renamed `literature_manifest_files_verified`. These changes affect portability of the audits only. Neither file is one of the source-hash-frozen training/scoring files. They are **adapted release copies**, not the original frozen audit files. Their original and release SHA256 values are in the private handoff.

The fusion [run ledger](../ensemble_fusion_analysis/RUN_LEDGER.md) discloses the superseded incorrect G inner-view weighting and corrected outcomes. The archived [training-only weights](../results/fusion/training_only_weights.csv) and [current budget curve](../results/fusion/budget_curve.csv) are corrected results. The historical [literature-guided budget curve](../results/literature/budget_curve.csv) is kept separately and is not overwritten or presented as a fusion outcome.
