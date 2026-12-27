# RLMutation score-vector reconstruction and refit validation

This supplement checks **80 of the 90 first-order native tests from saved per-episode returns**. It performs no training, rollout, Drive retrieval, or evidence repair. It does not replace the saved native decisions or put native algorithmic decisions into the 342-slot common-FR comparison family.

## What is independently reconstructed

The corrected C native-population store contains 21,600 checksummed episodes. Each request retains a cache key determined by configuration and environment, a training-block number and a suite-episode number. Extraction verifies the complete compact receipt inventory and pins; each selected request SHA256 and episode identity; the source-defined configuration/environment key; ten training blocks with exactly 20 episodes per suite; consistent trained-subject/model identities across environments; and identical saved start order within each training block.

The frozen normalized input contains 108 score vectors, each constructed from ten 20-episode suites. For the eight non-origin boundary environments, these supply the original and each of ten mutated configurations. Thus 80 tests have both complete input vectors. The statistical observations are **ten trained-block mean returns per group**, not 200 independent trained agents.

The portable calculation re-estimates original/mutant means, pooled sample variance, absolute Cohen d, the frozen source's Gaussian-GLM normal z statistic and two-sided p-value, source d-as-f ANOVA power convention, d/2 power diagnostic, native kill decision and matched-block exact sign-flip diagnostic. Its independent regression-design-matrix test checks the Gaussian coefficient/variance calculation separately from the closed-form implementation.

## What cannot be refitted from these supplied inputs

The origin environment reuses pre-existing baseline means from imported training blocks instead of executing new native-population episodes. The compact inventory contains only an older A/block 1 and corrected C/block 10 record store, not all imported baseline block payloads. The supplied metadata audit retains foreign-lineage hashes but not those complete earlier baseline score vectors. Consequently:

- Ten first-order origin-environment refits are held.
- Twenty-eight boundary-search refits are held because their left-hand reference is the unavailable complete original-baseline vector.
- The saved native tests for these 38 slots remain available. The separate native reproducer checks their z/d/p/decision arithmetic. That is not a reconstruction from original score vectors.

Missing vectors are not inferred from saved means, variances, z statistics or p-values. No conclusions about unavailable vectors are manufactured. Original native outcomes remain the reported source decisions even if a future validation disagrees.

## Method and inference boundary

The original source treats original and mutant training-score groups as independent for its Gaussian GLM, although corresponding blocks share training seeds. This refit preserves that **native source convention** and reproduces the paired sign-flip only as a separate diagnostic. Arithmetic agreement does not establish the independent-groups assumption, independent benchmark selection, causal identification, detector accuracy, or cross-configuration generalization. Boundary environments were selected by the native procedure, so this is validation of its saved operational decisions, not a fresh confirmatory test family.

Normal-tail p-values stored as 0 are numerical underflow, not exact zero probabilities. Native power diagnostics are not a substitute for uncertainty in the common-FR comparison. No eligible nontrivial first-order set and no higher-order results remain completed algorithmic dispositions, not missing experiments.

## Portable replay

Keep `refit_native_scores.py` next to `FROZEN_NATIVE_SCORE_VECTORS.json` and run:

```bash
python refit_native_scores.py --inputs FROZEN_NATIVE_SCORE_VECTORS.json --output native_score_refit_output
```

The output directory must be new. NumPy and SciPy are needed; no experimental packages are imported. The frozen-input SHA256 is `a7145afe40a9bff23a3f5f91f0c3115bc4334a381256e72f556da17599d1c742`. Runtime versions are recorded. The outputs include all 80 score-derived refits and all 38 held refit slots with explicit reasons.
