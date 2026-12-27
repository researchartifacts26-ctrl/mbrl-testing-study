# Pendulum native score analysis

This calculation fits 38 RLMutation comparisons using origin score vectors from nine foreign-block receipt files and the tenth block in the main Pendulum CSV records. The main reporting calculation covers 80 refits and lists these 38 comparisons separately because its input bundle lacks their complete origin vectors.

Inputs comprise 1,980 foreign-block episode scores, their block starts and lineage, 220 final-block episode records and the non-origin score suites. The analysis unit is the mean of 20 episode returns for each of ten trained blocks. `source/refit_native_scores.py` contains the source `native_refit`, `comparison` and non-origin `score_vectors` functions.

Run from the repository root:

```bash
python notebooks/support/pendulum/native_addendum/reproduce.py \
  --data results/Pendulum/native_addendum \
  --main-data results/Pendulum \
  --reporting-support notebooks/support/pendulum/reporting \
  --output analysis/Pendulum_native_addendum
```

The outputs are `native_38_additional_refits.csv`, `origin_block_scores.csv` and `validation.json`. All ten origin first-order tests and 28 boundary-search tests match the saved scientific fields under the source comparison tolerances. All 38 native kill decisions match. The calculation checks score sources without model execution, training or trajectory replay.

The two evaluator wrappers have different subject IDs because execution provenance is part of controller identity. The helper calculates both identity formulas, checks that their evaluation policies agree and requires matching trained-model IDs across the origin and non-origin suites.

The source Gaussian GLM treats groups as independent despite matched training seeds. An exact paired sign-flip value is reported as a separate diagnostic. Normal-tail probabilities stored as zero can reflect numerical underflow. These native comparisons are separate from the 342 common failure-rate comparisons and do not replace the saved decisions.

CSV inputs are under `results/Pendulum/native_addendum/normalized/`. The command uses the accompanying reporting support and refit functions; it does not require the extraction script.
