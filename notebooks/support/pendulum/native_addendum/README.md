# Native score addendum

This addendum refits 38 saved RLMutation comparisons for which the original publication bundle did not contain complete origin score vectors. The nine retained foreign-block receipts supplied later contain those vectors. The final tenth block is read from the main Pendulum CSV records. The existing publication reproduction retains its original 80-refit/38-held scope and its saved targets.

The inputs are 1,980 retained foreign episode scores, their block starts and lineage, 220 existing final-block episode records, and the existing non-origin score suites. The analysis unit is the mean of 20 episode returns for each of ten trained blocks. The original `native_refit`, `comparison`, and non-origin `score_vectors` functions are copied without changes in `source/refit_native_scores.py`.

Run:

```bash
python notebooks/support/pendulum/native_addendum/reproduce.py \
  --data results/Pendulum/native_addendum \
  --main-data results/Pendulum \
  --reporting-support notebooks/support/pendulum/reporting \
  --output analysis/Pendulum_native_addendum
```

The output contains `native_38_additional_refits.csv`, `origin_block_scores.csv`, and `validation.json`. All ten origin first-order tests and all 28 boundary-search tests match the saved scientific fields under the original comparison tolerances. All 38 native kill decisions match. This is score-source verification; no model, training run, policy execution, or raw physical trajectory is replayed.

The earlier and final evaluator wrappers have different subject IDs because execution provenance is part of the original controller identity. The helper reconstructs both original identity formulas, verifies that the evaluation policies agree, and requires the same trained model IDs across the origin and non-origin suites. It does not relabel the imported observations as newly executed episodes.

The source Gaussian GLM retains its independent-group convention despite matched training seeds. The paired exact sign-flip value remains a separate diagnostic. Normal-tail probabilities stored as zero can reflect numerical underflow. These native comparisons do not extend the 342 common failure-rate comparison family or replace saved decisions.

Only `reproduce.py`, `provenance.json`, this file, and `source/refit_native_scores.py` are required as public support. The `results/normalized` directory is the additional CSV input. `export_saved.py` is the preparation script used to extract the supplied review archive; it is not needed for analysis reproduction.
