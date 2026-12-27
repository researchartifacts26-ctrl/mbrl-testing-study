# LunarLander input selection

The available export contains 111,000 eligible episode rows from 222 runs. The CSV reconstruction preserves the complete decompressed export byte for byte. The original export's count-check function is retained unchanged. Eligible counts, failure counts, distinct input counts, distinct failing input counts, failure rates and run labels agree with the current main run-metric CSV for all 222 runs.

There are 153 clean-versus-compared run pairs with equal eligible execution counts. Another 28 available compared runs have no matching clean run in this verified export and are reported separately. The calculated 21 publication rows reproduce the working Supplementary Material 2 table `tab:selection_lunar`, including its run denominators and displayed values. Repetition means and observed ranges use the definition written in that supplement; no new statistical tests or confidence intervals are added.

The script retains separate set, frequency and sequence comparisons. It reports exact overlap of the saved input-recipe identifiers. All compared identifiers are disjoint, including sham. This does not establish a fault-driven change in selection or a matched change in task outcomes.

The executed broker hashes its complete `input_spec`. Condition, controller, role and policy seed are added to a separate request, and episode IDs have another construction. The frozen source files defining those operations are retained with hashes. However, this export contains neither per-test reset specifications nor original event-chain files. Their original export checks are provenance; they are not claimed as a new record-level revalidation here. The package therefore labels this output `recorded_input_id_overlap_reproduced` and keeps the missing payload qualification explicit.

Source archives:

- `LunarLander-20261221T012542Z-1-001.zip` supplies the exported identifiers/outcomes and coverage.
- `RQ7_Account_3_Crafter_LunarLander_CartPole(1).ipynb` supplies the original retained count checks.
- `EMSE_RQ7_Input_Selection_Export.zip` supplies the expected run identities, counts and source-head references.
- `EMSE_Online_Resource_2_S85_verified.tex` supplies the working table definition and comparison target. The [final-document checks](../../replication/validation/final_or2/SCOPE.md) are recorded separately.

No training, simulator call, agent inference or testing experiment was run. Selected-set overlap is not used to fill missing matched-failure results.
