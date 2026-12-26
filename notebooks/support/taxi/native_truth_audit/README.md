# AdaStop references

This calculation reproduces the Taxi AdaStop entries in manuscript Table 10 and Online Resource 2 R113. It reads the saved native decisions and exhaustive subject/reference census returns in `results/Taxi/native_truth_audit`.

```bash
python notebooks/support/taxi/native_truth_audit/recalculate.py --data results/Taxi/native_truth_audit --output analysis/Taxi/native_truth_audit
```

The original comparison sorts the returns from all 300 default reset states for each frozen policy. Different return multisets establish a positive native reference. Each analysis unit is one sequential population comparison in one independent training block. The denominator includes resolved positive references, and a non-rejection does not establish equivalence.

The compact inputs retain all 400 saved nonterminal-state returns for each required Q-table, the recorded decisions, state bindings, and source hashes. Their provenance records the source archives, checks against the final campaign metadata, and the earlier verification of the saved census receipts.

The original AdaStop records use `truth_reason`. The generic reporting path required `truth_basis`, so it omitted these native comparisons. This separate calculation preserves the original rule and leaves that reporting path unchanged.

The outputs are `adastop_reference_by_run.csv`, `adastop_reference_summary.csv`, and `audit_receipt.json`. This calculation compares saved returns. It does not execute policies, revalidate raw reference trajectories, or check full reference journal chains.
