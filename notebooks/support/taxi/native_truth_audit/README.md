# Taxi AdaStop references

This calculation produces the Taxi AdaStop entries in manuscript Table 10 and Online Resource 2 R113. It reads saved native decisions and exhaustive subject/reference census returns from `results/Taxi/native_truth_audit`.

```bash
python notebooks/support/taxi/native_truth_audit/recalculate.py --data results/Taxi/native_truth_audit --output analysis/Taxi/native_truth_audit
```

The comparison sorts returns from all 300 default reset states for each frozen policy. Different return multisets establish a positive native reference. Each analysis unit is one sequential population comparison in an independent training block. The denominator includes resolved positive references. Non-rejection does not establish equivalence.

The inputs contain all 400 saved nonterminal-state returns for each required Q-table, decisions, state bindings and source hashes. Their provenance identifies source archives, campaign metadata checks and saved census-receipt checks.

AdaStop records use the field `truth_reason`. The generic reporting reader expects `truth_basis` and omits these comparisons. This calculation reads the AdaStop records directly.

The outputs are `adastop_reference_by_run.csv`, `adastop_reference_summary.csv` and `audit_receipt.json`. They compare saved returns without policy execution, raw-trajectory revalidation or complete journal-chain verification.
