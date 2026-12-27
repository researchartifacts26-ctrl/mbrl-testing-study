# CartPole matched-fault records

The final saved matched-case results are calculated from CSV using the four unchanged original reporting and audit modules. The pinned candidate index and run inventory preserve 58,595 injected-failure candidates in 160 runs and the original 75,800 eligible injected-test denominator.

The final ledger contains 56,948 verified matches: 54,522 inherited failures and 2,426 new failures. All candidates were attempted. The remaining 1,647 cases belong to QD-Testing under dynamics-action-swap. Their classifications stay unresolved; that group has no reported mean or confidence interval. The other 15 groups use the original eligible-test denominators, equal run weights and whole-run bootstrap procedure.

The decoder restores every original case disposition from typed CSV and verifies the canonical ledger hash. The original reporting function calculates four CSV tables and two text reports; the adapter compares their hashes with the final saved report receipt. Source code hashes are checked before the calculation. This is reproduction of the recorded verification results, not a new verification of the underlying trajectories.

No agent inference, testing, training, new counterfactual executions or physical-input overlap calculations are performed by this route. The run inventory remains an ordinary CSV. The CSV schema describes factored constants and preserves absent fields separately from null values.
