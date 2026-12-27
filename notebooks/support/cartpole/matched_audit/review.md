# CartPole matched-fault records

The matched-case calculation reads CSV records through four reporting and audit modules. The candidate index contains 58,595 injected-failure candidates in 160 runs. The denominator is 75,800 eligible injected tests.

The matched-case file contains 56,948 verified matches: 54,522 inherited failures and 2,426 new failures. All candidates were attempted. The remaining 1,647 cases are QD-Testing dynamics-action-swap cases with unresolved classifications. That group has no reported mean or confidence interval. The other 15 groups use eligible-test denominators, equal run weights and whole-run bootstrap intervals.

The decoder reads typed CSV case dispositions and checks the canonical ledger hash. The reporting function calculates four CSV tables and two text reports; their hashes are compared with the saved report receipt. Source hashes are checked before calculation.

The calculation checks recorded results without replaying trajectories, running agents or generating counterfactual cases. It does not calculate physical-input overlap. The CSV schema describes factored constants and distinguishes absent fields from null values.
