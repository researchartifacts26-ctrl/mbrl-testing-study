# PETS Pendulum statistical closure: fixed-controller tester repetitions

This is a documented, post-hoc design correction, not a preregistered analysis and not a change to the experimental outcomes. It replaces the earlier paired sign-flip interpretation for common-endpoint comparisons. The earlier 342-row comparison file remains an immutable archived input.

**Status amendment before hardware-overlap p-values were computed:** the recovered original session receipts establish known within-A/B hardware heterogeneity. Consequently, the A/B-only calculations described below are retained solely as an assumption-dependent mixed-runtime-workflow sensitivity. They are not the final unqualified framework inference. The controlling hardware-overlap analysis is specified in `HARDWARE_OVERLAP_CONTRACT.md`; all 350 original runs remain in the main descriptive results.

## Why the common comparisons are not paired

The hash-bound original execution source constructs a separate RNG from `seed_from(study_config.seed, framework, condition, rep, stage)` (`context.py`, `MethodContext.__init__`; `util.py`, `seed_from`). Thus framework and condition participate in the random-stream identity. Equal repetition numbers do not identify shared test inputs, fitted nuisance blocks, or a common controller draw tape across frameworks. QD-Testing fixes controller draws *within* its trial using the complete job identity; this does not create cross-framework matching. GMBT explicitly starts from a shared deterministic fit and then uses independent tester sampling streams. Indago likewise conditions on a saved fit and uses its method-context RNG for search.

The original `statistics.py:compare_independent` and `analysis.py:analyze` already specify independent run-label permutation comparisons. The source's optional `paired_blocks` refuses to proceed without a verified genuine-matching manifest. The previous reporting addendum's paired sign-flip calculation therefore did not follow the verified design and is superseded, not presented as corroborating evidence.

## Statistical unit and scope

- Unit: one complete, eligible tester run, not an episode and not an independently trained agent.
- Primary endpoint: run failure fraction = failed eligible whole-frame evaluation episodes / all eligible whole-frame evaluation episodes, with the fixed finite 200-step base-task-return oracle `return <= -300`.
- Candidate set: the same 350 accepted runs, seven methods × five conditions × ten tester repetitions. No formerly held method is made eligible by a statistical test.
- Conditions are analyzed separately. The subject, controller and model identity must be single-valued within each condition. The whole collection must retain the same original execution-source identity and scientific-configuration identity.
- Population: repeated tester randomization conditional on the saved controller, condition, preparation/fitted assets and recorded protocol. Results do not estimate variation across independently trained PETS agents, causal fault prevalence, or detector accuracy.
- Independent pseudorandom streams and within-source exchangeability under the common-distribution null are modeling assumptions supported by the execution design, not mathematical facts proved by observed outcomes. All runs are deterministic given their seeds and assets.

## Source strata

A supplied repetitions 1–5 and B supplied repetitions 6–10 for every included method/condition. The scientific configuration ID is the same. The initial compact projection did not expose complete session hardware information, motivating A/B source strata. The recovered metadata now establish five runtime hardware IDs and 11 of the 350 candidate runs spanning multiple hardware IDs. Hardware mixes differ by framework within A/B; source stratification alone does not absorb this known imbalance.

Within each source stratum, the two compared frameworks contribute five independently randomized tester runs. The statistical analysis pools no episodes and does not pair equal-numbered repetitions. A/B receive fixed weights 1/2 each. These weights recover the ordinary mean across ten runs because the design is balanced.

Source stratification was a provenance safeguard selected before calculating its p-values, not an outcome-selected adjustment. It does not eliminate the now-known numerical-runtime confound. These source-only p-values and empirical bootstrap intervals require the additional unverified assumption that mixed hardware does not change the relevant outcome distributions and are clearly labeled assumption-dependent. No unqualified framework-superiority claim may rely on them.

The recovered original campaign manifest has SHA-256 `af8e44c0e1884c55ee655f795a908ca9572c7fedc4fb0570f41cdcdea34a1599`. Its canonical scientific configuration recomputes to the saved ID `ed0625b39bc06c051cd9356ecdcf23105eaa34aeaa38657b8719c5cdb8d2c82b`; the root seed is `20261110`. The source-derived context seeds for the 350 candidates are checked for collisions. This binds the intended seed construction to the effective saved configuration, but is not a complete runtime RNG-trace readback. The source deliberately excludes device/thread selectors from the scientific configuration ID; therefore equal IDs alone cannot certify hardware homogeneity.

## Test, effects and multiplicity

For each of the 105 eligible within-condition pairs:

1. Statistic: absolute difference between equal-source-weighted mean run failure fractions.
2. Null: within each source stratum, both frameworks' conditional run-metric distributions are identical, so labels are exchangeable. This is stronger than equality of means alone; the mean difference is the chosen test statistic.
3. Enumerate every allocation of five of the ten observations to the first framework in A and independently in B: `choose(10,5)^2 = 63,504` assignments.
4. Count assignments whose absolute statistic is at least the observed statistic, including ties. Fractions are scaled to common integer denominators before enumeration, avoiding floating-point tie decisions.
5. Report the mean difference in percentage points, pooled Cliff's delta for the balanced A/B mixture, and the equally weighted average of within-source Cliff's deltas. Positive values mean more observed task failures in the left framework's generated tests, not automatically better testing or a worse underlying agent.
6. Preserve the original 342-slot global Holm family. The 237 unavailable slots remain held and are given non-rejecting placeholders only inside adjustment. They are reported with null observed p-values, never as 237 measured p-values of one. No narrower 105-pair family is substituted.

The best possible nonzero two-sided p-value for this balanced exact design is `2/63504`; the corresponding first-step 342-family Holm bound is `342*2/63504`. This is a resolution fact, not observed significance or prospective power.

No paired Friedman/Nemenyi analysis is added: the required genuine matched blocks are absent. No additional omnibus test is needed as a gate for the declared Holm-controlled pairwise tests. No cross-condition or secondary-endpoint significance family is silently introduced.

## Confidence intervals

Use 10,000 deterministic nonparametric bootstrap resamples of complete tester runs, independently within each framework/source stratum, retaining five observations per source. Compute pointwise 95% percentile intervals for framework mean FR, pairwise mean differences and effect sizes. This is a stratified independent-run bootstrap, not a paired-repetition or episode bootstrap. Each item has a deterministic hash-derived RNG seed.

Intervals are exploratory and conditional; with only five observations per source they may have poor finite-sample coverage. They are not simultaneous 95% intervals and must not substitute for the globally adjusted test. A degenerate empirical/bootstrap distribution is retained as a descriptive fact but its collapsed interval is withheld as an uncertainty interval. Saturated CEM observations support the recorded all-failure result, not proof that the population failure probability is exactly one or that frameworks are equivalent.

## Native methods remain a separate analysis

Native claim units, prerequisites and source-specific decisions are not exchanged into this common FR family. In particular, RLMutation's training-score population test and power convention, μPRL's within-suite Fisher/McNemar outputs and across-training-pair eligibility rule, AdaStop's sequential paths, and CUSUM-RL's trajectory test must remain distinguishable. Their observations do not become additional independent controller replications, and native p-values are not averaged.

## Authoritative method references

- SciPy, `permutation_test`: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html (independent vs paired hypotheses, complete allocation enumeration, inclusive ties and floating-point caveat). The source-stratified Cartesian product is our explicit restriction of the independent allocation space.
- SciPy, `bootstrap`: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html (independent sample resampling and degenerate bootstrap distributions). We explicitly use percentile intervals, not claim BCa coverage.

These documentation references explain the computations. They do not independently verify this experiment's execution or runtime homogeneity.
