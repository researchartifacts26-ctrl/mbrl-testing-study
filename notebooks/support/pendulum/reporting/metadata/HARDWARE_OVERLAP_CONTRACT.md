# Controlling contract: source-by-hardware overlap, existing saved runs only

This contract was fixed after recovering the original session provenance and before computing any hardware-overlap p-values. Its eligibility rules use only recorded provenance and existing common-endpoint eligibility, never returns, failure fractions or p-values. The previously computed A/B-only comparisons remain an assumption-dependent sensitivity, not independent confirmatory evidence.

## Eligibility and preservation

The full descriptive cohort remains unchanged: 350 accepted tester runs, seven frameworks, five conditions, ten tester repetitions per method/condition. The 11 runs recorded across multiple hardware IDs remain in the main failure-rate tables, distributions and native evidence. They are not erased, replaced, rerun or relabeled as failures.

For each pre-existing within-condition framework pair:

1. Start with its ten accepted runs per framework, preserving exact failure counts and eligible episode denominators.
2. A run may enter hardware-overlap inference only if all observed session receipts are recovered, terminal receipt identity matches, and the run has exactly one recorded hardware ID. This does not imply that interrupted timing tails are recovered or that timing is comparable.
3. Define strata by `(source A/B, exact recorded hardware ID)`. Keep only strata containing at least one eligible run of both frameworks. Hardware IDs are not collapsed merely because two GPUs share a marketing name.
4. Record the exact retained/excluded store IDs and exclusion reasons, source/hardware allocation and per-group counts for every pair. Different pairs can have different overlap sets. Do not call these matched repetitions or ten-agent replications.
5. A pair with no shared stratum is held. Keep every one of the original 342 planned contrast slots in the same global Holm family; the 237 previously ineligible common-endpoint comparisons remain held.

The hardware subset is an explicitly changed, pair-specific estimand—not a hidden replacement of the all-ten-run result. Neither overlap selection nor hardware control proves random assignment to framework/hardware; interpretation remains post-hoc, observational and conditional on the saved assets and runtimes.

## Estimand and exact test

For shared stratum h, let nLh and nRh be the framework run counts and let d_h be the left-minus-right mean failure-fraction difference. Define outcome-independent information weights

`a_h = nLh*nRh/(nLh+nRh)` and `w_h = a_h / sum(a_h)`.

The overlap effect is `Delta = sum_h w_h*d_h`. Positive values indicate more observed task failures among the left framework's generated tests on the overlapping source/hardware profiles. It is not an estimate of a population of independent agents, unique defects, or native detector accuracy.

The null is equality of the conditional run-FR distributions between frameworks within every retained stratum. Under that null, labels are exchangeable inside each stratum, keeping nLh/nRh fixed. Enumerate the Cartesian product of all `choose(nLh+nRh,nLh)` allocations across retained strata. Recompute the same weighted statistic for every allocation and take the inclusive proportion with absolute statistic at least the observed absolute statistic. Arithmetic uses exact rational values and integer scaling. Since per-stratum group sizes may be unequal, do not assume a symmetric permutation distribution or mechanically double a one-sided p-value.

The weighted stratum contrast is centered at zero under this null. In contrast, shuffling labels within hardware strata while testing the uncentered all-run raw mean difference would generally be inappropriate with unequal hardware allocations, because that raw statistic's conditional null expectation need not be zero.

Report the weighted FR mean difference in percentage points and the weighted average of stratum-specific Cliff's deltas. Preserve the exact p-value numerator/denominator, allocation count and weights. Apply Holm to the unchanged 342 slots, with adjustment-only non-rejecting placeholders for held slots and null reported observed p-values for those held tests. No result of the source-only analysis changes this family or eligibility.

## Uncertainty and sparse strata

Use 10,000 deterministic independent run bootstrap resamples within each retained framework/source/hardware cell, holding counts and weights fixed, **only when every positive-weight cell has at least two observations**. If any retained cell has one run, a nonparametric bootstrap cannot estimate that cell's sampling variance: report the point effect and exact conditional permutation p-value, but withhold the effect CI with a specific singleton-cell reason. A degenerate bootstrap distribution also gets no uncertainty interval. These are pointwise exploratory intervals, not simultaneous confidence statements.

One observation per group can still contribute to a conditional label-permutation test under the common-distribution/exchangeability assumption; it does not support an empirical variance estimate for an effect interval. With sparse strata and the large declared family, tests may have coarse attainable p-values. Non-rejection remains non-equivalence.

## Remaining interpretation boundary

Hardware stratification controls the recorded runtime ID, not every unmeasured runtime or scheduling effect, and excludes mixed-hardware transitions only from this inferential subset. The analysis cannot establish deterministic numerical equality across GPUs, reconstruct lost timing tails, or convert adaptation/fidelity proxies into native-equivalent implementations. These limitations can be finalized as manuscript restrictions without launching experiments solely to obtain smaller p-values.

## Primary method sources

- SciPy `permutation_test`: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html — independent-sample null, exact allocation enumeration, inclusive ties.
- Winkler et al. (2014), *Permutation inference for the general linear model*, NeuroImage 92:381–397, DOI 10.1016/j.neuroimage.2014.01.060. Open full text: https://pmc.ncbi.nlm.nih.gov/articles/PMC4010955/ — exchangeability-block rationale.

The exact weighted subset statistic and eligibility audit above are specified here as this post-hoc analysis; they are not claimed to have been preregistered or implemented by the original experimental collector.
