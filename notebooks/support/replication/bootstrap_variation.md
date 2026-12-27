# Bootstrap variation

Review date: 27 December 2026.

The additional saved-data checks found matching counts, denominators, repetition counts and means in the reviewed final-table fields. Some recalculated confidence-interval endpoints differ from the printed endpoints. All reviewed published and current endpoints are compatible with finite bootstrap sampling under the original estimators and saved observations, using the simultaneous diagnostic defined below. This supports retaining the observations and calculations with this qualification. It does not identify the unrecovered historical calling code or prove that randomness was the only cause of every difference.

## Checked tables

| Configuration | Online Resource 2 tables | Groups | Nonconstant interval pairs | Pairs differing at publication precision | Matching scalar fields |
|---|---|---:|---:|---:|---:|
| Taxi | R105 | 56 | 17 | 13 | 336 |
| Connect4 | R83, R107 | 48 | 42 | 17 | 168 |
| Cartpole | R102 | 24 | 22 | 17 | 72 |
| LunarLander | R84, R108 | 48 | 44 | 31 | 248 |
| Crafter | R87, R88, R111 | 61 | 52 | 24 | 174 |
| Pendulum | R112 | 36 | 19 | 3 | 216 |
| Total | | 273 | 196 | 105 | 1,214 |

A scalar check refers to a count, denominator, repetition count or displayed point estimate, as applicable to that table. It is not an independent experiment. The other 77 groups have their documented descriptive or unavailable-interval scope; no interval was added to make the table complete. FrozenLake R82 and the manuscript Figure 3 intervals already reproduce at publication precision and retain their separate verification records.

The compact per-configuration evidence is in [validation/bootstrap_variation_20261227](validation/bootstrap_variation_20261227/). Each folder contains the declared diagnostic plan, endpoint comparisons and independent exact-distribution review. `final_table_sources.csv` points to the calculation code and generated run inputs. The older `final_pdf_*` audit fields retain their original dated scope; current calculation/alignment fields record this review.

## Calculation calls

N08 reads the saved observations and invokes the original statistical functions. Published endpoints are comparison targets, never calculation inputs. No replacement observation, estimator, fault definition, denominator or scientific test is introduced.

| Configuration | Current invocation |
|---|---|
| Taxi | Original `_bootstrap`, 10,000 resamples, seed 20261222; numeric run order and original pairing settings. |
| Connect4 | Original `_bootstrap_mean`; source-derived loss seeds, seed 20261222 for additional tactical labels and corrected STARLA matches, and seed 20261221 for the five other matched frameworks. Exact labels and source hashes are in the receipt. |
| Cartpole | Existing original group-seeded bootstrap, base seed 20261221, 10,000 resamples and original source-row order. No new reporting estimator. |
| LunarLander | Original `bootstrap_mean`, 10,000 resamples, seed 20261222 and numeric tester-repetition order. |
| Crafter | Original `bootstrap_mean`, 10,000 resamples, seed 20261222 and numeric tester-repetition order; original H250 reducers supply the run inputs. |
| Pendulum | Original `bootstrap_group`, 10,000 resamples, separate five-run A/B resampling and equal source weights; the declared current label is `["matched_new_failure_rate", condition, framework]`. See the qualification below. |

For Taxi, Connect4, Cartpole, LunarLander and Crafter, the retained fixed-call outputs were reproduced without trying alternative seeds, labels or row orders. The exact historical final caller is not claimed to have been recovered. Repeating the declared current calls in the pinned environment produces the same current analysis; it does not guarantee bitwise identity with every printed interval.

### Pendulum seed binding

Online Resource 1 pages 19–20 specifies Pendulum sensitivity intervals obtained by resampling within the two execution batches. Page 21 also gives a general seed of 20261222 for additional matched/failure-type intervals. The retained Pendulum helper accepts a label and derives its seed from `SHA256([VERSION, label])`; it has no explicit integer-seed argument. The historical final matched label has not been recovered. The documents do not explicitly resolve this seed-binding difference.

The package therefore declares one current matched-rate label, specified before checking the results, and runs the unchanged original helper. Exact agreement with the historical call or the printed general seed is **not established**. This is a reproducible current invocation of the original estimator, not a claim that the historical binding was recovered. Its 216 checked scalar fields match, and all 38 published and 38 current endpoints pass both pointwise and simultaneous finite-bootstrap diagnostics. Three reversed-elite interval pairs differ: AdaStop's lower endpoint is 66.00% rather than 67.00%, FS's lower endpoint is 59.17% rather than 60.00%, and MDPMorph's upper endpoint is 95.00% rather than 94.17%.

These are conditional sensitivity intervals: the original interpretation assumes that the different execution conditions do not affect outcomes. STARLA's fixed-member row remains descriptive with nine repetitions, 108 pairs and missing repetition 3 from source A. No missing run is replaced by zero or by a new execution.

## Verification diagnostic

The diagnostic assesses the Monte Carlo variability of the finite bootstrap calculation. It does not replace the study's confidence intervals, hypothesis tests or multiplicity corrections.

For each complete nonconstant ten-run group, the empirical bootstrap-mean distribution was enumerated exactly with integer multiplicities. Pendulum instead uses the independent five-draw distribution in each recorded batch and their 50:50 combination. Distribution mass and moments were checked. Independent review checked the endpoint calculations. A second implementation used repeated exact convolution for all reviewed groups in Connect4, Cartpole, LunarLander, Crafter and Pendulum, and for the Taxi DLBT example. The Taxi review also checked all of its endpoint computations separately.

The original 10,000-resample, linear-percentile calculation uses adjacent order statistics 250/251 and 9750/9751. Beta order-statistic bounds give conservative Monte Carlo envelopes. The check reports pointwise 95% envelopes and a predeclared simultaneous 95% envelope family for each configuration, including both the published and current endpoints. The six family sizes are 68, 168, 88, 176, 208 and 76 endpoints respectively. This is not one study-wide 95% family. No random draws, alternate seeds or candidate-label searches were used for the diagnostic.

A printed two-decimal endpoint represents a rounding bin of plus or minus 0.005 percentage points. Compatibility means that this bin intersects the diagnostic envelope; it does not locate the unknown unrounded historical endpoint. Current unrounded endpoints were checked directly, with only a 1e-12 percentage-point arithmetic tolerance.

All endpoints pass their configuration's simultaneous check. Pointwise exceptions remain visible: Connect4 has one published and two current endpoints outside its pointwise envelopes, Cartpole has three published endpoints, and LunarLander has two published and five current endpoints. Taxi, Crafter and Pendulum have none. The full endpoint records identify every exception; none was removed or fitted to the manuscript.

Taxi's DLBT reward-sign lower endpoint illustrates the discrete-tail issue. Seven of its ten run proportions are zero, so an empirical bootstrap mean is exactly zero with probability 0.7^10. In a 10,000-resample calculation, the probability that its linear 2.5th percentile is strictly positive is about 2.515%. Both the printed 0.00% and the retained 0.02% lower endpoint are compatible with those same observations. This probability is a verification calculation, not a new scientific p-value.

## Preserved qualifications

Unavailable, unsupported, inconclusive and unresolved outcomes retain their original statuses. Measured zero counts are used only where the original evidence establishes a zero. Constant distributions and incomplete-run groups retain their original descriptive treatment.

The corrected Connect4 STARLA records are kept separate from superseded records. Cartpole controller profiles remain separate, and its QD-Testing action-swap matched comparison remains unresolved. LunarLander retains conditional verified-match denominators and distinct intervention strata. Crafter retains overlapping primary labels, episode-level symptoms, its conditional DLBT suffix, two nine-run matched groups, 42 unresolved replay cases and 17 inseparable composite cases. These scope limits are part of the analysis and are not repaired by the interval diagnostic.
