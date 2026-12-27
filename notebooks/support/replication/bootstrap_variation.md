# Bootstrap variation

Saved-data calculations match the checked published counts, denominators, repetition counts and means. Some calculated confidence-interval endpoints differ from the printed endpoints. Both sets of endpoints are compatible with finite-bootstrap sampling under the estimators and observations, using the simultaneous diagnostic below. The exact historical calling code is unavailable, so this compatibility does not establish that randomness is the only cause of every difference.

## Tables

| Configuration | Online Resource 2 tables | Groups | Nonconstant interval pairs | Pairs differing at publication precision | Matching scalar fields |
| --- | --- | ---: | ---: | ---: | ---: |
| Taxi | R105 | 56 | 17 | 13 | 336 |
| Connect4 | R83, R107 | 48 | 42 | 17 | 168 |
| CartPole | R102 | 24 | 22 | 17 | 72 |
| LunarLander | R84, R108 | 48 | 44 | 31 | 248 |
| Crafter | R87, R88, R111 | 61 | 52 | 24 | 174 |
| Pendulum | R112 | 36 | 19 | 3 | 216 |
| Total | | 273 | 196 | 105 | 1,214 |

A scalar field is a count, denominator, repetition count or displayed point estimate. It is not an independent experiment. The other 77 groups have descriptive or unavailable-interval status. FrozenLake R82 and manuscript Figure 3 match at publication precision and have separate verification records.

[validation/bootstrap_variation_20261227](validation/bootstrap_variation_20261227/) contains the diagnostic plans, endpoint comparisons and exact-distribution checks. `final_table_sources.csv` identifies the calculation code and generated run inputs. Its `final_pdf_*` fields record document comparisons; calculation/alignment fields record the calculations described here.

## Calculation calls

N08 reads saved observations and calls the statistical functions listed below. Published endpoints are comparison targets only.

| Configuration | Invocation |
| --- | --- |
| Taxi | `_bootstrap`, 10,000 resamples, seed 20261222, numeric run order and the source pairing settings. |
| Connect4 | `_bootstrap_mean`; source-derived loss seeds, seed 20261222 for additional tactical labels and the selected STARLA matches, and seed 20261221 for the five other matched frameworks. Labels and source hashes are in the receipt. |
| CartPole | Group-seeded bootstrap, base seed 20261221, 10,000 resamples and source-row order. |
| LunarLander | `bootstrap_mean`, 10,000 resamples, seed 20261222 and numeric tester-repetition order. |
| Crafter | `bootstrap_mean`, 10,000 resamples, seed 20261222 and numeric tester-repetition order. H250 reducers supply the run inputs. |
| Pendulum | `bootstrap_group`, 10,000 resamples, separate five-run A/B resampling and equal source weights. The label is `["matched_new_failure_rate", condition, framework]`. |

The Taxi, Connect4, CartPole, LunarLander and Crafter checks repeated these fixed calls without testing alternative seeds, labels or row orders. These calls are deterministic in the specified environment. They do not establish the historical final caller or guarantee bitwise equality with every printed interval.

### Pendulum seed binding

Online Resource 1 pages 19–20 specifies within-batch resampling for Pendulum sensitivity intervals. Page 21 gives a general seed of 20261222 for additional matched/failure-type intervals. The Pendulum helper instead derives its seed from `SHA256([VERSION, label])` and has no integer-seed argument. The historical matched-rate label is unavailable. The documents do not resolve the relationship between these seed specifications.

The analysis uses the single label above, declared before the results were checked. Agreement with the historical call or the printed general seed is not established. All 216 scalar fields match. All 38 published and 38 calculated endpoints pass both pointwise and simultaneous finite-bootstrap diagnostics.

Three reversed-elite interval pairs differ: AdaStop's calculated lower endpoint is 66.00%, compared with 67.00% in the publication; FS's lower endpoint is 59.17%, compared with 60.00%; MDPMorph's upper endpoint is 95.00%, compared with 94.17%.

These sensitivity intervals assume that execution conditions do not affect outcomes. STARLA's fixed-member row is descriptive: nine repetitions, 108 pairs and no eligible case from source-A repetition 3. A missing run is not a zero outcome.

## Diagnostic method

The diagnostic measures Monte Carlo variability in the finite-bootstrap calculation. It is separate from the study's confidence intervals, hypothesis tests and multiplicity corrections.

For each complete, nonconstant ten-run group, the empirical bootstrap-mean distribution was enumerated exactly using integer multiplicities. Pendulum uses independent five-draw distributions within each batch, combined with equal weights. Distribution mass and moments were checked. A second implementation used exact convolution for all groups in Connect4, CartPole, LunarLander, Crafter and Pendulum, and for the Taxi DLBT example. Taxi's endpoint calculations also have separate checks.

The 10,000-resample linear-percentile calculation uses adjacent order statistics 250/251 and 9750/9751. Beta order-statistic bounds give conservative Monte Carlo envelopes. The diagnostic reports pointwise 95% envelopes and a declared simultaneous 95% family for each configuration, covering published and calculated endpoints. Family sizes are 68, 168, 88, 176, 208 and 76 endpoints, respectively. These are configuration-level families, not one study-wide 95% family. The diagnostic uses no random draws or searches over seeds or labels.

A printed two-decimal endpoint represents a rounding interval of ±0.005 percentage points. It is compatible when this rounding interval intersects the diagnostic envelope. This does not identify the unknown unrounded published endpoint. Calculated unrounded endpoints are checked directly with a tolerance of 1e-12 percentage points.

All endpoints pass their configuration's simultaneous check. Pointwise exceptions are listed in the endpoint records: Connect4 has one published and two calculated exceptions; CartPole has three published exceptions; LunarLander has two published and five calculated exceptions. Taxi, Crafter and Pendulum have none.

Taxi's DLBT reward-sign lower endpoint illustrates discrete-tail variability. Seven of ten run proportions are zero, so a bootstrap mean is exactly zero with probability `0.7^10`. With 10,000 resamples, the probability of a strictly positive linear 2.5th percentile is about 2.515%. Both the printed 0.00% and calculated 0.02% lower endpoint are compatible with these observations. This probability describes the bootstrap calculation; it is not a scientific p-value.

## Scope

Unavailable, unsupported, inconclusive and unresolved outcomes have separate statuses. Measured zero counts require evidence of zero outcomes. Constant distributions and incomplete groups use their specified descriptive treatment.

Connect4 STARLA uses its selected cohort; other cohorts are excluded from that comparison. CartPole controller profiles are separate, and QD-Testing's action-swap matched comparison is unresolved. LunarLander uses conditional verified-match denominators and separate intervention strata. Crafter has overlapping primary labels, episode-level symptoms, a conditional DLBT suffix, two nine-run matched groups, 42 unresolved replay cases and 17 inseparable composite cases. These limits also apply to the interval calculations.
