# Pendulum matched intervals

R112 is calculated from saved matched-case CSV records using the source-stratified helper. Its 36 rows contain 359 run records and 4,228 matched cases. All 216 scalar fields match the publication. Of 19 interval pairs, 16 match at publication precision.

Three bounds differ: AdaStop elite-order lower is 66.00% in the calculation and 67.00% in the publication; FS elite-order lower is 59.1666666667% and 60.00%; MDPMorph elite-order upper is 95.00% and 94.17%. All 38 published and 38 calculated endpoints pass both pointwise and declared simultaneous finite Monte Carlo checks. Independent exact convolution matches all 152 diagnostic envelope limits.

Each complete group resamples five repetitions within source A and five within source B, with equal source weights and 10,000 resamples. The helper derives its seed from `SHA256([VERSION, label])`. The declared label is `["matched_new_failure_rate", condition, framework]`. No alternative label, seed or order was tested.

Online Resource 1 specifies within-batch sensitivity intervals on pages 19–20 and a general seed of 20261222 for additional intervals on page 21. The historical matched caller and its label are unavailable. Agreement with that binding or general seed is therefore unresolved. Finite Monte Carlo compatibility does not resolve this provenance limit. The sensitivity interpretation assumes that execution conditions do not affect outcomes.

Sixteen constant groups are descriptive. STARLA fixed-member has four source-A and five source-B repetitions, 108 pairs and no interval. Source-A repetition 3 has no eligible saved case. Repeated input IDs are distinct selected matched cases. Publication targets are used only for comparison after calculation.
