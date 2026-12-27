# Input selection

The CSV export contains 119,996 eligible executions from 240 runs. Every retained row was compared with the corresponding original episode CSV on episode ID, canonical input ID, physical execution index, failure outcome, framework, condition and repetition. The original exporter’s count checks are retained unchanged.

The original runtime replaces the environment result’s preliminary case ID with the digest of `canonical_case`. The final key includes environment identity, world seed, action prefix, observation intervention and the declared setup/environment settings. It excludes the agent seed, condition, framework, repetition and execution identifier. The supplied data contain repeated canonical IDs under different agent seeds, consistent with this definition.

The reconstruction compares clean and non-clean runs only when their eligible execution counts agree. It reproduces all 18 rows of the current S8.5 table from 176 eligible comparisons. Four unequal-size comparisons remain excluded; neither arm is truncated. Means give each eligible repetition equal weight. The observed minimum and maximum are retained separately. No additional confidence interval or significance test is introduced.

All eligible comparisons have zero shared canonical input IDs. Actual world seeds are disjoint in 175 comparisons. GMBT, memory scaling, repetition 6 shares world seed 0; the recorded clean executions have zero prefix steps and the compared execution has nine. Their canonical IDs differ. These records are exported separately for inspection. Complete action-prefix payloads are not present in the episode CSVs, so this does not claim independent reconstruction of every canonical digest from its full input recipe.

Set equality, sequence equality and frequency equality are calculated separately. Selected-input overlap does not establish matched failure effects. The original component/replay analysis remains a separate reporting input.

The table comparison reference is the working `EMSE_Online_Resource_2_S85_verified.tex`. The implementation calculates the displayed values from the CSV records and uses that reference only for comparison. The [final-document checks](../../replication/validation/final_or2/SCOPE.md) are recorded separately.
