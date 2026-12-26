# Input selection

The selected-episode CSVs preserve the saved export exactly. `expected_runs.csv` and `coverage.csv` retain its run inventory and count checks. The separate ordered-record CSVs retain the original start objects; the calculation reads them through the main Pendulum record reader.

The unchanged `validate_start` and `input_identity` functions are extracted from the retained original source by AST, without importing the environment or agent. The calculation verifies every selected episode, its recorded order, outcome, run identity and exact initial state. It also checks input overlap using only `float.hex(theta)`, `float.hex(omega)` and elapsed steps, excluding domain/history bookkeeping. Set equality, frequency equality and sequence equality are reported separately.

Clean/comparison pairs must have equal actual eligible execution counts, as in the saved S8.5 analysis. Unequal pairs are listed, not truncated or padded. Summaries give equal-weight means and observed ranges across eligible repetitions. No additional confidence interval or significance test is introduced.

This checks the retained original projected records. It does not replay omitted physical trajectories or establish matched causal effects from set overlap. The reference table is used only after calculation to compare the displayed values.
