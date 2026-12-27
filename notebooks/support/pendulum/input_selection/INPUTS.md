# Pendulum input selection

The selected-episode CSVs contain the saved export. `expected_runs.csv` and `coverage.csv` specify its run inventory and count checks. Ordered-record CSVs contain the start objects, which are read through the Pendulum record reader.

The calculation extracts `validate_start` and `input_identity` from the source by AST, without importing the environment or agent. It checks each selected episode's order, outcome, run identity and initial state. Input overlap uses `float.hex(theta)`, `float.hex(omega)` and elapsed steps, excluding domain/history bookkeeping. Set, frequency and sequence equality are separate outputs.

Clean/comparison pairs must have equal eligible execution counts, as specified in the S8.5 analysis. Unequal pairs are listed and excluded without truncation or padding. Summaries give equal-weight means and observed ranges across eligible repetitions. These summaries have no confidence interval or significance test.

The calculation checks projected records without replaying physical trajectories. Selected-input overlap does not establish matched causal effects. The reference table is used only to compare calculated display values.
