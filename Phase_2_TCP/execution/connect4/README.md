# MuZero–Connect4

`phase1.py` contains the episode runner, signals, orderings and metrics used by Phase 1. The experiment notebook contains the Phase 2 framework adapters.

Install the packages listed in `requirements.txt`. The notebook loads MuZero-General from `external/muzero-general` under the repository root and clones the upstream repository when that directory is absent. Checkpoint loading requires an exact match between the model parameters and the supplied weights.

The execution records do not identify a MuZero-General commit for this configuration. A compatible source checkout is required. The saved-data analysis uses the CSV inputs and does not load this model.
