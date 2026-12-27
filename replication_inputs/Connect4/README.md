# Connect4 inputs

N03 uses the 64-channel checkpoint, five fixed STARLA calibration corpora and native reference inputs in this directory. The 1,280 calibration games and 256 learning episodes are execution inputs. N08 reads saved CSV results without loading these files.

N03 checks `input_files.csv` and binds two input paths before running the experiment. Use Linux with access to the required `/content/drive/MyDrive/mbrl-testing-revision` locations. The helper uses directory links where supported and copies the verified inputs otherwise. It accepts existing matching files and stops on conflicts.

The native inference export and update-128 checkpoint are included. The inference and preparation checks do not read the final update-256 optimizer/replay checkpoint. Resuming training from that final state requires the complete training checkpoint.

`input_provenance.json` records source identities, file counts, path bindings and license information. Upstream notices are in the source archives. The supplied input archives contain no separate model or data license.
