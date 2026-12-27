# Connect4 inputs

These are the recorded inputs for N03: the revised 64-channel checkpoint, five fixed STARLA calibration corpora, and the native preparation used by the reference-corpus consumers. The 1,280 calibration games and 256 learning episodes are runtime inputs to the preserved procedures. N08 does not load them.

N03 checks `input_files.csv` and binds two recorded input paths before running the original source. The bindings keep the original manifests, corpus references and source checks unchanged. Use a Linux runtime where the required `/content/drive/MyDrive/mbrl-testing-revision` input locations can be created. The helper uses directory links where supported and copies the verified inputs where the filesystem does not support them. Existing matching inputs are reused; conflicting files are never replaced.

The native inference export and required update-128 checkpoint are included. The final update-256 optimizer/replay checkpoint is outside this lean input set because the original inference and preparation gates do not read it. Exact historical training continuation has a different scope.

`input_provenance.json` records source identities, file counts, path bindings and license information. Original upstream notices remain in the source archives. No separate model or data license was included in the supplied input archives.
