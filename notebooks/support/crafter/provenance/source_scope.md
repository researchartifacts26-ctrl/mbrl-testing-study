# Crafter source profile

The experiment uses the H250 configuration in `crafter_revision.config.overnight_settings` and the saved study manifest. The launcher compares their complete scientific settings before execution. The source package also contains a separate H540 profile; N06 and its saved results use H250.

`runtime/continuation_launcher.py` refreshes per-run reports after 100 records or 600 seconds. It refreshes the combined report after 900 seconds at a between-job opportunity. Execution commits and final reporting use the source package's execution functions.

The R2.1 setup amendment applies to saved-evidence reporting. The H250 experiment requires its specified Dreamer/JAX runtime. Native learning is disabled; missing native prerequisites have explicit statuses.

The Dreamer model identity includes the source-root path `/content/dreamerv3-pinned`. Use that path for the specified subject identity. Moving the source tree changes the identity even when the files are identical.

The default acting-cache route checks the cache metadata and binds file paths on a copy. It uses `DreamerSubject.load`, `Campaign.preflight` through `Campaign.execute`, and the execution loop. Source, device-tensor, policy, carry-reset, observation, replay and study-identity checks apply. This route provides no native archive audit or native learning. The archive route is selectable separately.

Cache loading and archive setup have different timing scopes. The cache adapter does not measure the setup/import time recorded for the archive execution.
