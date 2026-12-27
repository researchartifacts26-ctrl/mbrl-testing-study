# Runtime and recovery API

The experiment notebook is the supported entry point. The following interfaces are also available for inspecting or extending the implementation. Production evidence is finite JSON with explicit nulls and reasons; large numeric arrays are stored in compressed NPZ traces. Development fixtures cannot pass the production checkpoint gate.

## Configuration and execution

`crafter_revision.config.settings(**overrides)` merges the declared common and method settings, validates the prospective design, and resolves the owned inference-cache location. `scientific_config(config)` removes operational paths and worker assignments; native input manifests and exposure are separately identified in the affected jobs.

`crafter_revision.campaign.run(config, mode=..., reps=None, frameworks=None, conditions=None, stages=None)` executes `preflight`, `profile`, `validate_first`, `continue_campaign`, or `analyze_only`. An unchanged compatible configuration reuses the resident campaign and restored model in the same Python process. `release_resident()` releases that model when required. `progress(config)` reads compact status files.

`crafter_revision.analysis.review(config, reps=[...])` is a CPU-only reader. It reads committed evidence and writes review exports without importing JAX, restoring an agent, fitting a tester, launching native learning, or changing experiment progress.

## Framework context

- `ctx.evaluate(case, key=..., role='search', parent_id=None, metadata=None, subject=None)` executes a valid case once. The stable key and full request identity allow an exact committed result to be reused after interruption. An actual unfinished attempt remains charged. `subject='clean'` selects a comparison control; a verified native receipt selects a separately identified learned subject.
- `ctx.remaining`, `ctx.evaluation_cap` and `ctx.exhausted` expose the applicable physical-execution budget.
- `ctx.checkpoint(state, decisions=None)` saves adaptive state and tester RNG. `ctx.emit_decision(record)` saves native/property/population decisions separately from episode outcomes.
- `ctx.prepare(kind, identity, builder)` creates or reuses a verified immutable tester artifact. The builder receives an output directory. `ctx.reference_dataset(split, condition_specific=True)` obtains a correctly identified calibration or external learning-history dataset.
- `ctx.load_trace(row, keys=None)` verifies and stages the referenced trace, then loads only the requested arrays when keys are supplied. It avoids repeatedly transferring a freshly written local trace.
- `ctx.set_status(status, reason=None)` records completion, budget exhaustion, pending prerequisites, scientific inapplicability, inconclusive evidence, or an execution error. A status is not a substitute for a native decision.
- `ctx.heartbeat(**fields)` updates actual step/episode/update counters; liveness remains separate from progress.

Cases contain a world seed, an agent seed, a complete authentic action prefix or declared setup controller, the full policy horizon, and any named observation/environment intervention. `canonical_case` excludes agent sampling seed from the distinct physical-case identity; the stochastic execution has a separate ID.

`crafter_revision.search.run_framework(ctx, state=None)` dispatches the eleven search, robustness and metamorphic methods. `crafter_revision.native.run_framework(ctx, state=None)` dispatches the seven statistical, learning and specification methods. Native learners are obtained through `NativeAssetManager` in `native_assets.py`; no implicit learner is attached to a context.

## Subject and physical runner

`DreamerSubject.load(staged_manifest, config, heartbeat=None)` restores actual source tensors and creates the resident acting model. `verify_restore(config)` performs the substantive restore/controller gate. `reset(seed)`, `act(...)`, `observe_executed_action(action)` and `synchronize()` preserve source recurrent and stochastic semantics. `switch_checkpoint(staged_manifest)` accepts only supported compatible native subjects. `base_identity`, `base_raw_config` and `base_staged_manifest` remain the immutable historical baseline.

`CrafterEpisode(config, heartbeat).run(subject, case, condition=..., trace_path=..., on_step=...)` executes the authentic environment. Traces preserve actions, rewards, observations, semantic features, physical/RNG/history fingerprints and source-specific evidence. Handover values and policy-suffix outcomes are separately recorded.

`subject.run_learning_job(job_spec, output_dir, heartbeat, resume_manifest)` delegates to the complete source learner. Exact recovery of a started job requires its native snapshot, not merely an acting checkpoint. Newly seeded historical continuation is explicitly a different claim from recovery of that started job.

## Immutable exports and multiple workers

`persistence.export_completed_runs(config, export_dir, reps=None, frameworks=None)` and `persistence.import_completed_export(export_dir, destination_task_root)` operate on completed immutable raw-result histories and verify their IDs/hashes. Review diagnostic ZIPs contain representative evidence and are not substitutes for these merge exports. Native learner/replay weights and shared fitted assets are separately identified and are not copied by a result merge. The merge is for analysis of completed work, not migration of a live native training process. Shared Drive path strings do not establish a cross-account lock. A deterministic job has one owner.
