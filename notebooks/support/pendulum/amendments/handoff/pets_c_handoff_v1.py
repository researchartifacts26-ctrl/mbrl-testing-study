"""Explicit RLMutation population handoff after one versioned MSU recovery.

The original A/B campaigns, predecessor C and recovered learner are read-only
dependencies. New work has its own execution/population identities and project.
No frozen package global, original journal, or failed training ID is rewritten.
"""
from __future__ import annotations

import copy
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import time
import types
import uuid
import zipfile

import numpy as np
import pets_rl_c as old_c
import pets_rl_c_multigpu_v2 as gpu
import pets_c_msu_recovery_v1 as recovery
import pets_c_handoff_assets_v1 as asset_module
import pets_c_handoff_population_v1 as population
from pets_revision.context import MethodContext
from pets_revision.persistence import CommitStore, Heartbeat, TRACE_ARRAYS
from pets_revision.util import EvidenceError, PrerequisiteBlocked, BudgetExhausted, plain, atomic_bytes

p, d, controller = old_c.p, old_c.d, old_c.controller
require = old_c._require
SCHEMA = "pets_rlmutation_explicit_msu_handoff_v1"
EXTENSION = "rlmutation_msu_handoff_v1"
RECOVERED_ID = "99e4af0df285a3cd36d1e45c3e0edc61f7f4768fbebac9473d5cfe11018ab2e4"
RECOVERED_SOURCE = "e954bdac55a77c0ae7855a8ef01515b7b10fe346fe57db0980f558dd776653c0"
COMPLETION_SHA = "967d88bcd33ad8441fd78e85f34734e8416b3e8dd6ad8ca6d3639989c1d4c82e"
RECOVERY_HELPER_SHA = "e02bc5613f674da50b1b68fb11d41e6d82a3ceb52010b9ab206ac0e721e076ef"
_LOADED_SHA = p._sha(Path(__file__))

POLICY = {
    "schema": SCHEMA,
    "common_testing_rerun": False,
    "shared_originals": "A-only read-only dependencies; never trained by this handoff",
    "recovered_MSU": "only block10 logical request maps to separately identified physical recovery asset",
    "training": "all other missing declared FOM/HOM requests use the unchanged frozen learner",
    "old_failure": "retained unchanged; no automatic retry under its failed ID",
    "old_blocks_1_9": "foreign completed evidence with verified provenance; no new physical episodes",
    "old_partial_block10": "retained as predecessor cost/evidence, not imported as new observations",
    "new_block10": "re-evaluate full matched original plus ten FOM baseline suites",
    "sampling": "retain predecessor population sampling identity for all baseline starts",
    "population": "new verdict identity binds recovery, implementation and foreign evidence",
    "statistics_and_HOM_selection": "unchanged frozen RLMutation procedure and settings",
    "evaluation": "existing completed-asset conditional reward guard, same neural FP32 computation",
    "timing": "retain actual hardware and predecessor/validation/new-work costs separately; no cross-GPU pooling",
    "automatic_retry": False,
    "analysis_and_core_merge": False,
}


def recovery_mapping():
    return {"logical_training_instance_id": recovery.KNOWN_FAILED_ID,
            "physical_training_instance_id": RECOVERED_ID,
            "physical_source_id": RECOVERED_SOURCE,
            "completion_sha256": COMPLETION_SHA,
            "mode": "explicit_variant_alias_not_an_original_asset_replacement"}


def _roots(original, old_project, recovered, project, diagnostic):
    roots = {"original": p._absolute(original), "old_c": p._absolute(old_project),
             "recovery": p._absolute(recovered), "project": p._absolute(project),
             "diagnostic": p._absolute(diagnostic)}
    for i, (left, a) in enumerate(roots.items()):
        for right, b in list(roots.items())[i + 1:]:
            p._separate(a, b)
    roots["B"] = roots["original"].parent / (roots["original"].name + "-pets-reps6-10")
    for name in ("project", "old_c", "recovery", "diagnostic"):
        p._separate(roots[name], roots["B"])
    require(roots["project"].name == "mbrl-testing-revision-pets-rlmutation-msu-handoff-v1",
            "Keep the dedicated handoff-v1 project name; do not rename a folder to bypass an error.")
    return roots


def _source_pins():
    gpu._verify_frozen_modules()
    require(p._sha(Path(recovery.__file__)) == RECOVERY_HELPER_SHA,
            "The successful recovery verifier implementation changed.")
    modules = (old_c, gpu, recovery, asset_module, population)
    pins = {Path(module.__file__): p._sha(Path(module.__file__)) for module in modules}
    pins[Path(__file__)] = _LOADED_SHA
    require(p._sha(Path(__file__)) == _LOADED_SHA, "Handoff source changed after import.")
    return pins


def _protected_files(roots, old_context):
    paths = [roots["original"] / p._RESULT_REL / "manifest.json",
             roots["original"] / p._NATIVE_REL / "training_index.json",
             old_context["extension"] / "manifest.json",
             old_context["extension"] / "progress.json",
             roots["old_c"] / p._NATIVE_REL / "training_index.json",
             old_context["extension"] / "training_failures" / recovery.KNOWN_FAILED_ID / "terminal.json",
             old_context["extension"] / "training_invocations" / recovery.KNOWN_FAILED_ID /
                recovery.OLD_INVOCATION_ID / "invocation.json",
             roots["recovery"] / "identity.json", roots["recovery"] / "completion.json",
             roots["recovery"] / "runtime_binding.json",
             roots["recovery"] / "production" / p._NATIVE_REL / "training_index.json"]
    return {str(path): p._sha(p._absolute(path)) for path in paths}


def _setup(original, old_project, recovered, project, diagnostic, *, create=False):
    roots = _roots(original, old_project, recovered, project, diagnostic)
    old_context = old_c._setup(roots["original"], roots["old_c"], roots["diagnostic"], create=False)
    require((old_context["extension"] / "manifest.json").is_file(), "Predecessor C manifest is missing.")
    manifest = old_context["manifest"]
    p._separate(roots["project"], manifest["historical_subject"]["source_dir"])
    require(not any((parent / p._RESULT_REL / "manifest.json").exists()
                    for parent in (roots["project"], *roots["project"].parents)),
            "The handoff project must not be inside an existing common-testing campaign.")
    pins = {**old_context["code_pins"], **_source_pins()}
    completion_path = roots["recovery"] / "completion.json"
    require(p._sha(completion_path) == COMPLETION_SHA, "The selected successful recovery receipt changed.")
    completion = recovery._read_sealed(completion_path)
    require(completion["status"] == "RECOVERED_ASSET_READY_FOR_EXPLICIT_C_HANDOFF"
            and completion["identity"]["training_instance_id"] == RECOVERED_ID
            and completion["identity"]["source_id"] == RECOVERED_SOURCE,
            "Recovery is not the exact completed version selected for this handoff.")
    rid = completion["identity"]
    require(rid["original_project"] == str(roots["original"])
            and rid["old_c_project"] == str(roots["old_c"])
            and rid["recovery_root"] == str(roots["recovery"]), "Recovery dependency roots differ.")
    config = old_c._configuration(roots["original"], roots["project"], manifest)
    config = replace(config, local_work_root="/content/pets_c_msu_handoff_work_v1")
    payload = {"schema": SCHEMA, "core_source_id": manifest["source_id"],
               "scientific_config_id": config.scientific_id,
               "predecessor_execution_identity": old_context["execution_identity"],
               "module_hashes": {Path(path).name: sha for path, sha in pins.items()},
               "policy": POLICY, "recovery_mapping": recovery_mapping(),
               "evaluation_policy": controller.policy_identity()}
    identity = {**payload, "execution_id": p._digest(payload)}
    extension = roots["project"] / EXTENSION
    protected = _protected_files(roots, old_context)
    frozen = {"schema": SCHEMA, "execution_identity": identity,
              "paths": {k: str(v) for k, v in roots.items()},
              "core_scientific_config": config.scientific(),
              "protected_input_sha256": protected,
              "read_only_dependencies": [str(roots[k]) for k in ("original", "B", "old_c", "recovery", "diagnostic")],
              "prior_A_B_complete": "user-reported; not independently re-executed or merged here",
              "analysis_execution_enabled": False}
    path = extension / "manifest.json"
    if path.exists():
        require(recovery._read_sealed(path) == frozen, "Handoff manifest or protected dependencies changed; no evidence was reset.")
    elif create:
        require(not (roots["project"] / p._NATIVE_REL / "training_index.json").exists(),
                "The new handoff root contains unowned native assets.")
        require(not extension.exists(), "Unowned/incomplete handoff folder exists; preserve it for review.")
        extension.mkdir(parents=True, exist_ok=False)
        recovery._sealed(path, frozen)
    runtime_policy = {**gpu._policy_identity(), "handoff_schema": SCHEMA,
        "training_resume": "new learner resumes only same GPU-family/software/precision; completed assets remain read-only",
        "evaluation_resume": "current-GPU gate mandatory; actual hardware retained in each session; no bitwise cross-GPU claim"}
    context = {**roots, "old_context": old_context, "manifest": manifest, "extension": extension,
        "config": config, "execution_identity": identity, "code_pins": pins,
        "reference": old_context["reference"], "known_source": old_context["known_source"],
        "frozen_extension_manifest": frozen, "protected": protected,
        "runtime_policy": runtime_policy, "completion": completion}
    context["runtime"] = gpu._runtime(context)
    context["_expected_runtime"] = context["runtime"]
    return context


def _verify(context):
    old_c._assert_owner(context)
    gpu._verify(context)
    for name, sha in context["protected"].items():
        require(p._sha(p._absolute(name)) == sha, "A read-only dependency changed: " + name)


def _load_baseline(context, heartbeat):
    from pets_revision.subject import load_subject
    baseline, loaded = load_subject(context["config"], heartbeat=heartbeat)
    require(baseline.subject_id == context["manifest"]["subject_id"]
            and {k: v for k, v in loaded.items() if k != "import_reused"} == context["manifest"]["historical_subject"],
            "Historical baseline differs from the frozen study.")
    return baseline


def _broker(context, baseline, heartbeat, profile=None, stage=None):
    def before_training(request, effective, logical_tid):
        _verify(context)
        require(stage in {"first_order", "population"}, "This phase is read-only for training.")
        require(logical_tid != recovery.KNOWN_FAILED_ID, "The failed MSU ID must never be trained again.")
        count = len(effective.get("operators", []))
        if stage == "first_order":
            require(effective.get("training_block") == 10 and count == 1,
                    "First-order continuation permits only missing block10 FOMs.")
        else:
            require(count == 2 and 1 <= int(effective.get("training_block", 0)) <= 10,
                    "Population continuation permits only declared source-selected HOM training.")
    def runtime():
        value = copy.deepcopy(gpu._runtime(context))
        value["gpu"]["capability"] = value["gpu"]["compute_capability"]
        return value
    return asset_module.HandoffAssetBroker(context["config"], baseline, context["manifest"]["source_id"],
        heartbeat, profile, context["original"], context["extension"],
        lambda raw: controller.FastGuardedSubject(raw, context["execution_identity"]),
        context["execution_identity"], old_c_project_root=context["old_c"], recovery_root=context["recovery"],
        old_execution_identity=context["old_context"]["execution_identity"],
        runtime_getter=runtime, before_training=before_training)


def _settings(context):
    from pets_revision.methods_learning import settings_for
    return settings_for("RLMutation", context["config"].method_settings.get("RLMutation", {}))


def _workload(context, baseline, broker):
    from itertools import combinations
    from pets_revision._learning_common import base_training_request
    from pets_revision._learning_population import rlmutation_configurations, request_for_configuration
    from pets_revision.methods_learning import prerequisite_plan
    cfg = _settings(context)
    pcs = old_c._prerequisite_context(context, baseline, 10)
    configurations = rlmutation_configurations(cfg["probabilities"])
    rows = []
    for configuration in configurations:
        request = request_for_configuration(pcs, configuration, 10)
        item = broker.resolve_request_identity(request)
        rows.append({"configuration": configuration["id"], **plain(item)})
    pairs = [(a["id"], b["id"]) for a, b in combinations(configurations, 2) if a["operator"] != b["operator"]]
    hom_combinations = min(len(pairs), int(cfg["max_higher_order_combinations"])) if cfg["include_higher_order"] else 0
    plans = [row for row in prerequisite_plan(context["config"].scientific())["plans"]
             if row.get("prerequisite") in {"shared_original_populations", "RLMutation_first_order", "RLMutation_higher_order"}]
    n = int(cfg["evaluation_episodes"])
    scope_caps = context["config"].method_settings.get("RLMutation", {}).get("scope_caps", {})
    return {"schema": SCHEMA, "A_B_common_testing_executions": 0,
            "recovered_MSU_training_executions": 0, "old_blocks_to_reference": list(range(1, 10)),
            "old_block10_partial_episodes_imported": 0,
            "block10_FOM_asset_inventory": rows,
            "block10_FOM_training_assets_still_needed_including_partial": sum(row["status"] != "complete" for row in rows),
            "new_block10_baseline_evaluation_episode_upper": (1 + len(configurations)) * n,
            "new_block10_baseline_environment_step_upper": (1 + len(configurations)) * n * 200,
            "first_order_stage_cannot_launch_HOMs": True,
            "native_population_is_separately_enabled": True,
            "HOM_combination_upper_if_all_eligible": hom_combinations,
            "HOM_training_asset_upper_before_existing_reuse": hom_combinations * int(cfg["training_blocks"]),
            "HOM_selection_depends_on_completed_first_order_population_tests": True,
            "frozen_native_workload_plans": plans,
            "native_population_evaluation_cap": scope_caps.get("native_population_evaluation", context["config"].native_population_evaluation_cap),
            "new_training_jobs_per_invocation_cap": context["config"].max_new_training_jobs_campaign,
            "current_GPU_validation_upper": {"disposable_profile_episodes": 2, "controller_gate_episodes": 2},
            "total_makespan_seconds": None,
            "reason_no_total_ETA": "adaptive boundaries/HOM selections and current hardware/Drive costs remain unobserved"}


def preflight(original, old_project, recovered, project, diagnostic):
    """Exact-file checks and declared inventory only; no experiment or Drive write."""
    context = _setup(original, old_project, recovered, project, diagnostic)
    baseline = d._light_subject(context["manifest"])
    broker = _broker(context, baseline, None)
    progress = old_c._progress(context["old_context"])
    for block in range(1, 10):
        row = progress["jobs"].get(p._digest(old_c._job(block)))
        require(row and row.get("status") == "pending_population" and row.get("result", {}).get("block_evidence"),
                "Expected completed predecessor block evidence is missing: " + str(block))
    return {"status": "PREFLIGHT_CHECKED_NO_EXPERIMENT", "read_only": True,
            "execution_id": context["execution_identity"]["execution_id"],
            "runtime": context["runtime"], "recovery_mapping": recovery_mapping(),
            "workload": _workload(context, baseline, broker),
            "saved_C_status": progress["status"], "source_block_trace_audit_pending": True,
            "training_started": False, "native_population_started": False}


def _cache_path(context, block):
    return context["extension"] / "foreign_blocks" / ("block_%02d.json" % block)


def _foreign_blocks(context, baseline, broker, heartbeat):
    old_progress = old_c._progress(context["old_context"])
    verified = []
    for block in range(1, 10):
        row = old_progress["jobs"].get(p._digest(old_c._job(block)))
        require(row is not None, "Predecessor block missing: " + str(block))
        path = _cache_path(context, block)
        heartbeat.update(phase="verify_foreign_block", training_block=block, reused=path.exists())
        if path.exists():
            cached = recovery._read_sealed(path)
            require(cached["execution_id"] == context["execution_identity"]["execution_id"], "Foreign-block cache identity differs.")
            item = population.revalidate_foreign_block(context["old_context"], baseline, row, broker,
                cached["verified"], expected_receipt_digest=p._digest(cached["verified"]), expected_block=block,
                heartbeat=heartbeat)
            # Keep the original audit/lineage identity stable across later rechecks.
            require(item["block_evidence"] == cached["verified"]["block_evidence"]
                    and item["lineage"] == cached["verified"]["lineage"], "Foreign evidence changed after its audit.")
            verified.append(cached["verified"])
        else:
            item = population.verify_foreign_block(context["old_context"], baseline, row, broker, block, heartbeat=heartbeat)
            recovery._sealed(path, {"schema": SCHEMA, "execution_id": context["execution_identity"]["execution_id"],
                                    "verified": item})
            verified.append(item)
        print("C handoff: predecessor native block", block, "/9 verified; no episode rerun.", flush=True)
    return verified


def _population_identity(context):
    path = context["extension"] / "population_identity.json"
    require(path.is_file(), "Run the explicit handoff/import cell before continuation.")
    value = recovery._read_sealed(path)
    require(value["execution_id"] == context["execution_identity"]["execution_id"], "Population execution identity differs.")
    return value


def prepare_handoff(original, old_project, recovered, project, diagnostic, *, confirm_previous_c_stopped=False):
    require(confirm_previous_c_stopped is True, "Confirm A/B, old C, recovery and previous handoff writers are stopped.")
    context = _setup(original, old_project, recovered, project, diagnostic, create=True)
    with old_c._ownership(context, "foreign_evidence_handoff_no_training", True):
        with Heartbeat(context["extension"] / "status.json", {"task": "C_handoff_readonly_dependencies"}, interval=30) as hb:
            hb = old_c._OwnedHeartbeat(context, hb)
            _verify(context)
            baseline = _load_baseline(context, hb)
            broker = _broker(context, baseline, hb)
            recovered = broker.verify_recovery_asset()
            verified = _foreign_blocks(context, baseline, broker, hb)
            predecessor = verified[0]["block_evidence"]["population_verdict_id"]
            identity = population.make_population_identity(predecessor, context["execution_identity"]["execution_id"],
                recovery_mapping(), verified, _settings(context))
            recovery._sealed(context["extension"] / "population_identity.json", identity)
            lineage = {str(block): p._sha(_cache_path(context, block)) for block in range(1, 10)}
            receipt = {"schema": SCHEMA, "status": "HANDOFF_VERIFIED_NO_PRODUCTION_STARTED",
                       "execution_id": context["execution_identity"]["execution_id"],
                       "population_identity": identity, "foreign_block_receipt_sha256": lineage,
                       "recovery_completion_sha256": COMPLETION_SHA, "recovered_physical_id": RECOVERED_ID,
                       "old_failure_retained": True, "old_partial_block10_imported": False,
                       "A_B_rerun": False, "new_physical_episodes": 0, "new_training_jobs": 0,
                       "trace_audit": "full initial source-block audit; later cache use rechecks source commits and asset bindings"}
            broker.verify_consumed()
            _verify(context)
            recovery._sealed(context["extension"] / "handoff_ready.json", receipt)
            result = {**receipt, "workload": _workload(context, baseline, broker),
                      "next_step": "Run current-GPU profile/gate, then explicitly enable block10 continuation."}
            print("C handoff verified: recovered MSU preserved; blocks1–9 referenced; production has not started.", flush=True)
            return result


def _handoff_ready(context):
    receipt = recovery._read_sealed(context["extension"] / "handoff_ready.json")
    identity = _population_identity(context)
    require(receipt["execution_id"] == context["execution_identity"]["execution_id"]
            and receipt["population_identity"] == identity and receipt["recovery_completion_sha256"] == COMPLETION_SHA,
            "Saved handoff receipt changed.")
    require(set(receipt["foreign_block_receipt_sha256"]) == {str(i) for i in range(1, 10)}, "Foreign block inventory changed.")
    for block, sha in receipt["foreign_block_receipt_sha256"].items():
        path = _cache_path(context, int(block))
        require(p._sha(path) == sha, "Foreign block receipt changed.")
        recovery._read_sealed(path)
    return identity


def profile_handoff(original, old_project, recovered, project, diagnostic, *, confirm_previous_c_stopped=False):
    require(confirm_previous_c_stopped is True, "Confirm no other C/handoff writer is active.")
    context = _setup(original, old_project, recovered, project, diagnostic)
    _handoff_ready(context)
    with old_c._ownership(context, "current_GPU_profile_and_controller_gate", True):
        _verify(context)
        result = gpu._profile_owned(context, context["runtime"])
        _verify(context)
        result["handoff_schema"] = SCHEMA
        return result


def _progress(context):
    path = context["extension"] / "progress.json"
    if path.is_file():
        value = p._read(path)
        require(value.get("schema") == SCHEMA and value.get("execution_id") == context["execution_identity"]["execution_id"],
                "New C progress belongs to another execution.")
        return value
    return {"schema": SCHEMA, "execution_id": context["execution_identity"]["execution_id"],
            "jobs": {}, "status": "handoff_ready", "analysis_executed": False}


def _save_progress(context, value):
    old_c._assert_owner(context)
    value["updated_at"] = p._now()
    p._atomic_json(context["extension"] / "progress.json", value)


def _unit_identity(context, baseline, block):
    from pets_revision.campaign import _job_identity
    corrected = controller.FastGuardedSubject(baseline, context["execution_identity"])
    job = old_c._job(block)
    identity = _job_identity(context["config"], job, corrected, context["execution_identity"]["execution_id"])
    identity.update(execution_protocol=SCHEMA, learner_source_id=context["manifest"]["source_id"],
                    evaluation_policy_id=p._digest(controller.policy_identity()),
                    population_identity=_population_identity(context))
    return corrected, identity


def _unit_error_check(context, root, identity):
    """Block explicit process errors even if progress publication was interrupted."""
    marker = context["extension"] / "terminal_execution_errors" / (root.name + ".json")
    require(not marker.exists(), "A recorded execution error requires review; automatic retry is disabled: " + str(marker))
    if (root / "commit_manifest.json").exists():
        store = CommitStore(root, identity, read_only=True)
        for row in store.records():
            require(not (row.get("record_type") == "episode" and row.get("process_error")),
                    "A committed native evaluation process error is retained; no automatic retry.")
            require(not (row.get("record_type") == "method_summary" and row.get("status") == "process_error"),
                    "A committed method process error is retained.")
    folder = root / "sessions"
    if folder.exists():
        paths = list(folder.iterdir())
        require(len(paths) <= 256, "Native session audit exceeds its declared bound; review required.")
        for path in paths:
            require(not path.is_symlink(), "Session symlink is not supported.")
            if path.is_file() and path.suffix == ".json":
                session = p._read(path)
                require(session.get("identity") == identity, "A foreign native execution session is present.")
                require(session.get("status") not in {"error", "process_error", "terminal_error"}
                        and not session.get("error"),
                        "A native execution session contains a retained error; no automatic retry.")


def _context_class(context, unit_root):
    original = MethodContext.execute
    namespace = dict(original.__globals__)
    def rollout(subject, start, **kwargs):
        # Source/asset checks run at invocation boundaries and before learning.
        # Do not re-read large Drive indexes for every physical episode.
        old_c._assert_owner(context)
        result = controller.rollout_with_numerical_telemetry(subject, start, **kwargs)
        old_c._assert_owner(context)
        if result.get("process_error"):
            folder = context["extension"] / "terminal_execution_errors"
            trace_path = folder / (unit_root.name + "_trace.npz")
            require(not trace_path.exists(), "An earlier execution failure trace is retained.")
            buffer = io.BytesIO()
            np.savez_compressed(buffer, **{key: result[key] for key in TRACE_ARRAYS})
            atomic_bytes(trace_path, buffer.getvalue())
            recovery._sealed(folder / (unit_root.name + ".json"), {
                "schema": SCHEMA, "execution_id": context["execution_identity"]["execution_id"],
                "recorded_at": p._now(), "process_error": result["process_error"],
                "trace_sha256": p._sha(trace_path), "automatic_retry_allowed": False,
                "oracle_eligible": False, "reason": "process_error_is_not_agent_failure"})
        return result
    namespace["rollout"] = rollout
    execute = types.FunctionType(original.__code__, namespace, original.__name__, original.__defaults__, original.__closure__)
    execute.__kwdefaults__ = copy.deepcopy(original.__kwdefaults__)
    return type("VersionedHandoffMethodContext", (MethodContext,), {"execute": execute})


def _verify_own_progress(context, baseline, row):
    block = row["job"]["training_block"]
    require(block in (10, None) and row["job"] == old_c._job(block), "Unexpected new native job.")
    root = context["extension"] / "units" / p._digest(old_c._job(block))
    require(row["path"] == str(root), "Native unit pointer leaves the new handoff project.")
    _, identity = _unit_identity(context, baseline, block)
    store = CommitStore(root, identity, read_only=True)
    records = store.records()
    require(records and store.index["last_hash"] == row["last_commit"], "Native progress does not match its commit chain.")
    final = records[-1]
    require(final.get("record_type") == "method_summary" and final.get("summary") == row["result"]
            and final.get("status") == row["status"], "Native terminal summary differs.")
    session = p._read(d._safe_file(root, "sessions/" + final["session_id"] + ".json"))
    require(session["identity"] == identity and session.get("status") == row["status"]
            and session.get("unobserved_tail_possible") is False, "Native terminal session is incomplete.")
    if row["status"] == "complete":
        require(store.index["complete"] is True, "Completed population lacks its durable completion flag.")


def _execute_native(context, baseline, broker, heartbeat, progress, block, population_identity, foreign):
    job = old_c._job(block)
    jid = p._digest(job)
    root = context["extension"] / "units" / jid
    corrected, identity = _unit_identity(context, baseline, block)
    _unit_error_check(context, root, identity)
    cls = _context_class(context, root)
    ctx = cls(context["config"], "RLMutation", "clean", block or 1, corrected, baseline, root,
        identity=identity, heartbeat=heartbeat, training_manager=broker, training_block=block, population_phase=block is None)
    if block is None:
        own = progress["jobs"].get(p._digest(old_c._job(10)))
        require(own and own["status"] == "pending_population", "Finish new block10 baseline evaluation first.")
        _verify_own_progress(context, baseline, own)
        ctx.population_records = foreign + [own["result"]]
        ctx.prior_native_results = ctx.population_records
    try:
        ctx.note({"kind": "explicit_handoff_provenance", "population_identity": population_identity,
                  "recovery_mapping": recovery_mapping(), "runtime": context["runtime"],
                  "old_partial_block10_observations_imported": False,
                  "cost_scope": "only new unit work; predecessor references are not zero-cost new executions"})
        with ctx.cost_scope("tester_execution"):
            result = population.run_native(ctx, _settings(context), population_identity)
        raw = str(result.get("status", "complete"))
        status = "pending_population" if "pending" in raw and "population" in raw else raw
        if status in {"completed", "finished"}:
            status = "complete"
        _verify(context)
        ctx.finish(result, status)
    except (PrerequisiteBlocked, BudgetExhausted) as exc:
        status = "blocked" if isinstance(exc, PrerequisiteBlocked) else "resource_limited"
        result = {"status": status, "reason": str(exc), "category": getattr(exc, "category", "resource_budget"),
                  "details": getattr(exc, "details", {})}
        old_c._assert_owner(context)
        ctx.finish(result, status)
    except Exception as exc:
        status = "process_error"
        result = {"status": status, "reason": str(exc), "exception": type(exc).__name__, "automatic_retry_allowed": False}
        old_c._assert_owner(context)
        ctx.finish(result, status)
    progress["jobs"][jid] = {"job": job, "status": status, "result": result, "path": str(root),
                              "last_commit": ctx.store.index["last_hash"]}
    progress["status"] = status
    _save_progress(context, progress)
    broker.verify_consumed()
    print("C handoff committed", "block10" if block == 10 else "population", ":", status, flush=True)
    return status


def run_handoff(original, old_project, recovered, project, diagnostic, *, stage="first_order",
                confirm_previous_c_stopped=False, confirm_run=False, confirm_higher_order_work=False):
    require(stage in {"first_order", "population"}, "Choose first_order or population.")
    require(confirm_previous_c_stopped is True and confirm_run is True, "Explicit stopped-writer and phase confirmations are required.")
    require(stage != "population" or confirm_higher_order_work is True,
            "Population work can select additional HOM training; inspect the visible upper bound and enable it explicitly.")
    context = _setup(original, old_project, recovered, project, diagnostic)
    identity = _handoff_ready(context)
    profile, gate = gpu._ready(context, context["runtime"])
    progress = _progress(context)
    require(progress.get("status") != "process_error" and not any(row.get("status") == "process_error" for row in progress["jobs"].values()),
            "A retained handoff process error requires review; unchanged reruns do not clear it.")
    if stage == "population":
        own = progress["jobs"].get(p._digest(old_c._job(10)), {})
        require(own.get("status") == "pending_population" and own.get("result", {}).get("block_evidence"),
                "Run the first-order cell to pending_population before enabling population continuation.")
    with old_c._ownership(context, "native_" + stage, True):
        _verify(context)
        invocation_id = uuid.uuid4().hex
        path = context["extension"] / "invocations" / (invocation_id + ".json")
        started = time.perf_counter()
        record = {"schema": SCHEMA, "invocation_id": invocation_id, "stage": stage,
                  "execution_id": context["execution_identity"]["execution_id"], "runtime": context["runtime"],
                  "started_at": p._now(), "status": "started", "unobserved_tail_possible": True,
                  "profile_id": profile["profile_id"], "gate_identity": gate["identity"],
                  "common_testing_started": False, "recovered_MSU_retrained": False}
        p._atomic_json(path, record)
        broker = None
        try:
            with Heartbeat(context["extension"] / "status.json", {"task": "C_explicit_handoff", "stage": stage}, interval=30) as hb:
                hb = old_c._OwnedHeartbeat(context, hb)
                baseline = _load_baseline(context, hb)
                broker = _broker(context, baseline, hb, profile, stage)
                broker.verify_recovery_asset()
                verified = _foreign_blocks(context, baseline, broker, hb)
                expected = population.make_population_identity(verified[0]["block_evidence"]["population_verdict_id"],
                    context["execution_identity"]["execution_id"], recovery_mapping(), verified, _settings(context))
                require(expected == identity, "Population lineage changed since handoff.")
                foreign = [population.project_foreign_block(item, identity) for item in verified]
                progress["foreign_blocks"] = [{"training_block": i + 1, "status": "pending_population",
                    "receipt": str(_cache_path(context, i + 1)), "new_physical_episodes": 0} for i in range(9)]
                block = 10 if stage == "first_order" else None
                previous = progress["jobs"].get(p._digest(old_c._job(block)))
                if previous and old_c._terminal(previous["status"], block):
                    _verify_own_progress(context, baseline, previous)
                    record["status"] = previous["status"]
                    record["existing_terminal_result_reused"] = True
                else:
                    record["status"] = _execute_native(context, baseline, broker, hb, progress, block, identity, foreign)
                broker.verify_consumed()
                _verify(context)
                _save_progress(context, progress)
            record["unobserved_tail_possible"] = False
        except (PrerequisiteBlocked, BudgetExhausted) as exc:
            record.update(status="blocked" if isinstance(exc, PrerequisiteBlocked) else "resource_limited",
                error={"type": type(exc).__name__, "message": str(exc), "category": getattr(exc, "category", None)},
                unobserved_tail_possible=False)
            progress["status"] = record["status"]
            progress["last_error"] = record["error"]
            _save_progress(context, progress)
        except Exception as exc:
            record.update(status="process_error", error={"type": type(exc).__name__, "message": str(exc)}, unobserved_tail_possible=False)
            progress["status"] = "process_error"
            progress["last_error"] = record["error"]
            _save_progress(context, progress)
        finally:
            record.update(last_observed_at=p._now(), observed_wall_lower_bound_seconds=time.perf_counter() - started,
                          new_training_jobs=broker.new_jobs if broker is not None else 0,
                          analysis_executed=False, cross_GPU_timing_pooling=False)
            p._atomic_json(path, record)
        return {"status": record["status"], "stage": stage, "progress": str(context["extension"] / "progress.json"),
                "invocation": str(path), "new_training_jobs": record["new_training_jobs"],
                "A_B_rerun": False, "recovered_MSU_retrained": False, "analysis_executed": False,
                "next_step": "Enable population stage after block10 pending_population; export review after population returns."}


def saved_status(project):
    extension = p._absolute(project) / EXTENSION
    path = extension / "progress.json"
    value = p._read(path) if path.is_file() else {"status": "not_started", "jobs": {}}
    population_row = value["jobs"].get(p._digest(old_c._job(None)), {})
    return {"read_only": True, "status": value["status"], "updated_at": value.get("updated_at"),
            "foreign_blocks": value.get("foreign_blocks", []),
            "new_native_jobs": [{"job": row["job"], "status": row["status"], "last_commit": row["last_commit"]}
                                for row in value["jobs"].values()],
            "native_population_status": population_row.get("status", "not_started"),
            "C_population_complete": population_row.get("status") == "complete",
            "last_error": value.get("last_error"), "analysis_executed": False,
            "A_B_completion": "user-reported; no A/B experiment or result merge is performed by this notebook"}


def export_review(project):
    """Bounded metadata export; not a full archive and never resumes an experiment."""
    extension = p._absolute(project) / EXTENSION
    require(extension.is_dir(), "No handoff metadata exists yet.")
    selected = []
    for name in ("manifest.json", "handoff_ready.json", "population_identity.json", "progress.json", "status.json"):
        if (extension / name).is_file():
            selected.append(extension / name)
    # Scope each enumeration to this new project's small metadata directories.
    for pattern, limit in (("foreign_blocks/*.json", 18), ("invocations/*.json", 8),
                           ("runtime_groups_v2/*/readiness.json", 4),
                           ("runtime_groups_v2/*/controller_gate/report.json", 4),
                           ("runtime_groups_v2/*/profile_receipt.json", 4),
                           ("training_failures/*/terminal.json", 6),
                           ("terminal_execution_errors/*.json", 6)):
        selected.extend(sorted(extension.glob(pattern), key=lambda x: x.stat().st_mtime, reverse=True)[:limit])
    content = {}
    for path in selected:
        rel = str(path.relative_to(extension))
        safe = d._safe_file(extension, rel)
        require(safe.stat().st_size <= 16 * 1024 * 1024, "Review metadata member exceeds the bound.")
        content[rel] = safe.read_bytes()
    content["saved_status.json"] = json.dumps(saved_status(project), sort_keys=True, indent=2).encode()
    inventory = {"schema": SCHEMA, "metadata_only": True, "training_and_episode_bytes_not_included": True,
                 "files": {name: hashlib.sha256(data).hexdigest() for name, data in content.items()}}
    content["review_inventory.json"] = json.dumps(inventory, sort_keys=True, indent=2).encode()
    output = Path("/content") / ("PETS_C_MSU_Handoff_Review_" + p._digest(inventory)[:12] + ".zip")
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, data in sorted(content.items()):
            member = zipfile.ZipInfo(name, date_time=(2026, 11, 28, 0, 0, 0))
            member.compress_type = zipfile.ZIP_DEFLATED
            member.external_attr = 0o100644 << 16
            archive.writestr(member, data)
    require(not output.exists() or output.read_bytes() == stream.getvalue(), "A different review ZIP occupies the selected path.")
    if not output.exists():
        atomic_bytes(output, stream.getvalue())
    return output
