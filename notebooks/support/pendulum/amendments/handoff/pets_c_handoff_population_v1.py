"""Explicit population lineage for the one-asset PETS C recovery handoff.

This module never mutates a predecessor store, trains an asset, or monkey-patches
a frozen module.  It validates foreign completed block evidence, constructs
derived records under a new verdict ID, and privately binds the frozen native
algorithm to that ID while retaining the predecessor's exact sampling seed.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import types

import numpy as np

SCHEMA = "pets_c_msu_recovery_population_handoff_v1"
FAILED_LOGICAL_TID = "e2a3c08769820c8ab0f870151e6e1df632a52b974a6a85ecf2a691af268a599f"
RECOVERED_PHYSICAL_TID = "99e4af0df285a3cd36d1e45c3e0edc61f7f4768fbebac9473d5cfe11018ab2e4"
RECOVERED_SOURCE_ID = "e954bdac55a77c0ae7855a8ef01515b7b10fe346fe57db0980f558dd776653c0"
_TRACE_SHAPES = {
    "observations": (201, 3), "observed_observations": (200, 3),
    "physical_states": (201, 2), "actions": (200, 1),
    "proposed_actions": (200, 1), "rewards": (200,), "base_rewards": (200,),
}


class PopulationHandoffError(RuntimeError):
    pass


def _require(condition, message):
    if not condition:
        raise PopulationHandoffError(message)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _sha(path):
    value = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def _safe(root, relative):
    """Check an exact named dependency; no directory enumeration or unpickling."""
    root = Path(root).absolute()
    relative = Path(relative)
    _require(not relative.is_absolute() and ".." not in relative.parts,
             "Foreign evidence path must remain relative to its declared owner.")
    cursor = root
    for component in relative.parts:
        cursor = cursor / component
        _require(not cursor.is_symlink(), "Foreign evidence contains a symbolic link.")
    _require(root.resolve() == root and cursor.resolve().is_relative_to(root),
             "Foreign evidence owner or file path resolves outside its declared root.")
    _require(cursor.is_file(), "A named foreign evidence dependency is missing: " + str(cursor))
    return cursor


def _pin(pins, path, expected=None):
    path = Path(path).absolute()
    _require(path.is_file() and path.resolve() == path
             and not any(item.is_symlink() for item in (path, *path.parents)),
             "A foreign evidence file or ancestor is absent, aliased, or a symbolic link.")
    _require(path.stat().st_size <= 64 * 1024 * 1024,
             "A foreign evidence file exceeds the bounded single-file audit size.")
    observed = _sha(path)
    _require(expected is None or observed == expected, "Foreign evidence bytes changed: " + str(path))
    old = pins.setdefault(str(path), observed)
    _require(old == observed, "Foreign evidence changed during the read-only audit.")
    return observed


def predecessor_population_id(study_config, baseline):
    from pets_revision import _learning_population as frozen
    from pets_revision.methods_learning import settings_for
    overrides = deepcopy(study_config.method_settings.get("RLMutation", {}))
    context = types.SimpleNamespace(config=overrides, study_config=study_config,
                                    clean_subject=baseline, framework="RLMutation", training_block=1)
    return frozen._rl_population_id(context, settings_for("RLMutation", overrides))


def _validate_population_identity(identity, settings=None):
    _require(identity.get("schema") == SCHEMA, "Unknown population handoff identity.")
    body = {key: value for key, value in identity.items() if key != "population_verdict_id"}
    expected = "rlmutation_handoff_population_" + _digest(body)[:24]
    _require(identity.get("population_verdict_id") == expected,
             "Population handoff identity digest does not match its contents.")
    _require(identity.get("sampling_population_id") == identity.get("predecessor_population_id")
             and identity.get("population_verdict_id") != identity.get("sampling_population_id"),
             "A new verdict identity must retain, but not impersonate, predecessor sampling.")
    _require(identity.get("imported_training_blocks") == list(range(1, 10))
             and identity.get("freshly_evaluated_training_blocks") == [10],
             "This handoff supports nine sealed foreign blocks and one fresh block only.")
    recovery = identity.get("recovery_mapping", {})
    _require(recovery.get("logical_training_instance_id") == FAILED_LOGICAL_TID
             and recovery.get("physical_training_instance_id") == RECOVERED_PHYSICAL_TID
             and identity.get("recovered_learner_source_id") == RECOVERED_SOURCE_ID,
             "The population identity contains an unapproved recovery mapping or learner source.")
    if settings is not None:
        _require(identity.get("native_settings_sha256") == _digest(settings),
                 "Native settings changed after the handoff identity was sealed.")


def make_population_identity(predecessor_id, execution_id, recovery_mapping, verified_blocks, settings):
    """Bind verdict identity to the exact imported summaries and physical alias.

    The execution ID is created first by the coordinator.  Population identity
    additionally binds audited foreign lineages, avoiding a circular ID.
    """
    verified = sorted(verified_blocks, key=lambda item: item["block_evidence"]["training_block"])
    _require([item["block_evidence"]["training_block"] for item in verified] == list(range(1, 10)),
             "Exactly the completed predecessor blocks 1 through 9 must be supplied.")
    _require(all(item["block_evidence"]["population_verdict_id"] == predecessor_id for item in verified),
             "Foreign blocks belong to different predecessor populations.")
    _require(recovery_mapping.get("logical_training_instance_id") == FAILED_LOGICAL_TID
             and recovery_mapping.get("physical_training_instance_id") == RECOVERED_PHYSICAL_TID,
             "This handoff admits only the explicitly recovered block-10 MSU alias.")
    body = {
        "schema": SCHEMA, "execution_id": execution_id,
        "predecessor_population_id": predecessor_id, "sampling_population_id": predecessor_id,
        "native_settings_sha256": _digest(settings),
        "recovery_mapping": deepcopy(recovery_mapping),
        "recovered_learner_source_id": RECOVERED_SOURCE_ID,
        "imported_training_blocks": list(range(1, 10)), "freshly_evaluated_training_blocks": [10],
        "foreign_lineage_sha256_by_block": {
            str(item["block_evidence"]["training_block"]): _digest(item["lineage"]) for item in verified},
        "training_policy": "frozen native assets except one explicitly identified guarded MSU block-10 recovery",
        "evaluation_policy": "unchanged corrected C completed-asset evaluator",
        "sampling_policy": "predecessor baseline evaluation seeds retained for all ten blocks",
        "statistical_policy": "frozen RLMutation boundary, GLM/effect/power and HOM selection rules unchanged",
        "foreign_cost_policy": "source-owned costs retained; importing evidence creates no physical observation",
        "old_partial_block10_imported": False,
    }
    return {**body, "population_verdict_id": "rlmutation_handoff_population_" + _digest(body)[:24]}


def _block_header(old_context, baseline, row, expected_block):
    import pets_rl_c as old_c
    from pets_revision import _learning_population as frozen
    from pets_revision.methods_learning import settings_for
    _require(type(expected_block) is int and 1 <= expected_block <= 9,
             "Only predecessor blocks 1 through 9 can be imported.")
    _require(row.get("job") == old_c._job(expected_block)
             and row.get("status") == "pending_population", "Foreign block is incomplete or has another job.")
    expected_directory = Path(old_context["extension"]) / "units" / _digest(old_c._job(expected_block))
    _require(row.get("path") == str(expected_directory), "Foreign progress points outside its exact native unit.")
    index_path = _safe(expected_directory, "commit_manifest.json")
    _require(index_path.stat().st_size <= 8 * 1024 * 1024, "Foreign unit index exceeds bounded metadata size.")
    preliminary_index = json.loads(index_path.read_text())
    # The frozen verifier follows chunk pointers.  Validate those exact paths
    # before entering it, not after a potentially escaped dependency was read.
    for chunk in preliminary_index.get("chunks", []):
        _safe(expected_directory, chunk["path"])
    old_c._verify_progress_entry(old_context, baseline, row)
    result = row.get("result", {})
    evidence = deepcopy(result.get("block_evidence"))
    _require(isinstance(evidence, dict) and evidence.get("kind") == "rlmutation_block"
             and evidence.get("training_block") == expected_block, "Missing exact predecessor block evidence.")
    cfg = settings_for("RLMutation", old_context["config"].method_settings.get("RLMutation", {}))
    old_id = predecessor_population_id(old_context["config"], baseline)
    _require(evidence.get("population_verdict_id") == old_id and result.get("population_verdict_id") == old_id,
             "Foreign summary population identity does not match frozen native settings.")
    expected_starts = frozen.deterministic_starts(
        frozen.seed_for(old_id, expected_block, "baseline_evaluation"), cfg["evaluation_episodes"])
    _require(evidence.get("starts") == expected_starts, "Foreign baseline sampling changed.")
    configurations = frozen.rlmutation_configurations(cfg["probabilities"])
    _require([item.get("configuration") for item in evidence.get("mutants", [])]
             == [item["id"] for item in configurations], "Foreign first-order configuration order changed.")
    return evidence, cfg, configurations


def _asset_bindings(old_context, baseline, evidence, configurations, broker):
    from pets_revision import _learning_population as frozen
    from pets_revision._learning_common import base_training_request
    context = types.SimpleNamespace(config=deepcopy(old_context["config"].method_settings.get("RLMutation", {})),
        study_config=old_context["config"], clean_subject=baseline, framework="RLMutation",
        training_block=evidence["training_block"])
    requests = [("original", base_training_request(context), evidence["original_training_id"])]
    for configuration, member in zip(configurations, evidence["mutants"]):
        _require(member.get("operator") == configuration["operator"], "Foreign mutant operator label changed.")
        expected_pair = frozen.stable_id([evidence["original_training_id"], member["training_instance_id"]], "pair")
        _require(member.get("original_mutant_pair_id") == expected_pair, "Foreign original/mutant pair ID changed.")
        requests.append((configuration["id"], frozen.request_for_configuration(context, configuration,
                        evidence["training_block"]), member["training_instance_id"]))
    bindings = {}
    for label, request, expected_tid in requests:
        # This API explicitly forbids training.  Missing old assets are blockers,
        # never permission to create new learners during evidence import.
        asset = broker.prepare_existing(request, consumer="RLMutation_foreign_block_verification")
        _require(asset["training_instance_id"] == expected_tid and not asset.get("training_executed_this_call", False),
                 "A foreign block no longer resolves to its exact already-trained physical asset.")
        subject = asset["subject"]
        old_policy = old_context["execution_identity"]["evaluation_policy"]
        _require(subject.policy_id == _digest(old_policy), "Foreign completed-asset evaluation policy changed.")
        old_controller = _digest({"original_controller_id": subject.original_controller_id,
                                  "evaluation_policy_id": subject.policy_id,
                                  "execution_identity": old_context["execution_identity"]})
        bindings[label] = {
            "training_instance_id": expected_tid, "model_id": subject.model_id,
            "controller_id": old_controller,
            "subject_id": _digest({"model": subject.model_id, "controller": old_controller}),
            "asset_entry_sha256": _digest(asset["manifest"]),
            "asset_owner_project_root": asset.get("asset_owner_project_root"),
        }
    _require(evidence.get("training_seed") == requests[0][1]["training_seed"], "Foreign training seed changed.")
    return bindings


def _validate_episode(record, *, expected_id, expected_start, label, position, block, binding, unit_identity_hash):
    from pets_revision.task import validate_start
    expected_start = validate_start(expected_start)
    request = record.get("request", {})
    _require(record.get("episode_id") == expected_id and record.get("record_type") == "episode",
             "Foreign summary points to a non-episode or another episode.")
    _require(record.get("request_id") == _digest(request)
             and expected_id == _digest({"unit": unit_identity_hash, "request": record["request_id"]}),
             "Foreign episode/request identity is inconsistent.")
    _require(record.get("start") == expected_start and request.get("start") == expected_start,
             "Foreign physical start differs from the declared matched suite.")
    _require(request.get("key") == f"rlmutation/block_{block}/{label}/{position:05d}"
             and request.get("role") == "native_evaluation"
             and request.get("budget_scope") == "native_evaluation", "Foreign evaluation key/role/scope changed.")
    _require(request.get("env_options") == {} and not request.get("metadata")
             and request.get("action_prefix") is None and request.get("state_overrides") is None
             and request.get("planner_options") is None and request.get("hook_spec") is None,
             "Foreign baseline episode contains an undeclared intervention.")
    _require(record.get("training_block") == block and record.get("framework") == "RLMutation"
             and record.get("condition") == "clean" and record.get("tester_rep") is None,
             "Foreign episode belongs to another declared job.")
    _require(all(record.get(key) == binding[key] for key in ("subject_id", "model_id", "controller_id"))
             and request.get("subject_id") == binding["subject_id"],
             "Foreign evaluation was produced by a different physical asset/controller.")
    _require(record.get("process_error") is None and record.get("steps") == 200
             and record.get("oracle_eligible") is True and np.isfinite(record.get("return", np.nan)),
             "Foreign block contains an incomplete, nonfinite or process-error episode.")


def verify_foreign_block(old_context, baseline, row, broker, expected_block, heartbeat=None):
    """Full first audit: named chunk and trace bytes, all returns, all asset IDs.

    Returned records are data only.  The coordinator stores their receipt under
    its new root, never as fresh physical rows and never in the old C unit.
    """
    from pets_revision.persistence import CommitStore
    evidence, cfg, configurations = _block_header(old_context, baseline, row, expected_block)
    bindings = _asset_bindings(old_context, baseline, evidence, configurations, broker)
    unit = Path(row["path"])
    pins, small_pins = {}, {}
    index_path = _safe(unit, "commit_manifest.json")
    index = json.loads(index_path.read_text())
    _require(index.get("identity_hash") == _digest(index.get("identity")), "Foreign unit identity hash changed.")
    for path in (_safe(old_context["extension"], "manifest.json"), index_path):
        _pin(pins, path); small_pins[str(path)] = pins[str(path)]
    for chunk in index.get("chunks", []):
        _pin(pins, _safe(unit, chunk["path"]), chunk["sha256"])
    store = CommitStore(unit, index["identity"], read_only=True)
    records = store.records()
    final = records[-1]
    final_session_path = _safe(unit, "sessions/" + final["session_id"] + ".json")
    _pin(pins, final_session_path); small_pins[str(final_session_path)] = pins[str(final_session_path)]
    episodes = [item for item in records if item.get("record_type") == "episode"]
    by_id = {item.get("episode_id"): item for item in episodes}
    expected_count = (1 + len(configurations)) * int(cfg["evaluation_episodes"])
    _require(len(episodes) == len(by_id) == expected_count,
             "Foreign block has missing, duplicate or unaccounted physical episodes.")
    suites = [("original", evidence["original_episode_ids"], evidence["original_returns"],
               evidence["original_mean_return"])] + [
        (member["configuration"], member["episode_ids"], member["returns"], member["mean_return"])
        for member in evidence["mutants"]]
    consumed_ids = []
    for suite_index, (label, ids, returns, mean) in enumerate(suites):
        _require(len(ids) == len(returns) == len(evidence["starts"]) == int(cfg["evaluation_episodes"]),
                 "Foreign suite length differs from the frozen sampling profile.")
        _require(np.isfinite(np.asarray(returns, dtype=float)).all()
                 and float(np.mean(returns)) == float(mean), "Foreign suite mean/returns disagree.")
        for position, (episode_id, start, expected_return) in enumerate(zip(ids, evidence["starts"], returns)):
            record = by_id.get(episode_id)
            _require(record is not None, "Foreign summary names an absent physical episode.")
            _validate_episode(record, expected_id=episode_id, expected_start=start, label=label,
                position=position, block=expected_block, binding=bindings[label], unit_identity_hash=store.identity_hash)
            _require(record["scope_index"] == suite_index * len(ids) + position
                     and record["request"]["scope_index"] == record["scope_index"],
                     "Foreign episode scope position changed.")
            _require(float(record["return"]) == float(expected_return), "Foreign summary return differs from its episode.")
            trace = record.get("trace", {})
            trace_path = _safe(unit, trace["path"])
            _pin(pins, trace_path, trace["sha256"])
            with np.load(trace_path, allow_pickle=False) as archive:
                _require(set(archive.files) == set(_TRACE_SHAPES), "Foreign trace array names changed.")
                for key, shape in _TRACE_SHAPES.items():
                    values = archive[key]
                    _require(values.shape == shape and not values.dtype.hasobject and np.isfinite(values).all(),
                             "Foreign trace shape/dtype/finite-value check failed.")
                _require(float(sum(archive["rewards"].tolist())) == float(expected_return),
                         "Foreign raw rewards do not reproduce the committed return.")
                _require(float(sum(archive["base_rewards"].tolist())) == float(record["task_return"]),
                         "Foreign raw physical rewards do not reproduce the task return.")
            consumed_ids.append(episode_id)
            if heartbeat is not None and (position % 5 == 0 or position == len(ids) - 1):
                heartbeat.update(phase="auditing_foreign_C_block", training_block=expected_block,
                                 foreign_episode_traces_verified=len(consumed_ids), foreign_episode_traces_total=expected_count)
    _require(len(set(consumed_ids)) == expected_count, "Foreign suites reuse an episode as two independent observations.")
    # Recheck the seal after reading all dependencies; no concurrent predecessor
    # writer may be silently incorporated into this import.
    for path, sha in small_pins.items():
        _pin({}, path, sha)
    lineage = {
        "schema": SCHEMA, "training_block": expected_block,
        "predecessor_execution_id": old_context["execution_identity"]["execution_id"],
        "predecessor_population_id": evidence["population_verdict_id"],
        "source_unit": str(unit), "source_unit_identity_sha256": store.identity_hash,
        "source_last_commit": index["last_hash"], "source_progress_row_sha256": _digest(row),
        "source_block_evidence_sha256": _digest(evidence), "source_summary_sha256": _digest(row["result"]),
        "source_commit_manifest_sha256": pins[str(index_path)],
        "source_final_session": str(final_session_path),
        "source_final_session_sha256": pins[str(final_session_path)],
        "physical_episode_count": expected_count, "physical_episode_ids_sha256": _digest(consumed_ids),
        "asset_bindings": bindings, "raw_trace_audit": "all named trace bytes and numerical arrays verified at initial import",
        "source_file_pins_sha256": _digest(pins), "source_revalidation_pins_sha256": _digest(small_pins),
        "cost_scope": "foreign predecessor C costs retained at source; zero new physical evaluations attributed to import",
        "new_independent_training_replicates": 0, "new_physical_evaluations": 0,
    }
    return {"block_evidence": evidence, "lineage": lineage, "file_pins": pins,
            "revalidation_file_pins": small_pins}


def revalidate_foreign_block(old_context, baseline, row, broker, cached, expected_receipt_digest,
                             expected_block, heartbeat=None):
    """Reuse a sealed full audit, explicitly not a repeated raw-trace audit.

    Rechecks source journal/summary/session and current source asset bindings.
    The coordinator must pin expected_receipt_digest in its own immutable seal.
    """
    _require(_digest(cached) == expected_receipt_digest, "Saved foreign import receipt changed.")
    lineage = cached["lineage"]
    _require(_digest(cached["file_pins"]) == lineage["source_file_pins_sha256"]
             and _digest(cached["revalidation_file_pins"]) == lineage["source_revalidation_pins_sha256"],
             "Saved foreign dependency pins changed.")
    evidence, cfg, configurations = _block_header(old_context, baseline, row, expected_block)
    _require(evidence == cached["block_evidence"] and _digest(row) == lineage["source_progress_row_sha256"],
             "The predecessor summary no longer matches its sealed import.")
    for path, sha in cached["revalidation_file_pins"].items():
        _pin({}, path, sha)
    bindings = _asset_bindings(old_context, baseline, evidence, configurations, broker)
    _require(bindings == lineage["asset_bindings"], "Imported physical asset bindings changed.")
    if heartbeat is not None:
        heartbeat.update(phase="revalidating_sealed_foreign_C_block", training_block=expected_block,
                         trace_audit="inherited_from_initial_full_trace_audit")
    # Keep the receipt byte-stable.  Revalidation status belongs to the current
    # invocation receipt, not the original population identity.
    return deepcopy(cached)


def project_foreign_block(verified, population_identity):
    _validate_population_identity(population_identity)
    evidence = deepcopy(verified["block_evidence"])
    block = evidence["training_block"]
    _require(population_identity["foreign_lineage_sha256_by_block"].get(str(block)) == _digest(verified["lineage"]),
             "Foreign block lineage does not belong to the sealed new population.")
    _require(evidence["population_verdict_id"] == population_identity["predecessor_population_id"],
             "Foreign block is already relabeled or belongs to another predecessor.")
    evidence.update(predecessor_population_verdict_id=evidence["population_verdict_id"],
                    population_verdict_id=population_identity["population_verdict_id"],
                    sampling_population_id=population_identity["sampling_population_id"],
                    foreign_evidence=deepcopy(verified["lineage"]))
    return {"framework": "RLMutation", "status": "pending_population",
            "population_verdict_id": population_identity["population_verdict_id"],
            "block_evidence": evidence, "foreign_evidence_projection": True,
            "new_physical_evaluations": 0, "native_decisions": [],
            "cost_scope": "foreign predecessor C; not a new physical execution or additional repetition"}


def _clone(function, **bindings):
    namespace = dict(function.__globals__)
    namespace.update(bindings)
    result = types.FunctionType(function.__code__, namespace, function.__name__,
                                function.__defaults__, function.__closure__)
    result.__kwdefaults__ = deepcopy(function.__kwdefaults__)
    return result


def _alias_request(asset):
    """Match the one admitted logical request without lying about its asset ID."""
    if "logical_request" not in asset:
        return asset.get("request") or asset.get("manifest", {}).get("request") or {}
    alias = asset.get("handoff_alias", {})
    _require(alias.get("logical_training_instance_id") == FAILED_LOGICAL_TID
             and alias.get("physical_training_instance_id") == RECOVERED_PHYSICAL_TID
             and asset.get("training_instance_id") == RECOVERED_PHYSICAL_TID,
             "Unverified or unsupported logical/physical population alias.")
    _require(asset.get("manifest", {}).get("source_id") == RECOVERED_SOURCE_ID,
             "Recovered physical asset source identity changed.")
    logical = asset["logical_request"]
    _require(logical.get("training_block") == 10 and logical.get("training_seed") == 34010
             and logical.get("operators") == [{"operator": "MSU", "probability": 1.0, "site": "state_input"}],
             "Recovered alias is not the declared block-10 MSU request.")
    return logical


def _present_aliased_asset(ctx, request):
    matches = [asset for asset in getattr(ctx, "training_assets", [])
               if all(_alias_request(asset).get(key) == value for key, value in request.items())]
    _require(len(matches) <= 1, "More than one physical asset claims the same population request.")
    return matches[0] if matches else None


def run_native(ctx, cfg, population_identity):
    """Run a private binding of the frozen native algorithm; no source edits."""
    from pets_revision import _learning_population as frozen
    _validate_population_identity(population_identity, cfg)
    new_id = population_identity["population_verdict_id"]
    predecessor = population_identity["sampling_population_id"]
    _require(frozen._rl_population_id(ctx, cfg) == predecessor,
             "The frozen learner/settings no longer define the predecessor sampling ID.")

    def verdict_id(unused_context, settings):
        _require(_digest(settings) == population_identity["native_settings_sha256"],
                 "A private native invocation attempted different settings.")
        return new_id

    def retained_seed(*parts):
        if (len(parts) == 3 and parts[0] == new_id and type(parts[1]) is int
                and 1 <= parts[1] <= int(cfg["training_blocks"]) and parts[2] == "baseline_evaluation"):
            return frozen.seed_for(predecessor, parts[1], parts[2])
        return frozen.seed_for(*parts)

    population_assets = _clone(frozen._population_assets, _present_asset=_present_aliased_asset)
    runner = _clone(frozen.run_rlmutation_native, _rl_population_id=verdict_id,
                    seed_for=retained_seed, _population_assets=population_assets)
    result = runner(ctx, cfg)
    _require(result.get("population_verdict_id") == new_id, "Native result lost its handoff population identity.")
    return result
