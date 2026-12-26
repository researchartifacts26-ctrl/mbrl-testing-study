"""Data-only compactors for the CURRENT MuZero--LunarLander event journal.

The caller must verify the current head against its frozen receipt, then pass
each referenced event through :func:`verify_event_bytes` exactly once.  These
functions neither open files nor import, run, repair, or resume the experiment.
Raw observations, actions, policy features and RNG states are never retained in
the compact output.  Packed ndarray tags are hashed but NEVER deserialized.

Missing values stay missing/null; a string, integer or NaN is not a Boolean.
Saved assertions and independently recomputed checks have separate fields.
This module intentionally has no filesystem/checkpoint implementation: the
orchestrator owns immutable per-head chunks and restart cursors.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter
import math

from .core import schema


EXTRACTOR_SCHEMA = "lunar_current_event_compact_v1"
COMMON_FRAMEWORKS = frozenset({
    "QD-Testing", "MDPFuzz", "CureFuzz", "GMBT", "Indago", "MDPMorph", "pi-Fuzz",
})
EXCLUDED_ROLES = frozenset({
    "calibration", "training", "native_prefix", "reference", "counterfactual",
    "native_evaluation",
})
OBSERVATION_INTERVENTIONS = (
    "nr_attack", "sensor_script", "sensor_absolute_script", "sensor_bias",
    "sensor_noise_std", "action_noise_probability",
)
COVERAGE_DEFINITION = {
    "id": "lunar_coarse_observation_grid_v1",
    "fields": ["x", "y", "vx", "vy", "angle", "angular_velocity",
               "left_contact", "right_contact"],
    "scales": [1.0, 1.0, 2.0, 2.0, math.pi, 2.0, 1.0, 1.0],
    "finite_boundaries": [-1.0, -0.25, 0.25, 1.0],
    "cartesian_bin_count": 5 ** 6 * 4,
    "cell_encoding": "left-to-right mixed radix: six base-5 digits then two base-2 digits",
    "meaning": "Descriptive occupancy only; not reachable state coverage, simulator-state coverage or root-fault diversity",
}
RESET_KEYS = frozenset({
    "case", "rng_before", "rng_after", "initial_force", "physical",
    "observation", "episode_boundary_only", "reset_id",
})
EVIDENCE_ID_FIELDS = frozenset({
    "episode_id", "episode_ids", "evidence_episode_ids", "evidence_ids",
    "evidence_ids_exact", "dataset_split_id", "training_instance_id",
    "original_training_id", "mutant_training_id", "original_mutant_pair_id",
    "population_verdict_id", "reference_id", "input_ids",
})
TRACE_LIKE_FIELDS = frozenset({
    "trace", "observations", "physical_observations", "physical_states",
    "actions", "proposed_actions", "policy_features", "rng", "rng_state",
    "rng_before", "rng_after", "visit_distributions", "backup_audit",
    "q_values", "visit_counts", "action_prefix", "sensor_script",
    "sensor_absolute_script", "root_values", "rewards", "raw_rewards",
})


def _require(condition, message):
    if not condition:
        raise schema.SchemaError(message)


def _mapping(value, name):
    _require(type(value) is dict, name + " must be a JSON object")
    return value


def _hash(value, name):
    _require(type(value) is str and schema.HEX64.fullmatch(value) is not None,
             name + " must be a lowercase SHA-256 digest")
    return value


def _optional(mapping, key, kind, missing, *, prefix="", minimum=None):
    name = prefix + key
    if key not in mapping:
        missing.append(name)
        return None
    value = mapping[key]
    if value is None:
        return None
    if kind == "bool":
        _require(type(value) is bool, name + " must be bool or null")
    elif kind == "int":
        _require(type(value) is int, name + " must be int or null")
    elif kind == "number":
        _require(type(value) in (int, float) and math.isfinite(value),
                 name + " must be a finite number or null")
    elif kind == "str":
        _require(type(value) is str, name + " must be string or null")
    else:
        raise AssertionError("Unsupported field kind")
    if minimum is not None:
        _require(value >= minimum, name + " is below its supported minimum")
    return value


def _metadata(value, *, max_list=128, depth=0):
    """Keep small scalar metadata, replacing large/trace content by hashes."""
    _require(depth <= 80, "Metadata nesting exceeds bound")
    if value is None or type(value) in (bool, int):
        return value
    if type(value) is float:
        _require(math.isfinite(value), "Nonfinite metadata value")
        return value
    if type(value) is str:
        if len(value) <= 8192:
            return value
        return {"sha256": schema.digest(value), "characters": len(value),
                "omitted": "long_string"}
    if type(value) is list:
        if len(value) > max_list:
            return {"sha256": schema.digest(value), "count": len(value),
                    "omitted": "long_list"}
        return [_metadata(v, max_list=max_list, depth=depth + 1) for v in value]
    _mapping(value, "Metadata")
    if any(k.startswith("__") and k.endswith("__") for k in value):
        return {"sha256": schema.digest(value), "omitted": "packed_data_not_interpreted",
                "tags": sorted(value)}
    result = {}
    for key, item in value.items():
        _require(type(key) is str, "Metadata key must be string")
        if key in TRACE_LIKE_FIELDS:
            result[key] = {"sha256": schema.digest(item),
                           "count": len(item) if type(item) is list else None,
                           "omitted": "trajectory_or_rng_data"}
        else:
            result[key] = _metadata(item, max_list=max_list, depth=depth + 1)
    return result


def _base(event, unit, reference, record_type):
    _mapping(event, "Event")
    _mapping(unit, "Unit")
    _mapping(reference, "Event reference")
    _require(event.get("record_type") == record_type, "Unexpected record type")
    _require(type(reference.get("index")) is int and reference["index"] >= 0,
             "Event index must be a nonnegative integer")
    _hash(reference.get("hash"), "Event reference hash")
    schema.safe_relative_path(reference.get("path"), expected_prefix="events")
    _require(reference["path"] == f"events/{reference['index']:06d}_{reference['hash']}.json.gz",
             "Event reference filename differs from index/hash")
    result = {k: unit.get(k) for k in ("unit_id", "framework", "condition", "tester_rep")}
    _require(type(result["unit_id"]) is str and bool(result["unit_id"]), "Missing unit ID")
    _require(type(result["framework"]) is str, "Missing framework")
    _require(type(result["condition"]) is str, "Missing condition")
    _require(type(result["tester_rep"]) is int and result["tester_rep"] >= 1,
             "Invalid tester repetition")
    if result["unit_id"].endswith("_validation"):
        result["unit_id"] = result["unit_id"][:-11]
    return {**result, "record_type": record_type, "event_index": reference["index"],
            "event_sha256": reference["hash"], "event_relative_path": reference["path"],
            "compact_schema": EXTRACTOR_SCHEMA}


def verify_event_bytes(data, reference, index, identity, *,
                       max_uncompressed_bytes=schema.MAX_JSON_BYTES):
    """Verify one gzip envelope against one CURRENT-head reference.

    Returns the event record (not its envelope).  The caller must have run
    ``schema.validate_head`` so the whole reference chain is known contiguous.
    This function accepts no filesystem path and has no previous-head fallback.
    """
    payload = schema.load_envelope_bytes(data, compressed=True,
        max_uncompressed_bytes=max_uncompressed_bytes)
    schema.validate_event(payload, reference, index, identity)
    return payload["event"]


def _vector8(value):
    """Flatten only literal JSON nesting, never decode an ndarray payload."""
    values = []
    def visit(item, depth=0):
        if depth > 6:
            return False
        if type(item) is list:
            return all(visit(x, depth + 1) for x in item)
        if type(item) not in (int, float) or not math.isfinite(item):
            return False
        values.append(float(item))
        return len(values) <= 8
    return values if visit(value) and len(values) == 8 else None


def _cell(vector):
    digits = [bisect_right(COVERAGE_DEFINITION["finite_boundaries"],
                           vector[i] / COVERAGE_DEFINITION["scales"][i]) for i in range(6)]
    digits += [int(vector[6] >= 0.5), int(vector[7] >= 0.5)]
    code = 0
    for digit, radix in zip(digits, (5, 5, 5, 5, 5, 5, 2, 2)):
        code = code * radix + digit
    return code, digits


def _trace_value(result, name):
    trace = result.get("trace")
    if trace is not None:
        _mapping(trace, "Trace")
    trace = trace or {}
    if name in trace:
        value = trace[name]
        if name in result:
            _require(schema.digest(value) == schema.digest(result[name]),
                     "Root/trace field disagreement: " + name)
        return value, "trace." + name
    if name in result:
        return result[name], name
    return None, None


def _series_summary(value, origin):
    if origin is None:
        return {"status": "missing", "sha256": None, "count": None, "origin": None}
    if value is None:
        return {"status": "null", "sha256": None, "count": None, "origin": origin}
    checksum = schema.digest(value)
    if type(value) is list:
        return {"status": "literal_json_list", "sha256": checksum,
                "count": len(value), "origin": origin}
    if type(value) is dict and "__ndarray__" in value:
        return {"status": "packed_array_not_interpreted", "sha256": checksum,
                "count": None, "origin": origin}
    raise schema.SchemaError("Unsupported saved trace representation: " + str(origin))


def compact_trace(result, *, include_coverage=True):
    """Digest traces and retain only declared coverage sets/terminal features."""
    _require(type(include_coverage) is bool, "include_coverage must be bool")
    actions, action_origin = _trace_value(result, "actions")
    proposed, proposed_origin = _trace_value(result, "proposed_actions")
    observed, observed_origin = _trace_value(result, "observations")
    physical, physical_origin = _trace_value(result, "physical_observations")
    rewards, rewards_origin = _trace_value(result, "rewards")
    value = {
        "actions": _series_summary(actions, action_origin),
        "proposed_actions": _series_summary(proposed, proposed_origin),
        "observations": _series_summary(observed, observed_origin),
        "physical_observations": _series_summary(physical, physical_origin),
        "rewards": _series_summary(rewards, rewards_origin),
    }
    if type(actions) is list:
        _require(all(type(a) is int and 0 <= a < 4 for a in actions),
                 "Actions must be literal integer actions in [0,3]")
        value["actions"]["distinct"] = sorted(set(actions))
    else:
        value["actions"]["distinct"] = None
    actors, actors_origin = _trace_value(result, "action_actor")
    if type(actors) is list:
        _require(all(type(a) is str for a in actors), "Action actors must be strings")
        value["action_actor_counts"] = dict(sorted(Counter(actors).items()))
        value["action_actor_count"] = len(actors)
    else:
        value["action_actor_counts"] = None
        value["action_actor_count"] = None
    # Preserve the evaluated source's preference for physical observations.
    coverage_values, coverage_origin = ((physical, physical_origin) if physical_origin is not None
                                        else (observed, observed_origin))
    cells = set()
    valid = invalid = 0
    terminal = terminal_digits = terminal_code = None
    if type(coverage_values) is list:
        for observation in coverage_values:
            vector = _vector8(observation)
            if vector is None:
                invalid += 1
                continue
            valid += 1
            if include_coverage:
                code, _ = _cell(vector)
                cells.add(code)
        if coverage_values:
            terminal = _vector8(coverage_values[-1])
            if terminal is not None:
                terminal_code, terminal_digits = _cell(terminal)
        coverage_status = "computed" if include_coverage else "not_requested"
        if invalid:
            coverage_status += "_with_invalid_observations"
    else:
        coverage_status = "unavailable_trace_representation" if coverage_origin else "missing_trace"
    value.update({"coverage_definition": COVERAGE_DEFINITION["id"],
        "coverage_origin": coverage_origin, "coverage_status": coverage_status,
        "coverage_observations_valid": valid, "coverage_observations_invalid": invalid,
        "coverage_cell_codes": sorted(cells) if include_coverage and type(coverage_values) is list else None,
        "terminal_observation": terminal, "terminal_cell_digits": terminal_digits,
        "terminal_cell_code": terminal_code})
    return value


def _reset_summary(result):
    if "reset_evidence" not in result:
        return {"status": "missing", "sha256": None, "complete_fields": False,
                "missing_keys": sorted(RESET_KEYS)}
    reset = result["reset_evidence"]
    if reset is None:
        return {"status": "null", "sha256": None, "complete_fields": False,
                "missing_keys": sorted(RESET_KEYS)}
    _mapping(reset, "Reset evidence")
    missing = sorted(RESET_KEYS - set(reset))
    complete = not missing
    if complete:
        complete = (
            type(reset["case"]) is dict and type(reset["physical"]) is dict
            and bool(reset["physical"]) and _vector8(reset["observation"]) is not None
            and reset["episode_boundary_only"] is True
            and type(reset["reset_id"]) is str and bool(reset["reset_id"])
            and all(type(reset[k]) is dict and reset[k].get("kind") not in {None, "unknown"}
                    and reset[k].get("state") is not None for k in ("rng_before", "rng_after"))
        )
    return {"status": "present", "sha256": schema.digest(reset),
            "complete_fields": bool(complete), "missing_keys": missing,
            "reset_case_sha256": schema.digest(reset["case"]) if "case" in reset else None,
            "reset_seed": (reset.get("case") or {}).get("seed") if type(reset.get("case")) is dict else None}


def _result_fields(result, *, include_coverage=True):
    _mapping(result, "Episode result")
    missing = []
    row = {}
    for name in ("failure", "oracle_eligible", "terminated", "truncated",
                 "native_property_window", "active_wall_timing_complete", "replayed"):
        row[name] = _optional(result, name, "bool", missing)
    for name in ("steps", "setup_steps", "physical_index", "declared_execution_cap", "policy_seed"):
        row[name] = _optional(result, name, "int", missing, minimum=0)
    for name in ("return", "raw_return", "execution_seconds", "active_wall_seconds_observed_lower_bound"):
        row[name] = _optional(result, name, "number", missing,
                              minimum=0 if name.endswith("seconds") or name.endswith("lower_bound") else None)
    for name in ("role", "policy_origin", "condition", "assigned_condition", "executed_condition",
                 "budget_scope", "common_endpoint_family", "comparison_stratum", "subject_id", "controller_id"):
        row[name] = _optional(result, name, "str", missing)
    for name in ("common_eligible", "counterfactual_eligible"):
        row[name] = _optional(result, name, "bool", missing)
    labels = result.get("labels")
    if "labels" not in result:
        missing.append("labels")
    _require(labels is None or (type(labels) is list and all(type(x) is str for x in labels)),
             "labels must be a list of strings or null")
    row["labels"] = labels
    outcome = result.get("outcome")
    _require(outcome is None or type(outcome) is dict, "outcome must be object or null")
    outcome = outcome or {}
    for name in ("failure", "oracle_eligible", "historical_failure_return50", "historical_return50_failure",
                 "physical_terminal_failure", "landing_success", "crash", "out_of_bounds", "rested",
                 "on_pad", "both_legs_contact", "timeout", "terminated", "truncated"):
        if name in outcome:
            _optional(outcome, name, "bool", [], prefix="outcome.")
    for name in ("failure", "oracle_eligible", "terminated", "truncated"):
        if name in outcome and name in result:
            _require(outcome[name] is result[name], "Result/outcome disagreement at " + name)
    if "labels" in outcome and labels is not None:
        _require(type(outcome["labels"]) is list and sorted(outcome["labels"]) == sorted(labels),
                 "Result/outcome labels disagree")
    if row["oracle_eligible"] is True:
        _require(type(row["failure"]) is bool, "Oracle-eligible result has no boolean failure outcome")
    process_error = result.get("process_error")
    _require(process_error is None or type(process_error) in (dict, str), "Unsupported process_error")
    if process_error is not None:
        _require(row["failure"] is None and row["oracle_eligible"] is False,
                 "Process error cannot be an oracle-eligible agent failure")
    row["outcome"] = _metadata(outcome) if "outcome" in result else None
    row["process_error"] = _metadata(process_error)
    row["cost"] = _metadata(result.get("cost"))
    for name in ("process_error", "cost", "outcome", "component_evidence", "reset_evidence"):
        if name not in result:
            missing.append(name)
    for name in ("wall_seconds", "agent_inference_planning_seconds", "environment_interaction_seconds",
                 "other_harness_seconds", "model_queries"):
        if type(result.get("cost")) is dict and name in result["cost"]:
            _optional(result["cost"], name, "number", [], prefix="cost.", minimum=0)
    if type(result.get("cost")) is dict and "timing_complete" in result["cost"]:
        _optional(result["cost"], "timing_complete", "bool", [], prefix="cost.")
    row["trace_summary"] = compact_trace(result, include_coverage=include_coverage)
    row["reset_evidence_summary"] = _reset_summary(result)
    row["controller_identity_sha256"] = schema.digest(result["controller_identity"]) if "controller_identity" in result else None
    row["input_sha256"] = schema.digest(result["input"]) if "input" in result else None
    row["saved_input_id"] = result.get("input_id")
    if row["saved_input_id"] is not None:
        _hash(row["saved_input_id"], "Saved input identity")
    row["case_sha256"] = schema.digest(result["case"]) if "case" in result else None
    component = result.get("component_evidence", result.get("fault_evidence"))
    if component is not None:
        _mapping(component, "Component evidence")
        for name in ("initial_queries", "recurrent_queries", "model_queries", "component_reads",
                     "changed_queries", "altered_hidden_consumptions_by_subsequent_model_queries"):
            if name in component:
                _optional(component, name, "int", [], prefix="component.", minimum=0)
        for name in ("max_finite_abs_change", "configured_clean_discount", "effective_faulty_discount"):
            if name in component:
                _optional(component, name, "number", [], prefix="component.")
        if "nonfinite_model_output" in component:
            _optional(component, "nonfinite_model_output", "bool", [], prefix="component.")
        row["component_evidence"] = _metadata({k: v for k, v in component.items() if k != "samples"})
        row["component_samples_sha256"] = schema.digest(component["samples"]) if "samples" in component else None
        row["component_samples_count"] = len(component["samples"]) if type(component.get("samples")) is list else None
        recipe = component.get("recipe") or {}
        _mapping(recipe, "Fault recipe")
        row["mbrl_specific"] = _optional(recipe, "mbrl_specific", "bool", [], prefix="recipe.")
        row["fault_specificity"] = _optional(recipe, "fault_specificity", "str", [], prefix="recipe.")
    else:
        row["component_evidence"] = None
        row["mbrl_specific"] = row["fault_specificity"] = None
    # Stored return-50 labels are preserved separately from the physical oracle.
    legacy = legacy_source = None
    for mapping, source in ((outcome, "outcome"), (result, "result")):
        for name in ("historical_failure_return50", "historical_return50_failure", "legacy_failure", "performance_below_50"):
            if name in mapping:
                legacy = _optional(mapping, name, "bool", [], prefix=source + ".")
                legacy_source = source + "." + name
                break
        if legacy_source is not None:
            break
    if legacy_source is None and row["oracle_eligible"] is True and row["return"] is not None:
        legacy = row["return"] < 50.0
        legacy_source = "derived_from_saved_wrapped_return_lt_50"
    row["historical_return50_failure"] = legacy
    row["historical_return50_source"] = legacy_source
    # Recheck the actual physical oracle from saved outcome evidence.  Ordinary
    # timeout is deliberately not included in this OR expression.
    crash, outside = outcome.get("crash"), outcome.get("out_of_bounds")
    physical = (crash or outside) if type(crash) is bool and type(outside) is bool else None
    physical_eligible = (physical is not None and row["native_property_window"] is False
                         and process_error is None)
    row["physical_failure_recomputed"] = physical if physical_eligible else None
    row["physical_oracle_recheck"] = "unavailable_saved_evidence"
    if physical_eligible and row["oracle_eligible"] is True:
        _require(row["failure"] is physical, "Failure disagrees with saved crash/out-of-bounds physical evidence")
        row["physical_oracle_recheck"] = "consistent_with_saved_physical_outcome"
    trace = row["trace_summary"]
    action_n = trace["actions"]["count"]
    row["steps_action_count_consistent"] = None
    if row["steps"] is not None and action_n is not None:
        row["steps_action_count_consistent"] = row["steps"] == action_n
        # A caught error may occur after advancing physics and before recording
        # the whole transition.  Preserve that incomplete trace as process-error
        # evidence, not a fabricated task failure or a corrupt journal.
        if process_error is None:
            _require(row["steps_action_count_consistent"], "Saved steps differ from executed action count")
    duration = ("1_100" if action_n <= 100 else "101_300" if action_n <= 300 else
                "301_600" if action_n <= 600 else "601_1000" if action_n <= 1000 else "over_1000") if action_n is not None else None
    group = {"labels": sorted(labels) if labels is not None else None, "duration_bin": duration,
             "terminal_observation_cell": trace["terminal_cell_digits"],
             "definition": "failure-label set + predeclared duration bin + terminal coarse physical-observation cell; behavioral grouping only"}
    row["behavior_group"] = group
    row["behavior_group_id"] = schema.digest(group) if labels is not None and duration is not None else None
    row["missing_fields"] = sorted(set(missing))
    return row


def compact_episode(event, unit, reference, *, include_coverage=True):
    """Compact one chain-verified episode; never infer completion from an event."""
    base = _base(event, unit, reference, "episode")
    request = _mapping(event.get("request"), "Episode request")
    result = _mapping(event.get("result"), "Episode result")
    request_hash = _hash(event.get("request_hash"), "Request hash")
    _require(schema.digest(request) == request_hash, "Request content/hash mismatch")
    _require(result.get("request_hash") == request_hash, "Result/request hash mismatch")
    input_spec = _mapping(request.get("input"), "Request input")
    input_hash = schema.digest(input_spec)
    _hash(result.get("episode_id"), "Episode ID")
    _require(type(result.get("physical_index")) is int and result["physical_index"] >= 1,
             "Episode physical index must be positive")
    _require(request.get("condition") == base["condition"], "Request/unit condition mismatch")
    _require(type(request.get("role")) is str, "Missing request role")
    _require(type(request.get("policy_seed")) is int, "Policy seed must be integer")
    for name in ("role", "condition", "policy_seed"):
        if name in result:
            _require(type(result[name]) is type(request[name]) and result[name] == request[name],
                     "Request/result mismatch at " + name)
    if "input" in result:
        _require(schema.digest(result["input"]) == input_hash, "Request/result input mismatch")
    if "input_id" in result:
        _require(result["input_id"] == input_hash, "Saved input identity differs from request input")
    intervention = request.get("intervention")
    _require(intervention is None or type(intervention) is dict, "Intervention must be object or null")
    intervention = intervention or {}
    controller = _mapping(request.get("controller"), "Request controller")
    kwargs = _mapping(request.get("kwargs"), "Request kwargs")
    row = _result_fields(result, include_coverage=include_coverage)
    policy_origin = controller.get("policy_origin", "derived_trained_policy" if controller.get("training_instance_id") else "primary_subject")
    _require(type(policy_origin) is str, "Controller policy origin must be string")
    if row["policy_origin"] is not None:
        _require(row["policy_origin"] == policy_origin, "Policy origin disagrees with controller identity")
    changed = any(intervention.get(k) for k in OBSERVATION_INTERVENTIONS)
    allowed_role = request["role"] not in EXCLUDED_ROLES
    eligible = (row["oracle_eligible"] is True and policy_origin == "primary_subject" and allowed_role
                and not intervention.get("native_window_steps") and not intervention.get("action_prefix"))
    common = base["framework"] in COMMON_FRAMEWORKS and eligible and not changed
    for key, recomputed in (("common_eligible", common), ("counterfactual_eligible", eligible)):
        saved = row[key]
        if saved is not None and row["oracle_eligible"] is not None:
            _require(saved is recomputed, "Saved " + key + " disagrees with evaluated eligibility rule")
        row["saved_" + key] = saved
        row[key + "_recomputed"] = recomputed if row["oracle_eligible"] is not None else None
        row[key + "_verification"] = "consistent" if saved is not None and row["oracle_eligible"] is not None else "unavailable_missing_or_null_flag"
    stratum = "observation_or_action_intervention" if changed else "ordinary_task"
    if row["comparison_stratum"] is not None:
        _require(row["comparison_stratum"] == stratum, "Comparison stratum disagrees with intervention")
    row.update(base)
    row.update({"episode_id": result["episode_id"], "request_hash": request_hash,
        "input_id": input_hash, "input_id_origin": "verified_saved_and_request" if "input_id" in result else "derived_from_verified_request",
        "episode_seed": input_spec.get("seed"), "request_policy_seed": request["policy_seed"],
        "request_role": request["role"], "request_controller_sha256": schema.digest(controller),
        "request_intervention_sha256": schema.digest(request.get("intervention")),
        "request_intervention_keys": sorted(intervention), "request_kwargs_sha256": schema.digest(kwargs),
        "request_kwargs_keys": sorted(kwargs), "request_input_sha256": input_hash,
        "comparison_stratum_recomputed": stratum,
        "trace_storage": "digests_and_descriptive_coverage_only_no_full_trajectories"})
    return row


def compact_counterfactual(event, unit, reference, fault_record, *, include_coverage=True):
    """Verify an exact saved fault/clean join, then recompute matched outcomes.

    ``fault_record`` MUST be the compact row of the exact CURRENT primary
    episode, indexed by ``episode_id`` by the caller.  Source-formula agreement
    is distinct from sufficient metadata for a stronger verified matched claim.
    """
    base = _base(event, unit, reference, "counterfactual")
    _mapping(fault_record, "Joined faulty episode")
    _require(fault_record.get("record_type") == "episode", "Counterfactual join is not an episode")
    _hash(event.get("fault_episode_id"), "Fault episode ID")
    _require(event["fault_episode_id"] == fault_record.get("episode_id"), "Counterfactual joined the wrong faulty episode")
    for name in ("unit_id", "framework", "condition", "tester_rep"):
        _require(base[name] == fault_record.get(name), "Counterfactual/primary unit mismatch at " + name)
    _hash(event.get("input_id"), "Counterfactual input ID")
    _require(event["input_id"] == fault_record.get("input_id"), "Counterfactual/primary input mismatch")
    _require(event.get("fault_condition") == base["condition"], "Counterfactual condition mismatch")
    clean_result = _mapping(event.get("clean"), "Clean counterfactual result")
    clean = _result_fields(clean_result, include_coverage=include_coverage)
    missing = []
    saved = {}
    for name in ("actual_reset_match", "external_truth_eligible"):
        saved[name] = _optional(event, name, "bool", missing)
        _require(type(saved[name]) is bool, "Missing/non-Boolean matched flag: " + name)
    for name in ("induced_failure", "inherited_failure", "behaviour_changed"):
        saved[name] = _optional(event, name, "bool", missing)
    fault_reset = _mapping(fault_record.get("reset_evidence_summary"), "Fault reset summary")
    clean_reset = clean["reset_evidence_summary"]
    actual_reset = (fault_reset.get("status") == "present" and clean_reset["status"] == "present"
                    and fault_reset.get("sha256") == clean_reset["sha256"])
    _require(saved["actual_reset_match"] is actual_reset, "Saved actual_reset_match disagrees with exact reset evidence digests")
    source_eligible = (actual_reset and fault_record.get("oracle_eligible") is True
                       and clean["oracle_eligible"] is True)
    _require(saved["external_truth_eligible"] is source_eligible,
             "Saved external_truth_eligible disagrees with reset/oracle evidence")
    fault_failure = fault_record.get("failure")
    _require(fault_failure is None or type(fault_failure) is bool, "Fault failure must be bool or null")
    source_induced = (fault_failure and not clean["failure"]) if source_eligible else None
    source_inherited = (fault_failure and clean["failure"]) if source_eligible else None
    for name, recomputed in (("induced_failure", source_induced), ("inherited_failure", source_inherited)):
        if name in event:
            _require(saved[name] is recomputed, "Saved " + name + " disagrees with paired failures")
    input_equal = clean.get("input_sha256") == fault_record.get("request_input_sha256") if clean.get("input_sha256") else None
    seed_equal = clean["policy_seed"] == fault_record.get("request_policy_seed") if clean["policy_seed"] is not None else None
    clean_condition = clean["executed_condition"] == "clean" if clean["executed_condition"] is not None else None
    if input_equal is False:
        raise schema.SchemaError("Clean counterfactual used a different saved input")
    if seed_equal is False:
        raise schema.SchemaError("Clean counterfactual used a different saved policy seed")
    if clean_condition is False:
        raise schema.SchemaError("Counterfactual was not executed under the clean condition")
    verified = (source_eligible and fault_reset.get("complete_fields") is True
                and clean_reset["complete_fields"] is True and input_equal is True
                and seed_equal is True and clean_condition is True
                and fault_record.get("counterfactual_eligible") is True
                and type(fault_failure) is bool and type(clean["failure"]) is bool)
    fault_actions = (fault_record.get("trace_summary") or {}).get("actions", {})
    clean_actions = clean["trace_summary"]["actions"]
    behaviour = (fault_actions.get("sha256") != clean_actions["sha256"]
                 if fault_actions.get("status") == clean_actions["status"] == "literal_json_list" else None)
    if behaviour is not None and "behaviour_changed" in event:
        _require(saved["behaviour_changed"] is behaviour, "Saved behaviour_changed disagrees with exact executed action digests")
    reasons = []
    for passed, reason in ((actual_reset, "reset_evidence_missing_or_different"),
        (fault_reset.get("complete_fields") is True and clean_reset["complete_fields"] is True, "incomplete_reset_evidence"),
        (input_equal is True, "clean_input_not_verified"), (seed_equal is True, "policy_seed_not_verified"),
        (clean_condition is True, "clean_execution_condition_not_verified"),
        (fault_record.get("counterfactual_eligible") is True, "fault_not_verified_counterfactual_eligible"),
        (source_eligible, "pair_not_oracle_eligible")):
        if not passed:
            reasons.append(reason)
    row = {**base, "fault_episode_id": event["fault_episode_id"], "input_id": event["input_id"],
        "fault_condition": event["fault_condition"], "validation_attempt_id": event.get("validation_attempt_id"),
        "physical_index": _optional(event, "physical_index", "int", missing, minimum=1),
        "budget_scope": _optional(event, "budget_scope", "str", missing),
        "wall_seconds": _optional(event, "wall_seconds", "number", missing, minimum=0),
        "comparison_stratum": event.get("comparison_stratum"),
        "matching_reason": event.get("matching_reason"), "actual_reset_match": actual_reset,
        "source_recomputed_external_truth_eligible": source_eligible,
        "source_recomputed_induced_failure": source_induced,
        "source_recomputed_inherited_failure": source_inherited,
        "external_truth_eligible": bool(verified), "verified_match": bool(verified),
        "induced_failure": bool(source_induced) if verified else None,
        "inherited_failure": bool(source_inherited) if verified else None,
        "behaviour_changed": behaviour, "behaviour_comparison_available": behaviour is not None,
        "fault_failure": fault_failure, "clean_failure": clean["failure"],
        "fault_return": fault_record.get("return"), "clean_return": clean["return"],
        "return_difference_fault_minus_clean": (fault_record["return"] - clean["return"]
            if fault_record.get("return") is not None and clean["return"] is not None else None),
        "matched_policy_seed": seed_equal, "matched_input": input_equal,
        "clean_execution_verified": clean_condition, "unresolved_reasons": reasons,
        "mbrl_specific": fault_record.get("mbrl_specific"), "fault_specificity": fault_record.get("fault_specificity"),
        "fault_event_sha256": fault_record.get("event_sha256"),
        "clean": clean, "saved_flags": saved, "missing_fields": sorted(set(missing))}
    if row["comparison_stratum"] is not None:
        _require(row["comparison_stratum"] == fault_record.get("comparison_stratum"), "Counterfactual comparison stratum differs from primary")
    return row


def _evidence_ids(value):
    ids = set()
    def flatten(item):
        if type(item) is str:
            ids.add(item)
        elif type(item) is list:
            for child in item:
                flatten(child)
        elif type(item) is dict and set(item) in ({"__tuple__"}, {"__set__"}):
            flatten(next(iter(item.values())))
    def visit(item):
        if type(item) is dict:
            for key, child in item.items():
                if key in EVIDENCE_ID_FIELDS:
                    flatten(child)
                elif type(child) in (dict, list):
                    visit(child)
        elif type(item) is list:
            for child in item:
                visit(child)
    visit(value)
    return sorted(ids)


def compact_decision(event, unit, reference):
    """Preserve native claims/IDs without declaring saved truth independently true."""
    base = _base(event, unit, reference, "decision")
    decision = _mapping(event.get("decision"), "Native decision")
    missing = []
    alarm = _optional(decision, "native_alarm", "bool", missing)
    truth = _optional(decision, "truth", "bool", missing)
    if "framework" in decision:
        _require(decision["framework"] == base["framework"], "Decision framework differs from current unit")
    decision_id = decision.get("decision_id")
    if decision_id is not None:
        _hash(decision_id, "Native decision ID")
    else:
        missing.append("decision_id")
    details = _metadata(decision)
    return {**details, **base, "decision_id": decision_id,
        "decision_content_sha256": schema.digest(decision),
        "analysis_record_id": schema.digest({"unit_id": base["unit_id"], "event_sha256": base["event_sha256"]}),
        "native_alarm": alarm, "saved_truth": truth,
        "truth": None, "truth_verification": "not_independently_adjudicated_by_event_extractor",
        "confusion_class": None, "decision_evidence_ids": _evidence_ids(decision),
        "missing_fields": sorted(set(missing)),
        "native_outcome_valid": None,
        "native_outcome_scope": "claim-specific validity and independent truth require separate review"}

