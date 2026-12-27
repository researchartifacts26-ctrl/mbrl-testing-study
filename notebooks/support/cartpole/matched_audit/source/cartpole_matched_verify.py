"""Data-only verification of saved MuZero--CartPole matched confirmations.

Only the Python standard library is used.  This module does not import a
campaign, simulate CartPole, seed an agent, deserialize a model, or replay an
episode.  The caller MUST first verify the frozen source-store manifest chain,
row-containing compressed chunk, and compressed clean artifact byte count/SHA.
The five arguments are parsed JSON dictionaries, not compact review projections.

Contract: cartpole_revision/{analysis,validation,environment,subject,util}.py,
source ae2330972d0f30c60028d05b043bbffd4e57bf8baed187e9c984ae153b8f7fbf.
"""

from __future__ import annotations

import hashlib
import json
import math
import re

VERIFIER_VERSION = "1.0.0"
SOURCE_CODE_ID = "ae2330972d0f30c60028d05b043bbffd4e57bf8baed187e9c984ae153b8f7fbf"
ORACLE_ID = "cartpole_physical_failure_v1"
TAXONOMY_ID = "cartpole_multilabel_v1"
MAX_TRANSITIONS = 500
THETA_LIMIT = 12 * math.pi / 180
FRAMEWORKS = frozenset({"QD-Testing", "MDPFuzz", "GMBT", "CureFuzz"})
REMOVED_REQUEST_FIELDS = frozenset(
    {"request_id", "role", "dataset_split_id", "parent_index", "source_request_id"}
)
# condition -> (target component, saved internal-change key, MBRL-specific)
FAULTS = {
    "dynamics_action_swap": ("dynamics", "dynamics_action", True),
    "reward_sign": ("reward", "reward", True),
    "value_sign": ("value", "value", False),
    "planner_discount_zero": ("planner", "planner", True),
}
PHYSICAL_LABELS = (
    "cart_left_boundary", "cart_right_boundary", "pole_fall_left", "pole_fall_right"
)
TRACE_FIELDS = (
    "states", "observations", "policy_observations", "actions", "rewards",
    "environment_rewards", "values", "logits", "latents", "q_values", "visits",
    "terminated", "truncated", "action_source",
)
_HEX = re.compile(r"^[0-9a-f]{64}$")


class VerificationIssue(ValueError):
    def __init__(self, category: str, reason: str):
        self.category, self.reason = category, reason
        super().__init__(reason)


def _require(ok: bool, category: str, reason: str) -> None:
    if not ok:
        raise VerificationIssue(category, reason)


def canonical(value) -> bytes:
    """Original canonical encoding for already JSON-decoded, finite values.

    Original util.plain converts nonfinite floats to null *before* persistence;
    consequently real saved JSON contains null, not NaN/Infinity.  We reject
    nonfinite Python values rather than silently sanitize newly supplied data.
    """
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("utf-8")


def digest(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def confirmation_request(request: dict) -> dict:
    _require(isinstance(request, dict), "identity", "request_not_a_dictionary")
    return {k: v for k, v in request.items() if k not in REMOVED_REQUEST_FIELDS}


def _hex(value) -> bool:
    return isinstance(value, str) and _HEX.fullmatch(value) is not None


def _int(value, minimum=None, maximum=None) -> bool:
    return (type(value) is int and (minimum is None or value >= minimum)
            and (maximum is None or value <= maximum))


def _finite(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _csv_integer(value):
    if type(value) is int:
        return value
    if isinstance(value, str) and re.fullmatch(r"[0-9]+", value):
        return int(value)
    return None


def _csv_true(value) -> bool:
    return value is True or value == "True"


def _rng(rng, name: str) -> None:
    # Exact stored PCG64 objects, not regenerated draws or inferred seed states.
    _require(isinstance(rng, dict), "randomness", name + "_rng_missing")
    _require(set(rng) == {"bit_generator", "state", "has_uint32", "uinteger"},
             "randomness", name + "_rng_schema")
    _require(rng["bit_generator"] == "PCG64", "unsupported", name + "_rng_generator")
    state = rng["state"]
    _require(isinstance(state, dict) and set(state) == {"state", "inc"},
             "randomness", name + "_rng_state_schema")
    _require(_int(state["state"], 0, 2**128 - 1)
             and _int(state["inc"], 1, 2**128 - 1) and state["inc"] % 2 == 1
             and _int(rng["has_uint32"], 0, 1) and _int(rng["uinteger"], 0, 2**32 - 1),
             "randomness", name + "_rng_values")


def _state(state, name: str) -> None:
    _require(isinstance(state, list) and len(state) == 4
             and all(_finite(v) for v in state), "trace", name + "_finite_state4_required")


def _snapshot(snapshot, name: str) -> None:
    _require(isinstance(snapshot, dict)
             and set(snapshot) == {"physical_state", "rng_state", "elapsed_steps",
                                   "steps_beyond_terminated"},
             "identity", name + "_full_snapshot_required")
    _state(snapshot["physical_state"], name)
    _rng(snapshot["rng_state"], name + "_environment")
    _require(_int(snapshot["elapsed_steps"], 0, MAX_TRANSITIONS),
             "trace", name + "_elapsed_steps_invalid")
    _require(snapshot["steps_beyond_terminated"] is None
             or _int(snapshot["steps_beyond_terminated"], 0),
             "trace", name + "_steps_beyond_terminated_invalid")


def _truth(row: dict, arm: str) -> dict:
    """Reconstruct strict physical thresholds using JSON float64 numbers.

    This is a trace audit, not a simulation or a proof that transitions were
    produced by the simulator.  Authenticity is supplied by the frozen hashes.
    """
    trace = row.get("trace")
    _require(isinstance(trace, dict), "trace", arm + "_trace_missing")
    actions = trace.get("actions")
    _require(isinstance(actions, list) and 1 <= len(actions) <= MAX_TRANSITIONS,
             "trace", arm + "_transition_count_invalid")
    n = len(actions)
    _require(all(type(a) is int and a in (0, 1) for a in actions),
             "trace", arm + "_action_out_of_domain")
    for key in TRACE_FIELDS:
        values = trace.get(key)
        expected = n + 1 if key in {"states", "observations"} else n
        _require(isinstance(values, list) and len(values) == expected,
                 "trace", arm + "_trace_length_" + key)
    states = trace["states"]
    for state in states:
        _state(state, arm + "_trace")
    for key in ("observations", "policy_observations"):
        for state in trace[key]:
            _state(state, arm + "_" + key)
    _require(all(_finite(v) for v in trace["rewards"])
             and all(_finite(v) for v in trace["environment_rewards"]),
             "trace", arm + "_reward_nonfinite")
    initial, final = row["initial_snapshot"], row["final_snapshot"]
    origin = initial["elapsed_steps"]
    _require(origin < MAX_TRANSITIONS and origin + n <= MAX_TRANSITIONS,
             "trace", arm + "_horizon_overrun")
    _require(states[0] == initial["physical_state"]
             and states[-1] == final["physical_state"],
             "trace", arm + "_snapshot_trace_state_conflict")
    _require(final["elapsed_steps"] == origin + n and row.get("steps") == n,
             "trace", arm + "_step_accounting_conflict")
    start = states[0]
    _require(abs(start[0]) <= 2.4 and abs(start[2]) <= THETA_LIMIT,
             "trace", arm + "_initial_state_terminal")
    violations = [abs(s[0]) > 2.4 or abs(s[2]) > THETA_LIMIT for s in states[1:]]
    truncations = [origin + i + 1 >= MAX_TRANSITIONS for i in range(n)]
    _require(all(type(x) is bool for x in trace["terminated"] + trace["truncated"]),
             "trace", arm + "_done_flags_not_boolean")
    _require(trace["terminated"] == violations and trace["truncated"] == truncations,
             "trace", arm + "_done_flags_disagree_with_physical_trace")
    _require(not any(violations[:-1]) and not any(truncations[:-1]),
             "trace", arm + "_transition_after_episode_end")
    labels = []
    if any(s[0] < -2.4 for s in states[1:]): labels.append(PHYSICAL_LABELS[0])
    if any(s[0] > 2.4 for s in states[1:]): labels.append(PHYSICAL_LABELS[1])
    if any(s[2] < -THETA_LIMIT for s in states[1:]): labels.append(PHYSICAL_LABELS[2])
    if any(s[2] > THETA_LIMIT for s in states[1:]): labels.append(PHYSICAL_LABELS[3])
    failure = bool(labels)
    survival = origin + n == MAX_TRANSITIONS and not failure
    truth = row.get("independent_truth")
    _require(isinstance(truth, dict)
             and truth.get("failure") is failure and truth.get("labels") == labels
             and truth.get("survival_horizon_reached") is survival
             and truth.get("truth_unit") == "episode_physical_constraint_violation",
             "trace", arm + "_independent_truth_conflict")
    _require(row.get("physical_failure") is failure and row.get("failure") is failure
             and row.get("terminated") is violations[-1]
             and row.get("truncated") is truncations[-1]
             and row.get("success") is survival
             and row.get("oracle_agrees_with_independent_truth") is True,
             "trace", arm + "_recorded_outcome_conflict")
    expected_beyond = 0 if failure else None
    _require(initial["steps_beyond_terminated"] is None
             and final["steps_beyond_terminated"] == expected_beyond,
             "trace", arm + "_termination_counter_conflict")
    total = float(sum(trace["rewards"]))
    _require(_finite(row.get("return")) and _finite(row.get("episode_return"))
             and row["return"] == total and row["episode_return"] == total,
             "trace", arm + "_return_accounting_conflict")
    all_labels = list(labels)
    if truncations[-1]: all_labels.append("time_limit_truncation")
    if total < 350: all_labels.append("return_below_350_diagnostic")
    if survival: all_labels.append("survival_success")
    _require(row.get("failure_labels") == all_labels,
             "trace", arm + "_failure_taxonomy_conflict")
    _require(failure or survival, "trace", arm + "_incomplete_nonfailing_execution")
    return {"failure": failure, "survival": survival, "labels": labels,
            "steps": n, "return": total}


def _activation(row: dict, condition: str) -> dict:
    component, change_key, specific = FAULTS[condition]
    activation = row.get("activation")
    _require(isinstance(activation, dict) and activation.get("condition") == condition,
             "activation", "fault_activation_condition_conflict")
    calls, changes = activation.get("component_calls"), activation.get("internal_changes")
    required_calls = {"initial", "recurrent", "representation", "dynamics", "reward", "policy", "value"}
    _require(isinstance(calls, dict) and required_calls <= calls.keys()
             and all(_int(calls[k], 0) for k in required_calls)
             and isinstance(changes, dict), "activation", "fault_activation_schema")
    _require(type(activation.get("planner_exercised")) is bool
             and activation["planner_exercised"] == (row["controller"] != "historical_head" and calls["recurrent"] > 0),
             "activation", "planner_exercise_conflict")
    _require(set(changes) <= {change_key}, "activation", "unexpected_changed_component")
    for change in changes.values():
        _require(isinstance(change, dict) and type(change.get("changed")) is bool
                 and _finite(change.get("max_abs_delta")) and change["max_abs_delta"] >= 0,
                 "activation", "internal_change_schema")
        _require(change["changed"] == (change["max_abs_delta"] > 0),
                 "activation", "internal_changed_delta_conflict")
        if "l2_delta" in change:
            # The producer squares float32 differences before summing; tiny
            # nonzero changes can therefore have an underflowed zero L2 norm.
            # Preserve its elementwise-change rule, using max_abs_delta rather
            # than introducing an unrecorded minimum effect-size threshold.
            _require(_finite(change["l2_delta"]) and change["l2_delta"] >= 0,
                     "activation", "internal_changed_l2_conflict")
    target_used = (activation["planner_exercised"] if component == "planner" else calls[component] > 0)
    target_changed = changes.get(change_key, {}).get("changed") is True
    any_changed = any(v["changed"] for v in changes.values())
    _require(not target_changed or target_used, "activation", "change_without_target_use")
    if condition == "dynamics_action_swap" and target_changed:
        change = changes[change_key]
        _require(change.get("max_abs_delta") == 1.0 and change.get("l2_delta") == 1.0,
                 "activation", "dynamics_swap_delta_conflict")
    return {"fault_component": component, "mbrl_specific": specific,
            "target_used": target_used, "target_internal_changed": target_changed,
            "any_internal_changed": any_changed}


def _propagation(faulty: dict, clean: dict) -> dict:
    """Additional trace consistency check, separate from the legacy annotation.

    CartPole physical dynamics are deterministic given the exact initial state,
    parameters and action history.  Matching has already established the same
    full request and initial snapshot.  Before the executed actions first
    diverge, the stored physical states must therefore agree.  This comparison
    does not evaluate the dynamics equations or execute an agent/environment.

    The legacy downstream_action_changed flag compares entire action lists;
    differing list lengths alone is NOT evidence of a changed executed action.
    """
    fa, ca = faulty["trace"]["actions"], clean["trace"]["actions"]
    fs, cs = faulty["trace"]["states"], clean["trace"]["states"]
    first = None
    same_action_transitions = 0
    for i, (fault_action, clean_action) in enumerate(zip(fa, ca)):
        if fault_action != clean_action:
            first = i
            break
        _require(fs[i + 1] == cs[i + 1], "trace",
                 "different_physical_states_before_executed_actions_diverge")
        same_action_transitions += 1
    return {
        "shared_prefix_action_changed": first is not None,
        "first_shared_action_difference_zero_based": first,
        "identical_action_prefix_verified_transitions": same_action_transitions,
        "deterministic_shared_history_states_consistent": True,
        "executed_action_propagation_check": "additional_data_only_audit_not_legacy_list_inequality",
    }


def verify_case(index: dict, faulty: dict, clean_manifest: dict, clean: dict,
                identity: dict) -> dict:
    """Verify one indexed original failing execution and its saved clean match.

    `identity` is the EXACT original store identity, without added fields.
    `matched_verified` becomes True after scientific identity, matching and
    independently reconstructed physical truth pass.  A later annotation or
    activation conflict remains unresolved even when this matching flag is True.
    Shared artifact *reuse* is allowed; the underlying saved clean episode must
    represent one real, charged physical execution.  Inherited classification
    does not require an internally changed component (the evaluated source rule).
    """
    result = {"verifier_version": VERIFIER_VERSION,
              "status": "unresolved_unverified", "matched_verified": False,
              "classification": None, "reason_codes": [],
              "verification_scope": "artifact_backed_saved_records_not_reexecution",
              "integrity_failure": False}
    if isinstance(index, dict):
        for key in ("framework", "controller", "condition", "tester_rep", "source_store",
                    "source_record_ordinal", "faulty_episode_id", "input_id",
                    "clean_artifact_id", "clean_episode_id", "annotation_status"):
            result[key] = index.get(key)
    try:
        _require(all(isinstance(v, dict) for v in (index, faulty, clean_manifest, clean, identity)),
                 "schema", "five_dictionary_arguments_required")
        _require(_hex(index.get("source_record_canonical_sha256")), "integrity", "original_row_hash_missing")
        _require(digest(faulty) == index["source_record_canonical_sha256"],
                 "integrity", "original_row_canonical_hash_mismatch")
        _require("_reporting_reduction" not in faulty and "_reporting_reduction" not in clean,
                 "unsupported", "compact_projection_is_not_original_evidence")
        _require(_csv_integer(index.get("source_record_ordinal")) is not None,
                 "identity", "source_row_ordinal_missing")
        _require(_csv_true(index.get("in_common_framework_eligible_cohort")),
                 "eligibility", "case_not_in_frozen_common_eligible_cohort")
        fw, condition = identity.get("framework"), identity.get("condition")
        _require(fw in FRAMEWORKS and condition in FAULTS, "unsupported", "outside_targeted_framework_fault_scope")
        _require(identity.get("controller") == "declared_mcts25"
                 and identity.get("native_unit") == "initial_state_policy_episode",
                 "unsupported", "outside_targeted_controller_native_unit")
        for key in ("framework", "controller", "condition"):
            _require(index.get(key) == identity.get(key) == faulty.get(key),
                     "identity", "index_store_row_" + key + "_mismatch")
        _require(_csv_integer(index.get("tester_rep")) == identity.get("tester_rep") == faulty.get("tester_rep")
                 and _int(faulty.get("tester_rep"), 1), "identity", "tester_repetition_mismatch")
        for key in ("subject_id", "controller_id", "scientific_id", "source_code_id", "comparison_group"):
            _require(identity.get(key) is not None and faulty.get(key) == identity[key],
                     "identity", "store_row_" + key + "_mismatch")
        _require(identity["source_code_id"] == SOURCE_CODE_ID,
                 "unsupported", "source_code_contract_not_supported")
        job_id = digest(identity)
        _require(index.get("source_store") == "jobs/" + job_id and faulty.get("job_id") == job_id,
                 "identity", "store_job_identity_digest_mismatch")
        _require(faulty.get("job_condition") == condition
                 and faulty.get("framework_source_id") == fw + "_source_ledger_v1",
                 "identity", "framework_source_or_job_condition_mismatch")
        _require(faulty.get("episode_id") == index.get("faulty_episode_id")
                 and faulty.get("input_id") == index.get("input_id")
                 and _hex(faulty.get("input_id")), "identity", "index_episode_or_input_mismatch")
        _require(faulty.get("common_endpoint_eligible") is True
                 and faulty.get("native_unit") == "full_policy_episode",
                 "eligibility", "original_row_not_common_eligible")
        c = faulty.get("counterfactual_confirmation")
        _require(isinstance(c, dict), "annotation", "confirmation_annotation_missing")
        _require(c.get("status") == index.get("annotation_status"),
                 "integrity", "index_annotation_status_mismatch")
        aid = c.get("clean_artifact_id")
        _require(_hex(aid) and aid == index.get("clean_artifact_id"),
                 "identity", "clean_artifact_identity_invalid")
        for source_key, index_key, suffix in (
                ("manifest_path", "clean_manifest_relative_path", ".json"),
                ("evidence_path", "clean_evidence_relative_path", ".json.gz")):
            expected_path = "assets/counterfactual_controls/" + aid + suffix
            _require(c.get(source_key) == index.get(index_key) == expected_path,
                     "identity", "clean_" + source_key + "_invalid")
        req = confirmation_request(faulty.get("request"))
        expected_manifest_identity = {
            "subject_id": faulty["subject_id"], "controller_id": faulty["controller_id"],
            "clean_request": req, "oracle": faulty.get("oracle_id"),
            "source_code_id": faulty["source_code_id"],
        }
        _require(clean_manifest.get("artifact_id") == aid
                 and clean_manifest.get("identity") == expected_manifest_identity
                 and digest(expected_manifest_identity) == aid,
                 "identity", "clean_manifest_identity_digest_mismatch")
        _require(_hex(clean_manifest.get("sha256")) and _int(clean_manifest.get("bytes"), 1)
                 and _int(clean_manifest.get("physical_executions"), 1, 1),
                 "integrity", "clean_manifest_integrity_fields_invalid")
        expected_clean_request = {**req, "request_id": aid,
                                  "role": "independent_confirmation",
                                  "dataset_split_id": "generated_failure_confirmation"}
        _require(clean.get("request") == expected_clean_request
                 and confirmation_request(clean.get("request")) == req,
                 "identity", "full_confirmation_request_mismatch")
        _require(clean.get("condition") == "clean", "identity", "confirmation_not_clean")
        for key in ("subject_id", "controller_id", "controller", "oracle_id", "taxonomy_id"):
            _require(clean.get(key) is not None and clean.get(key) == faulty.get(key),
                     "identity", "clean_faulty_" + key + "_mismatch")
        _require(faulty.get("oracle_id") == ORACLE_ID and faulty.get("taxonomy_id") == TAXONOMY_ID,
                 "unsupported", "unknown_oracle_or_taxonomy")
        if "source_code_id" in clean:
            _require(clean["source_code_id"] == SOURCE_CODE_ID, "identity", "clean_source_code_mismatch")
        _require(c.get("clean_episode_id") == index.get("clean_episode_id") == clean.get("episode_id")
                 and _hex(clean.get("episode_id")), "identity", "clean_episode_pointer_mismatch")
        for arm, row, fault in (("faulty", faulty, condition), ("clean", clean, "clean")):
            _require(_int(row.get("schema_version"), 1, 1), "unsupported", arm + "_schema_version")
            _require(row.get("episode_id") == digest({"request": row["request"],
                         "controller": row["controller_id"], "fault": fault}),
                     "identity", arm + "_episode_id_digest_mismatch")
            _require(row.get("fault_instance_id") == digest({"subject": row["subject_id"], "fault": fault}),
                     "identity", arm + "_fault_instance_digest_mismatch")
            _require(not row.get("reused", False) and _int(row.get("charged_physical_executions"), 1, 1),
                     "eligibility", arm + "_not_a_fresh_charged_execution")
            _require(row.get("invalid_action") is False and "process_error" in row
                     and row["process_error"] is None,
                     "eligibility", arm + "_invalid_action_or_process_error")
            _snapshot(row.get("initial_snapshot"), arm + "_initial")
            _snapshot(row.get("final_snapshot"), arm + "_final")
            origin = row["request"].get("elapsed_steps", 0)
            _require(_int(origin, 0, MAX_TRANSITIONS - 1)
                     and origin == row["initial_snapshot"]["elapsed_steps"],
                     "identity", arm + "_request_origin_mismatch")
            if row["request"].get("start") is not None:
                _require(row["request"]["start"] == row["initial_snapshot"]["physical_state"],
                         "identity", arm + "_request_start_mismatch")
            _require(_int(row["request"].get("seed"), 0)
                     and _int(row["request"].get("matched_agent_seed", row["request"]["seed"]), 0),
                     "randomness", arm + "_private_seed_missing_or_invalid")
            _rng(row.get("agent_rng_before"), arm + "_agent_before")
            _rng(row.get("agent_rng_after"), arm + "_agent_after")
        _require(c.get("matched_initial_state") is True
                 and clean["initial_snapshot"] == faulty["initial_snapshot"],
                 "identity", "full_initial_snapshot_mismatch")
        _require(clean["agent_rng_before"] == faulty["agent_rng_before"],
                 "randomness", "private_initial_rng_state_mismatch")
        result["same_private_initial_seed_and_rng"] = True
        result["private_controller_seed"] = faulty["request"].get("matched_agent_seed", faulty["request"]["seed"])
        ft, ct = _truth(faulty, "faulty"), _truth(clean, "clean")
        _require(ft["failure"], "eligibility", "indexed_faulty_execution_not_a_physical_failure")
        result.update(_propagation(faulty, clean))
        if ct["survival"]:
            _require(result["shared_prefix_action_changed"], "trace",
                     "induced_outcome_without_changed_executed_action")
        result.update(matched_verified=True,
                      faulty_physical_failure=ft["failure"], clean_physical_failure=ct["failure"],
                      clean_survival_success=ct["survival"],
                      faulty_physical_labels=ft["labels"], clean_physical_labels=ct["labels"],
                      faulty_steps=ft["steps"], clean_steps=ct["steps"],
                      matched_initial_snapshot=True,
                      downstream_action_changed=clean["trace"]["actions"] != faulty["trace"]["actions"],
                      fault_instance_id=faulty["fault_instance_id"],
                      source_record_canonical_sha256=index["source_record_canonical_sha256"])
        activation = _activation(faulty, condition)
        result.update(activation)
        _require(isinstance(clean.get("activation"), dict)
                 and clean["activation"].get("condition") == "clean"
                 and clean["activation"].get("internal_changes") == {},
                 "activation", "clean_activation_not_identity")
        _require(c.get("fault_instance_id") == faulty["fault_instance_id"]
                 and c.get("validation_excluded_from_search_feedback") is True,
                 "annotation", "fault_identity_or_feedback_exclusion_unverified")
        _require(c.get("claim") == "component_condition_induced_physical_failure_at_this_generated_input"
                 and c.get("claim_unit") == "matched_generated_case"
                 and c.get("fault_type") == activation["fault_component"]
                 and c.get("mbrl_specific") is activation["mbrl_specific"],
                 "annotation", "claim_unit_or_fault_metadata_conflict")
        expected_booleans = {
            "clean_physical_failure": ct["failure"], "clean_survival_success": ct["survival"],
            "fault_physical_failure": True, "induced_failure": ct["survival"],
            "inherited_failure": ct["failure"], "independent_truth": ct["survival"],
            "internal_changed": activation["any_internal_changed"],
            "downstream_action_changed": result["downstream_action_changed"],
        }
        for key, expected in expected_booleans.items():
            _require(c.get(key) is expected, "annotation", "confirmation_" + key + "_conflict")
        _require(type(c.get("shared_control_reused")) is bool
                 and _int(c.get("new_physical_executions"), 0, 1)
                 and c["new_physical_executions"] == (0 if c["shared_control_reused"] else 1),
                 "annotation", "confirmation_reuse_accounting_conflict")
        if ct["failure"]:
            _require(c.get("status") == "inherited_failure",
                     "annotation", "inherited_truth_without_evaluated_inherited_status")
            result.update(status="verified_inherited_failure", classification="inherited_failure")
        else:
            _require(activation["target_used"] and activation["target_internal_changed"]
                     and activation["any_internal_changed"],
                     "activation", "induced_truth_without_verified_target_activation")
            _require(c.get("status") == "verified_induced_failure",
                     "annotation", "induced_truth_without_evaluated_induced_status")
            result.update(status="verified_induced_failure", classification="induced_failure")
    except VerificationIssue as exc:
        result.update(status="unresolved_" + exc.category, reason_codes=[exc.reason],
                      integrity_failure=exc.category in {"identity", "integrity"})
    except (KeyError, TypeError, ValueError, OverflowError, RecursionError) as exc:
        result.update(status="unresolved_malformed_data",
                      reason_codes=["invalid_required_schema_" + type(exc).__name__])
    return result
