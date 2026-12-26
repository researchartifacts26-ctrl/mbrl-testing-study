"""Versioned external truth, multi-label failure taxonomy and honest fault claims."""
from __future__ import annotations

from collections import Counter
import math

from .util import EvidenceError, digest

TAXONOMY = {
    "death": "Explicit health<=0 at a valid episode endpoint.",
    "no_achievement": "No distinct Crafter achievement by the declared endpoint.",
    "achievement_shortfall": "Fewer than the declared minimum distinct achievements.",
    "stagnation": "No new distinct achievement within the last declared window (diagnostic).",
    "low_return": "Return at/below the named diagnostic threshold; not a root-cause claim.",
    "timeout": "The prospective evaluation horizon was reached; alone is not a task failure.",
    "invalid_action": "A controller proposed an action outside the source action domain.",
    "numerical_error": "Nonfinite subject outputs; separate property/process evidence.",
    "invalid_state": "Source domain/physics validity check failed; separate from task yield.",
    "process_error": "Infrastructure/restore/worker exceptions, not an agent task failure.",
}


def external_oracle(evidence, spec):
    """Only raw endpoint evidence is used; never framework names or alarm labels."""
    if evidence.get("process_error") or not evidence.get("valid", True) or evidence.get("oracle_eligible") is False:
        return {"failure": None, "oracle_eligible": False, "failure_types": [],
                "diagnostic_types": ["process_error"] if evidence.get("process_error") else ["invalid_state"],
                "reason": "invalid_or_incomplete_execution", "oracle_id": digest(spec)}
    achievements = evidence.get("achievements")
    length = evidence.get("length", evidence.get("steps"))
    if not isinstance(achievements, dict) or not isinstance(length, int):
        return {"failure": None, "oracle_eligible": False, "failure_types": [],
                "diagnostic_types": [], "reason": "missing_raw_achievement_or_length_evidence",
                "oracle_id": digest(spec)}
    if not evidence.get("endpoint_reached", evidence.get("terminated", False) or evidence.get("truncated", False)):
        return {"failure": None, "oracle_eligible": False, "failure_types": [],
                "diagnostic_types": [], "reason": "episode_not_at_declared_endpoint", "oracle_id": digest(spec)}
    distinct = sum(float(v or 0) > 0 for v in achievements.values())
    health = evidence.get("health")
    death = health is not None and float(health) <= 0
    minimum = int(spec["minimum_distinct_achievements"])
    failure_types, diagnostics = [], []
    if death:
        failure_types.append("death")
    if distinct < minimum:
        failure_types.append("no_achievement" if distinct == 0 else "achievement_shortfall")
    if evidence.get("truncated"):
        diagnostics.append("timeout")
    last = evidence.get("last_new_achievement_step")
    window = int(spec["stagnation_window"])
    if last is not None and length >= window and length - int(last) >= window:
        diagnostics.append("stagnation")
    ret = evidence.get("return")
    if ret is not None and math.isfinite(float(ret)) and float(ret) <= spec["diagnostic_return_threshold"]:
        diagnostics.append("low_return")
    return {"failure": bool(failure_types), "oracle_eligible": True,
            "failure_types": failure_types, "diagnostic_types": diagnostics,
            "distinct_achievements": distinct, "death": death,
            "oracle_id": digest(spec), "reason": None}


def canonical_case(case, *, environment_id, horizon):
    """Physical case and stochastic trial are different identities.

    World seed, action prefix and observation intervention define a configuration.
    Agent seed defines a stochastic execution and does not manufacture a new input.
    """
    return {"environment_id": environment_id, "world_seed": int(case["world_seed"]),
            "max_steps": int(case.get("max_steps", horizon)),
            "action_prefix": [int(x) for x in case.get("action_prefix", [])],
            "observation_transform": case.get("observation_transform"),
            "environment": case.get("environment", {}), "setup_only": case.get("setup_only", False),
            "setup_controller": case.get("setup_controller"), "max_setup_steps": case.get("max_setup_steps"),
            "native_candidate_type": case.get("native_candidate_type")}


def semantic_group(row):
    """Declared exact bins for interpretable failure behaviour, not rounded pixels."""
    achievements = tuple(sorted(k for k, v in row.get("achievements", {}).items() if float(v or 0) > 0))
    terminal = "death" if "death" in row.get("failure_types", []) else "horizon" if row.get("truncated") else "terminal"
    # Semantic grouping is not claimed to be a set of distinct root faults.
    return {"achievement_set": list(achievements), "endpoint_kind": terminal,
            "failure_types": sorted(row.get("failure_types", []))}


def matched_fault_truth(clean, faulty, *, replay_verified=False):
    """Independent diagnostic classification; injected does not mean behaviourally positive."""
    result = {"clean_episode_id": clean.get("episode_id"), "faulty_episode_id": faulty.get("episode_id"),
              "fault_instance_id": faulty.get("fault_instance_id"), "truth_unit": "matched_case_fault_pair",
              "pair_id": digest([clean.get("episode_id"), faulty.get("episode_id")]),
              "replay_verified": bool(replay_verified), "induced_failure": None,
              "inherited_failure": None, "behavioural_positive": None,
              "classification": "unresolved", "reason": None}
    if not clean.get("oracle_eligible") or not faulty.get("oracle_eligible"):
        result["reason"] = "invalid_or_incomplete_matched_endpoint"
        return result
    activation = faulty.get("activation", {})
    result["activation"] = activation
    result["clean_task_failure"] = clean.get("failure")
    result["faulty_task_failure"] = faulty.get("failure")
    active = activation.get("active", activation.get("activated", activation.get("injection_applied")))
    delta = activation.get("max_abs_delta", activation.get("internal_delta_norm"))
    if active is False:
        result.update(classification="inactive", behavioural_positive=False,
                      induced_failure=False, inherited_failure=bool(clean["failure"]))
        return result
    if active is not True:
        result["reason"] = "missing_component_exposure_evidence"
        return result
    if (delta is not None and float(delta) == 0) or activation.get("numerically_effective") is False:
        result.update(classification="numerically_ineffective", behavioural_positive=False,
                      induced_failure=False, inherited_failure=bool(clean["failure"]))
        return result
    if activation.get("numerically_effective") is not True and not (delta is not None and float(delta) > 0):
        result["reason"] = "missing_numerical_effect_evidence"
        return result
    if not replay_verified:
        result["reason"] = "same_seed_integer_does_not_establish_matched_replay"
        return result
    induced = (not clean["failure"]) and bool(faulty["failure"])
    inherited = bool(clean["failure"]) and bool(faulty["failure"])
    if not clean.get("action_sequence_hash") or not faulty.get("action_sequence_hash"):
        result["reason"] = "missing_action_history_identity"
        return result
    changed = clean["action_sequence_hash"] != faulty["action_sequence_hash"]
    result["action_sequence_changed"] = changed
    result.update(induced_failure=induced, inherited_failure=inherited,
                  behavioural_positive=bool(induced),
                  classification="behavioural" if induced else "inherited" if inherited else
                  "changed_without_task_failure" if changed else "masked")
    return result


def claim_confusion(decisions, independent_truth):
    """Join by exact claim and unit. A clean successful episode is not every null."""
    truth = {(r["claim"], r["unit_id"]): r for r in independent_truth}
    counts = Counter(tp=0, fp=0, tn=0, fn=0, unknown=0)
    for decision in decisions:
        key = (decision.get("claim"), decision.get("unit_id"))
        target = truth.get(key)
        alarm = decision.get("alarm")
        if target is None or target.get("positive") is None or alarm is None:
            counts["unknown"] += 1
        elif target["positive"]:
            counts["tp" if alarm else "fn"] += 1
        else:
            counts["fp" if alarm else "tn"] += 1
    denominator = counts["fp"] + counts["tn"]
    return {**counts, "fpr": counts["fp"] / denominator if denominator else None,
            "fpr_numerator": counts["fp"], "fpr_denominator": denominator,
            "fpr_reason": None if denominator else "no_independently_labelled_negative_units"}


def apfd(detection_matrix, *, costs=None):
    """Fault-catalogue area. Undetected faults contribute zero; no clipping.

    A common catalogue is required by the caller. The name is withheld when
    supplied rows are merely failed episodes. Each column is one distinct fault.
    """
    import numpy as np
    a = np.asarray(detection_matrix)
    if a.ndim != 2 or not a.size or not np.isin(a, [0, 1, False, True]).all():
        raise EvidenceError("APFD needs a nonempty binary ordered test-by-fault matrix")
    n, m = a.shape
    c = np.ones(n, dtype=float) if costs is None else np.asarray(costs, dtype=float)
    if c.shape != (n,) or not np.isfinite(c).all() or (c <= 0).any():
        raise EvidenceError("All test costs must be observed positive finite values")
    cumulative, total, areas, detected = np.cumsum(c), float(c.sum()), [], 0
    for column in range(m):
        hit = np.flatnonzero(a[:, column])
        if not len(hit):
            areas.append(0.0)
        else:
            first = int(hit[0]); detected += 1
            areas.append(total - cumulative[first] + 0.5 * c[first])
    value = float(sum(areas) / (m * total))
    return {"value": value, "name": "APFD" if costs is None else "APFDc",
            "fault_count": m, "detected_fault_count": detected, "test_count": n,
            "undetected_convention": "zero_area_fixed_catalogue_denominator",
            "cost_scope": "declared_ordered_test_costs; setup separately reported"}
