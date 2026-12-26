"""Portable table recomputation from normalized, frozen evidence observations.

This is deliberately not a fresh full-archive/trace audit. The upstream auditor
binds these observations to original metadata and projected ordered records.
No GPU, experiment imports, network access, or source-data writes are used here.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import math


def require(condition, message="Normalized evidence consistency failed"):
    if not condition:
        raise ValueError(message)


def case_groups(cases, fields):
    grouped = defaultdict(list)
    for row in cases:
        grouped[tuple(row[k] for k in fields)].append(row)
    result = []
    for key, rows in sorted(grouped.items()):
        valid = []
        for row in rows:
            if row["status"] != "matched":
                continue
            require(row["primary_request_verified"] is True)
            require(row["request_replay_verified"] is True)
            require(row["draw_consumption_verified_matched"] is True)
            require(row["same_integer_seeds_alone_used_as_truth"] is False)
            require(row["matching_reasons"] == [])
            require(row["episode_scalar_crosslinks_passed"] is True)
            for prefix in ("fault", "clean"):
                value, failed = row[prefix + "_return"], row[prefix + "_failure"]
                require(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value))
                require(type(failed) is bool and failed == (value <= -300.0))
            require(row["induced_failure"] is (row["fault_failure"] and not row["clean_failure"]))
            require(row["inherited_failure"] is (row["fault_failure"] and row["clean_failure"]))
            valid.append(row)
        counts = Counter((r["fault_failure"], r["clean_failure"]) for r in valid)
        result.append({**dict(zip(fields, key)), "selected_cases": len(rows),
                       "matched_cases": len(valid), "unresolved_cases": len(rows) - len(valid),
                       "induced_failure": counts[(True, False)],
                       "inherited_failure": counts[(True, True)],
                       "fault_pass_clean_fail": counts[(False, True)],
                       "both_pass": counts[(False, False)],
                       "observed_action_difference": sum(r["observed_action_difference"] is True for r in valid),
                       "case_distribution_not_independent_run_inference": True})
    return result


def recompute(data):
    cases = data["counterfactual_cases"]
    require(len({(r["store_id"], r["selected_case_index"]) for r in cases}) == len(cases))
    sessions = data["session_rows"]
    require(len({(r["store_id"], r["session_id"]) for r in sessions}) == len(sessions))
    clocks = data["timing_rows"]
    grouped = defaultdict(list)
    for row in clocks:
        if row["comparison_candidate"]:
            grouped[row["framework"]].append(row)
    coverage = [{"framework": fw, "runs": len(rows),
                 "closed_recorded_active_clocks": sum(r["closed_recorded_active_method_wall_seconds"] is not None for r in rows),
                 "first_failure_active_clocks_without_prior_tail": sum(r["first_failure_recorded_active_clock_no_prior_tail"] is True for r in rows),
                 "mixed_hardware_runs": sum(r["mixed_session_hardware"] is True for r in rows),
                 "end_to_end_cost_available": False}
                for fw, rows in sorted(grouped.items())]
    hw_group = defaultdict(list)
    for row in sessions:
        hw_group[row["hardware_id"]].append(row)
    hardware = []
    for hw, rows in sorted(hw_group.items()):
        definitions = {repr(sorted(r["hardware"].items())) for r in rows}
        require(len(definitions) == 1, "Same hardware identity has conflicting definitions")
        hardware.append({"hardware_id": hw, "device": rows[0]["device"],
                         "saved_session_receipts": len(rows),
                         "sources": sorted({r["source"] for r in rows}),
                         "tester_repetitions": sorted({r["tester_rep"] for r in rows if r["tester_rep"] is not None}),
                         "python": rows[0]["hardware"]["python"],
                         "packages": rows[0]["hardware"]["packages"]})
    starla = data["starla_resolution"]
    sid = starla["store_id"]
    terminal = starla["terminal_method_summary"]
    final = next(r for r in sessions if r["store_id"] == sid and r["session_id"] == terminal["session_id"])
    require(terminal["status"] == "complete")
    require(terminal["scope_counts"]["evaluation"] == starla["committed_evaluation_episodes"])
    disposition = {"framework": "STARLA", "condition": starla["job"]["condition"],
                   "tester_rep": starla["job"]["tester_rep"],
                   "committed_evaluation_episodes": starla["committed_evaluation_episodes"],
                   "terminal_method_status": terminal["status"],
                   "session_receipt_status": final["status"],
                   "session_receipt_evaluations": final["scopes"]["evaluation"],
                   "unobserved_session_tail_possible": final["unobserved_tail_possible"],
                   "final_session_cost_complete": final["exclusive_cost_complete"],
                   "resolution": "record_complete_final_session_cost_incomplete"}
    return {"version": "pets_normalized_evidence_recomputation_v1",
            "scope": "Recomputed from frozen normalized evidence observations; not a new full-archive or trace audit.",
            "new_experiments_started": False,
            "counterfactual_by_framework_condition": case_groups(cases, ("framework", "condition")),
            "counterfactual_by_condition": case_groups(cases, ("condition",)),
            "timing_coverage_by_framework": coverage,
            "hardware_profiles": hardware,
            "starla_resolution": disposition,
            "effective_planner": data["effective_configuration"]["historical_subject"]["effective_planner"],
            "scientific_configuration": data["effective_configuration"]["scientific_config"]}
