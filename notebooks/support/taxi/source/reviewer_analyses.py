"""Derived budget, complementarity and cost views for the revision.

These functions consume recorded results. They never generate a test, impute a
missing fault detection, or treat an episode as an independent tester run.
"""

from collections import defaultdict
from itertools import combinations, permutations

import numpy as np
from scipy.stats import rankdata

from experiment_core import FRAMEWORKS
from inferential_statistics import COMPARABLE_FRAMEWORKS, holm_adjust


def budget_prefixes(episodes, curves, run_metrics, checkpoints=(300, 1500)):
    episode_groups, curve_groups = defaultdict(list), defaultdict(list)
    for row in episodes:
        episode_groups[(row["framework"], row["condition"], row["run"])].append(row)
    for row in curves:
        curve_groups[(row["framework"], row["condition"], row["run"])].append(row)
    rows = []
    for run in run_metrics:
        key = (run["framework"], run["condition"], run["run"])
        recorded = episode_groups[key]
        prefixes = {r["charged_execution"]: r for r in curve_groups[key]}
        for budget in checkpoints:
            row = {name: run[name] for name in ("task", "environment", "agent", "framework", "condition", "run")}
            row.update(charged_execution_budget=budget, actual_executions=len(recorded),
                       status="available" if len(recorded) >= budget else "not_reached",
                       budget_basis="all_physical_executions_including_auxiliary_and_followups",
                       common_subject_episodes=None, common_task_failures=None,
                       failure_rate=None, distinct_failing_starts=None,
                       failure_type_count=None, initial_coverage_300=None,
                       visited_coverage_500=None, execution_seconds=None)
            if len(recorded) >= budget:
                cases = recorded[:budget]
                eligible = [r for r in cases if r["common_endpoint_eligible"]]
                failures = [r for r in eligible if r["task_failure"]]
                coverage = prefixes[budget]
                row.update(common_subject_episodes=len(eligible), common_task_failures=len(failures),
                           failure_rate=len(failures) / len(eligible) if eligible else None,
                           distinct_failing_starts=len({r["start_state"] for r in failures}) if eligible else None,
                           failure_type_count=len({t for r in failures for t in r["failure_types"]}) if eligible else None,
                           initial_coverage_300=coverage["initial_coverage_300"],
                           visited_coverage_500=coverage["visited_coverage_500"],
                           execution_seconds=sum(r["execution_seconds"] for r in cases))
            rows.append(row)
    return rows


def _overlap(left, right):
    union, intersection = left | right, left & right
    return {"detected_left": len(left), "detected_right": len(right),
            "intersection": len(intersection), "union": len(union),
            "left_only": len(left - right), "right_only": len(right - left),
            "jaccard": len(intersection) / len(union) if union else None,
            "empty_union": not bool(union)}


def input_complementarity(episodes, run_metrics):
    """Descriptive unions over actual runs on the same 300-start universe."""
    failures, available, counts = defaultdict(set), defaultdict(set), defaultdict(int)
    for row in episodes:
        if row["common_endpoint_eligible"]:
            key = (row["condition"], row["framework"])
            available[row["condition"]].add(row["framework"])
            counts[key] += 1
            if row["task_failure"]:
                failures[key].add(row["start_state"])
    rows = []
    for condition in sorted(available):
        for left, right in combinations(FRAMEWORKS, 2):
            compatible = left in available[condition] and right in available[condition]
            row = {"task": "taxi", "agent": "dynaq", "condition": condition,
                   "framework_left": left, "framework_right": right,
                   "universe": "300_standard_reset_configurations", "universe_size": 300,
                   "aggregation": "union_over_actual_tester_runs_descriptive_only",
                   "eligible_episodes_left": counts[(condition, left)],
                   "eligible_episodes_right": counts[(condition, right)],
                   "status": "available" if compatible else "no_eligible_common_subject_episodes",
                   "compatible_budget_contract": left in COMPARABLE_FRAMEWORKS and right in COMPARABLE_FRAMEWORKS,
                   "jaccard": None}
            if compatible:
                row.update(_overlap(failures[(condition, left)], failures[(condition, right)]))
            rows.append(row)
    return rows


def fault_complementarity(detection, catalogue):
    """Overlap only on shared, explicitly assessed injected fault instances."""
    universe = {(r["condition"], r["run"]): r["fault_instance_id"] for r in catalogue
                if r["condition"] not in {"clean", "sham"}}
    measured = {name: {} for name in FRAMEWORKS}
    for row in detection:
        key = (row["condition"], row["run"])
        if (row["complete"] and row["validated_pairs"] > 0 and key in universe
                and type(row["detected_observable_internal_fault"]) is bool):
            measured[row["framework"]][universe[key]] = row["detected_observable_internal_fault"]
    rows = []
    for left, right in combinations(FRAMEWORKS, 2):
        common = set(measured[left]) & set(measured[right])
        row = {"task": "taxi", "agent": "dynaq", "framework_left": left, "framework_right": right,
               "native_alarm_claim": False,
               "claim": "at_least_one_observed_induced_task_failure_in_matched_counterfactuals",
               "planned_fault_instances": len(universe), "jointly_assessed_instances": len(common),
               "missing_joint_instances": len(universe) - len(common),
               "jointly_assessed_ids": sorted(common),
               "scope": "descriptive_same_fault_instances_with_framework_specific_test_rules_and_budgets",
               "status": "available" if common else "no_jointly_assessed_fault_instances",
               "jaccard": None}
        if common:
            row.update(_overlap({k for k in common if measured[left][k]},
                                {k for k in common if measured[right][k]}))
        rows.append(row)
    return rows


def _spearman_exact(x, y):
    """Conditional permutation diagnostic for the five fixed framework means."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return {"rho": None, "p_value": None, "status": "constant_endpoint_no_association_test"}
    rx, ry = rankdata(x), rankdata(y)
    observed = float(np.corrcoef(rx, ry)[0, 1])
    permuted = [float(np.corrcoef(rx, values)[0, 1]) for values in permutations(ry)]
    p_value = sum(abs(value) >= abs(observed) - 1e-12 for value in permuted) / len(permuted)
    return {"rho": observed, "p_value": p_value, "permutations": len(permuted),
            "status": "exploratory_conditional_association",
            "null": "exchangeable_framework_cost_labels_conditional_on_five_fixed_frameworks",
            "inference_scope": "these_five_Taxi_framework_means_not_a_population_of_frameworks"}


def effectiveness_efficiency(run_metrics, config):
    """Yield and measured wall time have no algebraic failure-rate denominator."""
    groups = defaultdict(list)
    for row in run_metrics:
        if row["framework"] in COMPARABLE_FRAMEWORKS:
            groups[(row["condition"], row["framework"])].append(row)
    conditions = ["published", *config["conditions"]]
    frontier, associations = [], []
    for condition in conditions:
        means, errors, machines = [], [], set()
        for name in COMPARABLE_FRAMEWORKS:
            values = groups[(condition, name)]
            valid = (len(values) == 10 and {v["run"] for v in values} == set(range(1, 11))
                     and all(v["complete"] and v["timing_comparable"] and v["timing_complete"]
                             and v["actual_executions"] == config["budget"]
                             and v["common_subject_episodes"] == config["budget"]
                             and v["distinct_failing_starts"] is not None for v in values))
            if not valid:
                errors.append(name)
                continue
            machines.update(machine for row in values for machine in row["hardware_ids"])
            means.append({"task": "taxi", "agent": "dynaq", "condition": condition, "framework": name,
                          "n_runs": 10, "mean_distinct_failing_starts": float(np.mean([r["distinct_failing_starts"] for r in values])),
                          "mean_failure_rate": float(np.mean([r["failure_rate"] for r in values])),
                          "mean_wall_seconds": float(np.mean([r["wall_seconds"] for r in values])),
                          "pareto_optimal": None})
        row = {"task": "taxi", "agent": "dynaq", "condition": condition,
               "framework_count": len(means), "unit": "mean_of_ten_runs_per_framework",
               "effectiveness": "distinct_failing_starts", "efficiency": "wall_seconds",
               "missing_or_incomparable_frameworks": errors, "p_value": None,
               "status": "unavailable_missing_runs_budgets_or_timing"}
        if not errors and len(machines) == 1:
            for value in means:
                value["pareto_optimal"] = not any(
                    other["mean_distinct_failing_starts"] >= value["mean_distinct_failing_starts"]
                    and other["mean_wall_seconds"] <= value["mean_wall_seconds"]
                    and (other["mean_distinct_failing_starts"] > value["mean_distinct_failing_starts"]
                         or other["mean_wall_seconds"] < value["mean_wall_seconds"])
                    for other in means)
                value["status"] = "descriptive_fixed_framework_frontier"
            row.update(_spearman_exact([r["mean_distinct_failing_starts"] for r in means],
                                      [r["mean_wall_seconds"] for r in means]))
        elif len(machines) > 1:
            row["status"] = "unavailable_hardware_mismatch"
        frontier.extend(means)
        associations.append(row)
    adjusted = holm_adjust([r["p_value"] for r in associations], family_size=len(conditions))
    for row, p_value in zip(associations, adjusted):
        row["p_holm"] = p_value
        row["multiplicity_family"] = "all_planned_Taxi_conditions_for_this_exploratory_association"
        row["causal_claim"] = False
    return frontier, associations


def derive_reviewer_tables(episodes, curves, run_metrics, detection, catalogue, config):
    frontier, associations = effectiveness_efficiency(run_metrics, config)
    return {"budget_prefixes": budget_prefixes(episodes, curves, run_metrics),
            "failing_input_complementarity": input_complementarity(episodes, run_metrics),
            "mbrl_fault_complementarity": fault_complementarity(detection, catalogue),
            "effectiveness_efficiency_frontier": frontier,
            "effectiveness_efficiency_association": associations}
