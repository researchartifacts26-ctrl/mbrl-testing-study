"""Recalculate FrozenLake reporting from compact saved analysis-unit CSVs."""

import argparse
from collections import Counter
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np


COMMON = ("QD-Testing", "Indago", "MDPFuzz", "GMBT", "CureFuzz")
OTHER_ROLES = ("AdaStop", "STARLA", "NR-RL", "SBF", "pi-Fuzz", "FS", "MDPMorph")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_analysis_source(support, recorded_sha256):
    support = Path(support)
    contract = json.loads((support / "analysis_contract.json").read_text())
    original = contract["source_identity"]["frozenlake_publication/analysis.py"]
    supplied = contract["reporting_distribution"]["original_analysis.py"]
    if (recorded_sha256 != original["publication_sha256"]
            or recorded_sha256 != original["resume_copy_sha256"]
            or original["byte_equal"] is not True
            or recorded_sha256 != supplied["recorded_sha256"]):
        raise ValueError("Recorded FrozenLake reporting source identity differs")
    actual_sha256 = sha256(support / "original_analysis.py")
    if actual_sha256 != supplied["sha256"]:
        raise ValueError("FrozenLake reporting source checksum differs")
    return {"recorded_sha256": recorded_sha256, "distribution_sha256": actual_sha256}


def read_csv(path):
    def value(text):
        if text == "":
            return None
        if text in ("True", "False"):
            return text == "True"
        try:
            return json.loads(text)
        except (ValueError, TypeError):
            return text

    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return [{key: value(text) for key, text in row.items()}
                for row in csv.DictReader(stream)]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compare_rows(actual, expected, keys, fields):
    def index(rows):
        result = {tuple(row.get(key) for key in keys): row for row in rows}
        if len(result) != len(rows):
            raise ValueError("Duplicate comparison identity: " + ", ".join(keys))
        return result

    left, right = index(actual), index(expected)
    if left.keys() != right.keys():
        raise ValueError("Saved and calculated comparison identities differ")
    cells = 0
    for key in left:
        for field in fields:
            a, b = left[key].get(field), right[key].get(field)
            if isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)) and not isinstance(b, bool):
                same = math.isclose(a, b, rel_tol=0, abs_tol=1e-12)
            else:
                same = a == b
            if not same:
                raise ValueError(f"Recalculation differs at {key}, {field}: {a!r} versus {b!r}")
            cells += 1
    return cells


def summary_rows(runs, source, draws):
    rows = []
    for framework in source.FRAMEWORKS:
        for condition in source.CONDITIONS:
            group = [r for r in runs if r["framework"] == framework and r["condition"] == condition]
            available = [r for r in group if source.finite_number(r.get("task_failure_rate"))]
            seed = int(source.digest([source.VERSION, framework, condition, "run_mean_FR"])[:8], 16)
            stats = source._mean_ci([r["task_failure_rate"] for r in available], seed, draws)
            rows.append({
                "framework": framework, "condition": condition, "expected_units": len(group),
                "runs_with_common_endpoint": len(available),
                "eligible_confirmatory_runs": sum(r["comparison_eligible"] for r in group),
                "task_failure_rate_mean": stats.pop("mean"),
                **{"run_FR_" + key: value for key, value in stats.items()},
                "independent_unit": "tester repetition conditional on one fixed subject and fault panel",
                "bootstrap_draws": draws if len(available) > 1 else None, "analysis_rng_seed": seed,
                "availability": "descriptive_available" if available else "no_common_endpoint_evidence",
                "ten_runs_with_observed_endpoint": len(available) == 10,
                "complete_ten_run_endpoint_set": len(available) == 10 and all(r["complete"] for r in available),
                "summary_scope": "unweighted mean of run proportions; do not treat adaptive episodes as independent trials",
            })
    return rows


def overlap_rows(runs):
    index = {(r["framework"], r["condition"], r["run"]): r for r in runs}
    pairs = []
    for row in runs:
        if row["framework"] not in COMMON or row["condition"] == "clean":
            continue
        clean = index[(row["framework"], "clean", row["run"])]
        if clean["eligible_complete_primary_episodes"] != row["eligible_complete_primary_episodes"]:
            continue
        domain = row["allowed_reset_denominator"]
        if domain != clean["allowed_reset_denominator"]:
            raise ValueError("Input-overlap reset domains differ")
        a, b = clean["unique_start_states"], row["unique_start_states"]
        if any(value is None for value in (a, b, domain)) or not 0 < a <= domain or not 0 < b <= domain:
            raise ValueError("Unavailable or invalid input-state counts")
        known = a == domain or b == domain
        intersection = min(a, b) if known else None
        union = domain if known else None
        pairs.append({
            "framework": row["framework"], "condition": row["condition"], "run": row["run"],
            "clean_unit_id": clean["unit_id"], "other_unit_id": row["unit_id"],
            "eligible_clean": clean["eligible_complete_primary_episodes"],
            "eligible_other": row["eligible_complete_primary_episodes"],
            "allowed_states": domain, "distinct_clean": a, "distinct_other": b,
            "exact_overlap_known": known, "identical_sets_confirmed": a == b == domain,
            "zero_overlap_ruled_out": a + b > domain, "zero_overlap_confirmed": False,
            "intersection": intersection, "union": union,
            "jaccard_percent": 100 * intersection / union if known else None,
            "shared_lower_bound": max(0, a + b - domain), "shared_upper_bound": min(a, b),
            "identity_scope": "distinct-state counts in the recorded allowed reset-state universe",
            "input_order_verified": False, "input_frequency_verified": False,
        })
    summary = []
    for framework in COMMON:
        group = [r for r in pairs if r["framework"] == framework]
        exact = [r["jaccard_percent"] for r in group if r["exact_overlap_known"]]
        summary.append({
            "framework": framework, "pairs": len(group), "exact_overlap_known": len(exact),
            "identical_sets_confirmed": sum(r["identical_sets_confirmed"] for r in group),
            "zero_overlap_ruled_out": sum(r["zero_overlap_ruled_out"] for r in group),
            "zero_overlap_confirmed": sum(r["zero_overlap_confirmed"] for r in group),
            "mean_overlap_percent": float(np.mean(exact)) if len(exact) == len(group) and group else None,
            "mean_status": "available" if len(exact) == len(group) and group else "exact_overlap_unavailable_for_some_pairs",
        })
    return pairs, summary


def final_type_intervals(types, source, protocol_path):
    plan = json.loads(Path(protocol_path).read_text())['R82']
    verify_analysis_source(Path(__file__).parent, plan['source_sha256'])
    rows = []
    for framework in COMMON:
        for label in ('hole_entry', 'horizon_exhaustion'):
            group = [r for r in types if r['framework'] == framework and r['condition'] == 'clean'
                     and r['failure_type'] == label and source.finite_number(r['failed_episodes_of_type'])
                     and r['eligible_episodes'] > 0]
            if [r['run'] for r in group] != list(range(1, 11)):
                raise ValueError('Missing or reordered FrozenLake repetitions')
            rates = [r['failed_episodes_of_type'] / r['eligible_episodes'] for r in group]
            estimate = source._mean_ci(rates, plan['seed'], plan['draws'])
            rows.append({'framework': framework, 'failure_type': label, 'runs': len(group),
                         'count': sum(r['failed_episodes_of_type'] for r in group),
                         'mean_rate_percent': float(np.mean(rates)) * 100,
                         'ci_low_percent': estimate['ci_low'] * 100, 'ci_high_percent': estimate['ci_high'] * 100,
                         'ci_status': 'recomputed_original_helper_documented_protocol'})
    return rows


def reproduce(data_dir, output_dir):
    data, output = Path(data_dir).resolve(), Path(output_dir).resolve()
    inputs = data / "analysis"
    support = Path(__file__).resolve().parent
    if output == data or output.is_relative_to(data) or data.is_relative_to(output):
        raise ValueError("Use an output directory separate from saved results")
    if output == support or output.is_relative_to(support) or support.is_relative_to(output):
        raise ValueError("Use an output directory separate from reporting code")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new or empty output directory")
    manifest = json.loads((inputs / "source_manifest.json").read_text())
    for item in manifest["input_files"]:
        if sha256(inputs / item["file"]) != item["sha256"]:
            raise ValueError("Saved input differs: " + item["file"])
    source_authentication = verify_analysis_source(support, manifest["reporting_source"]["sha256"])
    source = load_module("frozenlake_original_analysis", support / "original_analysis.py")
    contract = json.loads((support / "analysis_contract.json").read_text())
    draws = contract["statistical_plan"]["bootstrap_draws"]
    runs = read_csv(inputs / "run_metrics.csv")
    prefixes = read_csv(inputs / "budget_prefixes.csv")
    types = read_csv(inputs / "failure_types_by_run.csv")
    matched = read_csv(inputs / "matched_validation_summary.csv")
    native = read_csv(inputs / "native_alarm_validation.csv")
    populations = read_csv(inputs / "native_population_status.csv")
    fault_panels = read_csv(inputs / "fault_panel_summary.csv")
    mdp = read_csv(inputs / "mdpmorph_record_counts.csv")
    if len({r["unit_id"] for r in runs}) != len(runs):
        raise ValueError("Duplicate tester unit")
    for row in runs:
        failures, total = row["task_failed_episodes"], row["eligible_complete_primary_episodes"]
        rate = row["task_failure_rate"]
        if total:
            if failures is None or not math.isclose(failures / total, rate, rel_tol=0, abs_tol=1e-12):
                raise ValueError("Recorded rate differs from counts: " + row["unit_id"])
        elif rate is not None or failures is not None:
            raise ValueError("Unavailable endpoint has a numeric failure result: " + row["unit_id"])
    summary = summary_rows(runs, source, draws)
    pairwise = source.unpaired_statistics(runs, draws)
    checked = compare_rows(summary, read_csv(inputs / "reference/framework_by_task.csv"),
                           ("framework", "condition"), ("runs_with_common_endpoint", "eligible_confirmatory_runs",
                           "task_failure_rate_mean", "run_FR_sd", "run_FR_median", "run_FR_minimum",
                           "run_FR_maximum", "run_FR_ci_low", "run_FR_ci_high", "analysis_rng_seed"))
    checked += compare_rows(pairwise, read_csv(inputs / "reference/pairwise_statistics.csv"),
                            ("condition", "left", "right"), ("independent_left_blocks", "independent_right_blocks",
                            "p_value", "p_holm", "effect_mean_difference", "probability_superiority_A12",
                            "rank_biserial_effect", "ci_low", "ci_high", "analysis_rng_seed", "status"))

    coverage, cost_summary, native_categories = [], [], []
    for framework in source.FRAMEWORKS:
        for condition in source.CONDITIONS:
            group = [r for r in runs if r["framework"] == framework and r["condition"] == condition]
            categories = Counter()
            for row in group:
                categories.update(row["native_decision_categories"])
            coverage.append({
                "framework": framework, "condition": condition, "expected_units": len(group),
                "verified_units": sum(r["extraction_status"] in {"verified", "complete", "verified_with_documented_omissions"} for r in group),
                "complete_procedures": sum(r["complete"] for r in group),
                "terminal_procedures": sum(r["procedure_terminal"] for r in group),
                "status_counts": dict(Counter(r["status"] for r in group)),
                "common_endpoint_runs": sum(source.finite_number(r["task_failure_rate"]) for r in group),
                "native_validity_not_implied_by_execution_completion": True,
            })
            values = [r["measured_wall_seconds"] for r in group if source.finite_number(r["measured_wall_seconds"])]
            cost_summary.append({
                "framework": framework, "condition": condition, "expected_units": len(group),
                "runs_with_recorded_cost": len(values),
                "measured_native_unit_seconds_sum": sum(values) if values else None,
                "measured_native_unit_seconds_mean": float(np.mean(values)) if values else None,
                "complete_timing_runs": sum(r["timing_complete"] for r in group),
                "isolated_intrinsic_timing_runs": sum(r["intrinsic_timing_comparable"] for r in group),
                "cost_scope": "summed measured unit invocation walls, not campaign makespan; validation/shared preparation separate",
            })
            native_categories.append({
                "framework": framework, "condition": condition,
                "binary_records": categories["binary_decided"],
                "numeric_records": categories["quantitative_measured"],
                "inconclusive_records": categories["inconclusive_native_claim"],
                "unresolved_records": categories["pending_native_case"],
                "scope": "record categories, not independent alarms or native truth labels",
            })
    checked += compare_rows(coverage, read_csv(inputs / "reference/framework_by_condition_coverage.csv"),
                            ("framework", "condition"), ("expected_units", "verified_units", "complete_procedures",
                            "terminal_procedures", "status_counts", "common_endpoint_runs"))
    checked += compare_rows(cost_summary, read_csv(inputs / "reference/computational_cost_by_framework.csv"),
                            ("framework", "condition"), ("runs_with_recorded_cost", "measured_native_unit_seconds_sum",
                            "measured_native_unit_seconds_mean", "complete_timing_runs", "isolated_intrinsic_timing_runs"))

    output.mkdir(parents=True, exist_ok=True)
    muprl = load_module("frozenlake_muprl_reporting", support / "muprl.py")
    final_stage = muprl.recalculate(data / "muprl_final_stage", support.parent / "DynaQ_FrozenLake_Source.zip",
                                    output / "muprl_final_stage")
    final_populations = {r["condition"]: r for r in final_stage["outcomes"]}
    final_blocks = muprl.read_csv(data / "muprl_final_stage/blocks.csv")

    final = {}
    final["R3"] = []
    for framework in source.FRAMEWORKS:
        group = [r for r in runs if r["framework"] == framework]
        final["R3"].append({
            "framework": framework, "runs": len(group), "base_status_counts": dict(Counter(r["status"] for r in group)),
            "recorded_tests": sum(r["known_physical_executions"] for r in group),
            "task_episodes": sum(r["eligible_complete_primary_episodes"] for r in group),
            "separate_final_stage_blocks": len(final_blocks) if framework == "μPRL" else 0,
        })

    def endpoint_table(frameworks):
        result = []
        for row in summary:
            if row["condition"] != "clean" or row["framework"] not in frameworks:
                continue
            group = [r for r in runs if r["condition"] == "clean" and r["framework"] == row["framework"]
                     and source.finite_number(r["task_failure_rate"])]
            result.append({
                "framework": row["framework"], "runs": len(group),
                "failures": sum(r["task_failed_episodes"] for r in group),
                "eligible_episodes": sum(r["eligible_complete_primary_episodes"] for r in group),
                "mean_fr_percent": 100 * row["task_failure_rate_mean"],
                "ci_low_percent": None if row["run_FR_ci_low"] is None else 100 * row["run_FR_ci_low"],
                "ci_high_percent": None if row["run_FR_ci_high"] is None else 100 * row["run_FR_ci_high"],
                "descriptive_only": row["framework"] == "GMBT" or row["framework"] not in COMMON,
            })
        return result

    final["R6"] = endpoint_table(COMMON)
    final["R14"] = endpoint_table(OTHER_ROLES)
    final["R19"] = [r for r in pairwise if r["condition"] == "clean"]
    final["R27"] = [r for r in native_categories if r["condition"] == "clean"]
    final["R28"] = []
    for framework in source.FRAMEWORKS:
        group = [r for r in native_categories if r["framework"] == framework]
        final["R28"].append({"framework": framework,
                            **{key: sum(r[key] for r in group) for key in ("binary_records", "numeric_records", "inconclusive_records", "unresolved_records")}})
    final["R29"] = []
    for row in populations:
        if row["framework"] != "μPRL":
            continue
        item = final_populations.get(row["condition"], row)
        scores = item.get("mutation_scores") or {}
        final["R29"].append({
            "condition": row["condition"], "weak_score": scores.get("weak"),
            "strong_score": scores.get("strong"), "sensitivity": item.get("sensitivity"),
            "status": item.get("status"), "undefined_reason": item.get("undefined_reason"),
            "aggregation_scope": "recalculated final-stage blocks" if row["condition"] in final_populations else "saved native population procedure outcome",
        })
    final["R41"] = [{"configuration": "FrozenLake", "resolved_negative_references": sum(r["fp"] + r["tn"] for r in native),
                       "false_alarm_rate": None, "status": "no_independent_same_claim_negative_reference"}]
    if final["R41"][0]["resolved_negative_references"]:
        raise ValueError("Unexpected independent negative references require review")

    budgets, ttf, costs, stability = [], [], [], []
    for framework in source.FRAMEWORKS:
        group = [r for r in runs if r["framework"] == framework and r["condition"] == "clean"]
        values = [r["measured_wall_seconds"] for r in group if source.finite_number(r["measured_wall_seconds"])]
        costs.append({"framework": framework, "timed_runs": len(values), "complete_timing": sum(r["timing_complete"] for r in group),
                      "median_seconds": float(np.median(values)) if values else None,
                      "minimum_seconds": min(values) if values else None, "maximum_seconds": max(values) if values else None})
        if framework not in COMMON:
            continue
        first = [r["ttf_charged_execution"] for r in group if r["ttf_status"] == "observed" and source.finite_number(r["ttf_charged_execution"])]
        for budget in (300, 500):
            eligible = [r for r in prefixes if r["framework"] == framework and r["condition"] == "clean" and r["prefix"] == budget
                        and r["prefix_status"] == "observed" and source.finite_number(r["task_failure_rate"])]
            rates = [r["task_failure_rate"] for r in eligible]
            budgets.append({"framework": framework, "budget": budget, "contributing_runs": len(rates),
                            "planned_runs": len(group), "mean_fr_percent": float(np.mean(rates)) * 100 if rates else None,
                            "sd_pp": float(np.std(rates, ddof=1)) * 100 if len(rates) > 1 else None,
                            "runs_with_failure": len(first), "ttf_median_tests": float(np.median(first)) if first else None,
                            "ttf_minimum_tests": min(first) if first else None, "ttf_maximum_tests": max(first) if first else None,
                            "right_censored_runs": sum(r["ttf_status"] == "right_censored" for r in group)})
        times = [r["ttf_measured_invocation_seconds"] for r in group if r["ttf_status"] == "observed" and source.finite_number(r["ttf_measured_invocation_seconds"])]
        ttf.append({"framework": framework, "timed_runs": len(times),
                    "median_seconds": float(np.median(times)) if times else None,
                    "q1_seconds": float(np.quantile(times, .25)) if times else None,
                    "q3_seconds": float(np.quantile(times, .75)) if times else None,
                    "clock": "recorded invocation time up to first eligible failure"})
        rates = [r["task_failure_rate"] for r in group if source.finite_number(r["task_failure_rate"])]
        stability.append({"framework": framework, "runs": len(rates), "sd_pp": float(np.std(rates, ddof=1)) * 100,
                          "minimum_fr_percent": min(rates) * 100, "maximum_fr_percent": max(rates) * 100})
    final["R43"], final["R49"], final["R58"], final["R71"] = budgets, ttf, costs, stability
    final["R77"] = [r for r in budgets if r["budget"] == 300]
    qd = [r for r in runs if r["condition"] == "clean" and r["framework"] == "QD-Testing"
          and r["live_execution_timing_complete"] is True]
    qd_time = sum(r["recorded_live_execution_seconds"] for r in qd)
    qd_tests = sum(r["eligible_complete_primary_episodes"] for r in qd)
    final["R65"] = [{"configuration": "FrozenLake", "runs": len(qd), "timed_tests": qd_tests,
                       "total_execution_seconds": qd_time, "mean_execution_seconds_per_test": qd_time / qd_tests}]

    mdp_clean = next(r for r in mdp if r["condition"] == "clean")
    mdp_runs = [r for r in runs if r["framework"] == "MDPMorph" and r["condition"] == "clean"]
    mdp_counts = [r["native_decision_categories"].get("binary_decided", 0) for r in mdp_runs]
    mdp_unresolved = [sum(r["native_decision_categories"].get(key, 0)
                          for key in ("pending_native_case", "inconclusive_native_claim")) for r in mdp_runs]
    if mdp_clean["true"] != 0 or sum(mdp_counts) != mdp_clean["binary"]:
        raise ValueError("MDPMorph aggregate does not establish the reported per-run zero positives")
    final["R79"] = [{"configuration": "FrozenLake", "framework": "MDPMorph", "native_outcome": "MR4/MR5 violations",
                       "runs": len(mdp_runs), "resolved_minimum": min(mdp_counts), "resolved_maximum": max(mdp_counts),
                       "positive_mean": 0.0, "positive_minimum": 0, "positive_maximum": 0,
                       "positive_rate_percent_mean": 0.0, "positive_rate_sd_pp": 0.0,
                       "unresolved_minimum": min(mdp_unresolved), "unresolved_maximum": max(mdp_unresolved),
                       "evidence": "zero aggregate positive count and recorded run-level resolved denominators"}]

    final["R82"] = final_type_intervals(types, source, support.parents[1] / 'replication/final_additional_interval_protocol.json')
    diversity_reference = read_csv(inputs / "reference/final_R82_reported.csv")
    checked += compare_rows(final["R82"], diversity_reference, ("framework", "failure_type"), ("count", "mean_rate_percent"))
    final["R91"] = [{**{key: row[key] for key in ("condition", "activation_count", "local_numerical_effect_count",
                       "q_changed_state_count", "greedy_policy_changed_states", "exposure_updates_per_condition", "clean_sham_q_identical")},
                       "greedy_policy_changed_state_count": len(row["greedy_policy_changed_states"])}
                     for row in fault_panels]
    final["R99"] = [{"framework": r["framework"], "condition": r["condition"], "runs": r["runs_with_common_endpoint"],
                       "mean_fr_percent": 100 * r["task_failure_rate_mean"]} for r in summary if r["framework"] in COMMON]
    valid_matches = [r for r in matched if r["valid_counterfactuals"] > 0]
    final["R106"] = []
    for row in valid_matches:
        if row["condition"] in ("clean", "sham"):
            continue
        final["R106"].append({"framework": row["framework"], "condition": row["condition"], "run": row["run"], "runs": 1,
                              "pairs": row["valid_counterfactuals"], "new_failures": row["induced_task_failures"],
                              "existing_failures": row["inherited_task_failures"], "prevented_failures": row["prevented_task_failures"],
                              "new_percent": 100 * row["induced_task_failures"] / row["valid_counterfactuals"],
                              "ci_low_percent": None, "ci_high_percent": None, "ci_status": "one_matched_repetition",
                              "matching_scope": row["matching_scope"]})
    overlaps, final["R115"] = overlap_rows(runs)

    tables = {"framework_by_task": summary, "pairwise_statistics": pairwise, "framework_by_condition_coverage": coverage,
              "computational_cost_by_framework": cost_summary, "native_framework_condition_records": native_categories,
              "matched_validation_summary": valid_matches, "input_overlap_by_run": overlaps,
              "budget_results": budgets}
    for name, rows in tables.items():
        source.save_csv(output / "tables" / (name + ".csv"), rows)
    for name, rows in final.items():
        source.save_csv(output / "tables/final" / (name + ".csv"), rows)
    for item in manifest["input_files"]:
        if sha256(inputs / item["file"]) != item["sha256"]:
            raise RuntimeError("Saved input changed during reporting: " + item["file"])
    validation = {
        "status": "matched_saved_csv_recalculations",
        "configuration": "FrozenLake", "independent_tester_units": len(runs),
        "saved_reference_cells_checked": checked, "pairwise_contrasts_recomputed": len(pairwise),
        "bootstrap_draws": draws, "recorded_analysis_identity_verified": True,
        "reporting_source_authentication": source_authentication,
        "saved_inputs_unchanged": True, "training_or_episode_execution": False,
        "main_native_population_scope": "saved native procedure outcomes; not re-executed from unavailable main-population blocks",
        "separate_muprl_final_stage": final_stage["validation"]["status"],
        "tables_recalculated": sorted(final),
        "remaining_final_alignment": [],
        "R82_interval_pairs_recomputed": len(final["R82"]),
        "R82_unavailable_supported_interval_pairs": sum(r['ci_low_percent'] is None or r['ci_high_percent'] is None for r in final["R82"]),
        "recorded_limitations": ["FrozenLake GMBT remains descriptive.",
                                 "Matched outcomes cover one repetition per framework-condition; no repeated-run CI.",
                                 "Input overlap uses distinct-state count proofs; unknown exact overlaps remain blank.",
                                 "CSV recomputation does not repeat full trajectory/oracle validation."],
    }
    source.save_json(output / "validation.json", validation)
    return validation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    print(json.dumps(reproduce(**vars(parser.parse_args())), indent=2))
