"""Reproduce PETS statistics from frozen canonical count/provenance tables.

No training, evaluation, source Drive access, collector restart or lock mutation.
Outputs are new directories only. Hardware eligibility is frozen before tests.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import itertools
import json
import math
from pathlib import Path
import platform

import numpy as np

import close_statistics as cs

HERE = Path(__file__).resolve().parent
VERSION = "pets_source_runtime_overlap_statistics_v1"
INPUT_SHA256 = "1fd75fbc23fe3907bedc6c3631af2e57be3a3ae450c0a2cc2c2bbbc3f19569b9"


def validate_input(data, input_hash):
    cs.require(input_hash == INPUT_SHA256, "Frozen statistical input bytes changed; explicit review required")
    cs.require(data["schema"] == "pets_frozen_statistical_inputs_v1", "Unrecognized frozen projection")
    cs.require(cs.sha(cs.canonical(data["scientific_configuration"])) == cs.CONFIG_ID, "Effective config digest differs")
    runs = data["candidate_runs"]
    cs.require(len(runs) == len({r["store_id"] for r in runs}) == 350, "Candidate count/uniqueness differs")
    groups = defaultdict(list)
    for r in runs:
        cs.exact_fraction(r)
        cs.require(r["source_id"] == cs.SOURCE_ID and r["scientific_config_id"] == cs.CONFIG_ID, "Run identity differs")
        cs.require(r["execution_variant"] == "original_AB" and r["stage"] == "testing", "Run stage/variant differs")
        expected_source = "A" if r["tester_rep"] <= 5 else "B"
        cs.require(r["source"] == expected_source, "A/B assignment differs")
        groups[(r["condition"], r["framework"])].append(r)
    cs.require(set(groups) == set(itertools.product(cs.CONDITIONS, cs.FRAMEWORKS)), "Method-condition matrix differs")
    cs.require(all(sorted(r["tester_rep"] for r in group) == list(range(1, 11)) for group in groups.values()),
               "Complete ten-repetition identity differs")
    for condition in cs.CONDITIONS:
        rr = [r for r in runs if r["condition"] == condition]
        cs.require(all(len({r[key] for r in rr}) == 1 for key in ("controller_id", "model_id", "subject_id", "oracle_id")),
                   "Condition subject semantics differ")
    family = data["original_342_slot_family"]
    cs.require(len(family) == len({r["contrast_id"] for r in family}) == 342, "Original family changed")
    cs.require(sum(r["status"] != "HELD" for r in family) == 105, "Original eligible contrasts changed")
    cs.require(sum(r["hardware"]["mixed_session_hardware"] for r in runs) == 11, "Mixed-run cohort changed")
    return groups


def runtime_key(row):
    h = row["hardware"]
    if not h["all_observed_session_receipts_recovered"] or h["missing_observed_session_receipts"]:
        return None, "observed_session_receipt_missing"
    if not h["terminal_receipt_matches_commit_and_status"]:
        return None, "terminal_session_receipt_not_bound_to_run"
    if len(h["session_hardware_ids"]) != 1 or h["mixed_session_hardware"]:
        return None, "mixed_runtime_run_retained_descriptively_only"
    return (row["source"], h["session_hardware_ids"][0]), None


def make_plan(data, groups):
    """Eligibility reads identities/runtime metadata, never outcome values."""
    plans = []
    for original in data["original_342_slot_family"]:
        row = {key: original[key] for key in ("contrast_id", "condition", "left_framework", "right_framework", "left_variant", "right_variant")}
        row.update(original_status=original["status"], status="HELD_ORIGINAL_COMMON_ENDPOINT", strata=[],
                   original_hold_reasons=original["hold_reasons"], retained_left_store_ids=[], retained_right_store_ids=[],
                   excluded_runs=[], n_left_overlap=0, n_right_overlap=0)
        if original["status"] == "HELD":
            plans.append(row)
            continue
        left = groups[(row["condition"], row["left_framework"])]
        right = groups[(row["condition"], row["right_framework"])]
        by_side = {"left": defaultdict(list), "right": defaultdict(list)}
        for side, runs in (("left", left), ("right", right)):
            for run in runs:
                key, reason = runtime_key(run)
                if reason:
                    row["excluded_runs"].append({"side": side, "store_id": run["store_id"], "tester_rep": run["tester_rep"], "reason": reason})
                else:
                    by_side[side][key].append(run)
        common = sorted(set(by_side["left"]) & set(by_side["right"]))
        for side in ("left", "right"):
            for key, runs in by_side[side].items():
                if key not in common:
                    row["excluded_runs"].extend({"side": side, "store_id": run["store_id"], "tester_rep": run["tester_rep"],
                                                 "reason": "no_opposing_framework_run_in_same_source_runtime"} for run in runs)
        if not common:
            row["status"] = "HELD_NO_SHARED_SOURCE_RUNTIME_STRATUM"
            plans.append(row)
            continue
        total_information = sum(Fraction(len(by_side["left"][key]) * len(by_side["right"][key]),
                                         len(by_side["left"][key]) + len(by_side["right"][key])) for key in common)
        for key in common:
            ll = sorted(by_side["left"][key], key=lambda r: r["tester_rep"])
            rr = sorted(by_side["right"][key], key=lambda r: r["tester_rep"])
            info = Fraction(len(ll) * len(rr), len(ll) + len(rr))
            weight = info / total_information
            row["strata"].append({"source": key[0], "hardware_id": key[1],
                                   "n_left": len(ll), "n_right": len(rr),
                                   "left_store_ids": [r["store_id"] for r in ll],
                                   "right_store_ids": [r["store_id"] for r in rr],
                                   "weight_numerator": weight.numerator, "weight_denominator": weight.denominator,
                                   "information_numerator": info.numerator, "information_denominator": info.denominator,
                                   "label_allocations": math.comb(len(ll) + len(rr), len(ll))})
            row["retained_left_store_ids"].extend(r["store_id"] for r in ll)
            row["retained_right_store_ids"].extend(r["store_id"] for r in rr)
        row.update(status="ELIGIBLE_SOURCE_RUNTIME_OVERLAP", n_left_overlap=len(row["retained_left_store_ids"]),
                   n_right_overlap=len(row["retained_right_store_ids"]),
                   allocation_count=math.prod(s["label_allocations"] for s in row["strata"]),
                   all_weighted_cells_have_at_least_two_runs=all(s["n_left"] >= 2 and s["n_right"] >= 2 for s in row["strata"]))
        plans.append(row)
    return {"version": VERSION, "eligibility_uses_outcomes": False, "all_original_descriptive_runs_retained": 350,
            "mixed_runtime_runs_not_dropped_from_descriptives": 11,
            "family_size": 342, "plans": plans}


def subset_sum_counts(values, count):
    """Exact label-allocation multiplicities, retaining duplicate observations."""
    dp = [Counter() for _ in range(count + 1)]
    dp[0][0] = 1
    for i, value in enumerate(values):
        for selected in range(min(i + 1, count), 0, -1):
            for subtotal, multiplicity in list(dp[selected - 1].items()):
                dp[selected][subtotal + value] += multiplicity
    return dp[count]


def exact_overlap_test(strata):
    """All allocations under fixed per-stratum nL/nR; exact centered contrast."""
    rates = [v for left, right in strata for v in left + right]
    denominator = math.lcm(*(v.denominator for v in rates))
    centering_denominator = math.lcm(*(len(left) + len(right) for left, right in strata))
    total_information = sum(Fraction(len(left) * len(right), len(left) + len(right)) for left, right in strata)
    cs.require(total_information > 0, "No inferential overlap")
    distribution = Counter({0: 1})
    observed_left, centering = 0, 0
    cliff = Fraction(0)
    for left, right in strata:
        n, m = len(left), len(right)
        cs.require(n > 0 and m > 0, "Nonoverlap stratum included")
        x, y = [int(v * denominator) for v in left], [int(v * denominator) for v in right]
        observed_left += sum(x)
        centering += n * (centering_denominator // (n + m)) * sum(x + y)
        local = subset_sum_counts(x + y, n)
        following = Counter()
        for previous, pc in distribution.items():
            for value, count in local.items():
                following[previous + value] += pc * count
        distribution = following
        weight = Fraction(n * m, n + m) / total_information
        signed_pairs = sum((a > b) - (a < b) for a in x for b in y)
        cliff += weight * Fraction(signed_pairs, n * m)
    observed_numerator = centering_denominator * observed_left - centering
    allocations = sum(distribution.values())
    cs.require(allocations == math.prod(math.comb(len(x) + len(y), len(x)) for x, y in strata), "Allocation multiplicity mismatch")
    cs.require(sum((centering_denominator * value - centering) * count for value, count in distribution.items()) == 0,
               "Conditional null is not centered at zero")
    extreme = sum(count for value, count in distribution.items()
                  if abs(centering_denominator * value - centering) >= abs(observed_numerator))
    p = Fraction(extreme, allocations)
    effect = Fraction(observed_numerator, centering_denominator * denominator) / total_information
    return {"exact_two_sided_p": float(p), "p_exact_numerator": p.numerator, "p_exact_denominator": p.denominator,
            "assignments_evaluated": allocations, "extreme_assignments": extreme,
            "overlap_FR_difference_percentage_points": float(100 * effect),
            "overlap_effect_exact_numerator": effect.numerator, "overlap_effect_exact_denominator": effect.denominator,
            "overlap_weighted_cliffs_delta": float(cliff), "cliffs_delta_exact_numerator": cliff.numerator,
            "cliffs_delta_exact_denominator": cliff.denominator,
            "null_statistic_mean_exact_zero_verified": True,
            "tie_rule": "inclusive_absolute_centered_integer_statistic",
            "two_sided_convention": "absolute_extremeness_not_doubled_one_sided_for_unbalanced_strata"}


def overlap_bootstrap(strata, label):
    singleton = any(len(x) < 2 or len(y) < 2 for x, y in strata)
    if singleton:
        return {"effect_ci_status": "WITHHELD_SINGLETON_WEIGHTED_CELL", "effect_ci95_low_pp": None,
                "effect_ci95_high_pp": None, "cliffs_ci95_low": None, "cliffs_ci95_high": None,
                "bootstrap_resamples": 0, "bootstrap_seed_hex": None,
                "reason": "Independent bootstrap cannot estimate sampling variance for at least one positive-weight cell with one run"}
    rng, seed = cs.rng_for([VERSION, "overlap", label])
    denominator = math.lcm(*(v.denominator for x, y in strata for v in x + y))
    info = [Fraction(len(x) * len(y), len(x) + len(y)) for x, y in strata]
    weights = [float(a / sum(info)) for a in info]
    mean_draws, delta_draws = np.zeros(cs.BOOTSTRAPS), np.zeros(cs.BOOTSTRAPS)
    for weight, (left, right) in zip(weights, strata):
        x, y = np.asarray([int(v * denominator) for v in left]), np.asarray([int(v * denominator) for v in right])
        xd = x[rng.integers(len(x), size=(cs.BOOTSTRAPS, len(x)))]
        yd = y[rng.integers(len(y), size=(cs.BOOTSTRAPS, len(y)))]
        mean_draws += weight * 100 * (xd.mean(axis=1) - yd.mean(axis=1)) / denominator
        delta_draws += weight * np.sign(xd[:, :, None] - yd[:, None, :]).mean(axis=(1, 2))
    degenerate = bool(np.all(mean_draws == mean_draws[0]))
    cliff_degenerate = bool(np.all(delta_draws == delta_draws[0]))
    low, high = np.quantile(mean_draws, (0.025, 0.975), method="linear")
    clow, chigh = np.quantile(delta_draws, (0.025, 0.975), method="linear")
    return {"effect_ci_status": "WITHHELD_DEGENERATE_EMPIRICAL_DISTRIBUTION" if degenerate else "POINTWISE_EXPLORATORY_STRATIFIED_PERCENTILE",
            "effect_ci95_low_pp": None if degenerate else float(low), "effect_ci95_high_pp": None if degenerate else float(high),
            "cliffs_ci95_low": None if cliff_degenerate else float(clow), "cliffs_ci95_high": None if cliff_degenerate else float(chigh),
            "cliffs_ci_status": "WITHHELD_DEGENERATE_EMPIRICAL_DISTRIBUTION" if cliff_degenerate else "POINTWISE_EXPLORATORY_STRATIFIED_PERCENTILE",
            "bootstrap_resamples": cs.BOOTSTRAPS, "bootstrap_seed_hex": seed}


def adjust_342(rows):
    cs.require(len(rows) == 342, "Do not narrow the old family")
    ranked = sorted((Fraction(r["p_exact_numerator"], r["p_exact_denominator"])
                     if r.get("p_exact_numerator") is not None else Fraction(1), i) for i, r in enumerate(rows))
    running = Fraction(0)
    for rank, (p, i) in enumerate(ranked):
        running = min(Fraction(1), max(running, (342 - rank) * p))
        if rows[i].get("p_exact_numerator") is not None:
            rows[i].update(holm_adjusted_p=float(running), holm_exact_numerator=running.numerator,
                           holm_exact_denominator=running.denominator, holm_below_0p05=bool(running <= cs.ALPHA))


def source_sensitivity(data):
    groups = defaultdict(lambda: defaultdict(list))
    for run in data["candidate_runs"]:
        groups[(run["condition"], run["framework"])][run["source"]].append(cs.exact_fraction(run))
    rows = []
    for original in data["original_342_slot_family"]:
        row = {k: original[k] for k in ("contrast_id", "condition", "left_framework", "right_framework")}
        row.update(status="HELD_ORIGINAL_COMMON_ENDPOINT", exact_two_sided_p=None,
                   holm_adjusted_p=None, holm_below_0p05=None, hold_reasons=original["hold_reasons"],
                   interpretation="ASSUMPTION_DEPENDENT_SOURCE_ONLY_MIXED_RUNTIME_WORKFLOW_SENSITIVITY")
        if original["status"] != "HELD":
            left, right = groups[(row["condition"], row["left_framework"])], groups[(row["condition"], row["right_framework"])]
            row.update(cs.bootstrap_contrast(left, right, ["pair", original["contrast_id"]]))
            row.update(cs.exact_stratified_label_test(left, right))
            row["status"] = "COMPUTED_ASSUMPTION_DEPENDENT_SOURCE_ONLY_SENSITIVITY"
        rows.append(row)
    adjust_342(rows)
    summaries = []
    for (condition, framework), values in sorted(groups.items()):
        summaries.append({"condition": condition, "framework": framework,
                          **cs.bootstrap_group(values, ["group", condition, framework]),
                          "interpretation": "EMPIRICAL_SOURCE_ONLY_BOOTSTRAP_REQUIRES_HARDWARE_OUTCOME_INVARIANCE"})
    return {"interpretation": "Not final unqualified framework inference: known within-source runtime mixtures differ by framework",
            "global_family_size": 342, "computed_contrasts": 105, "held_contrasts": 237,
            "group_FR_intervals_assumption_dependent": summaries, "contrasts": rows}


def run(input_path, output, plan_only=False):
    data, input_hash = cs.read_json(input_path)
    groups = validate_input(data, input_hash)
    plan = make_plan(data, groups)
    output.mkdir(parents=True, exist_ok=False)
    cs.write_json(output / "OUTCOME_INDEPENDENT_ELIGIBILITY_PLAN.json", plan)
    # The plan is durably written before the first test is computed.
    plan_hash = cs.sha((output / "OUTCOME_INDEPENDENT_ELIGIBILITY_PLAN.json").read_bytes())
    if plan_only:
        print(json.dumps({"plan": str(output), "plan_sha256": plan_hash,
                          "statuses": dict(Counter(r["status"] for r in plan["plans"])),
                          "no_p_values_computed": True}, indent=2))
        return
    by_store = {r["store_id"]: r for r in data["candidate_runs"]}
    comparisons, strata_rows, exclusions = [], [], []
    for planned in plan["plans"]:
        labels = {key: planned[key] for key in ("contrast_id", "condition", "left_framework", "right_framework")}
        row = {**labels, "status": planned["status"], "exact_two_sided_p": None,
               "holm_adjusted_p": None, "holm_below_0p05": None, "global_family_size": 342,
               "n_left_original_descriptive": 10 if planned["original_status"] != "HELD" else None,
               "n_right_original_descriptive": 10 if planned["original_status"] != "HELD" else None,
               "n_left_overlap": planned["n_left_overlap"], "n_right_overlap": planned["n_right_overlap"],
               "n_shared_source_runtime_strata": len(planned["strata"]), "paired_repetitions": False,
               "source_runtime_strata": planned["strata"], "original_hold_reasons": planned["original_hold_reasons"],
               "estimand": "pair_specific_information_weighted_source_by_single_runtime_overlap_FR_difference",
               "scope": "posthoc_fixed_controller_conditional_overlap_not_full_ten_run_or_independent_agent_effect"}
        exclusions.extend({**labels, **exclusion} for exclusion in planned["excluded_runs"])
        strata_rows.extend({**labels, **s} for s in planned["strata"])
        if planned["status"] == "ELIGIBLE_SOURCE_RUNTIME_OVERLAP":
            strata = [([cs.exact_fraction(by_store[sid]) for sid in stratum["left_store_ids"]],
                       [cs.exact_fraction(by_store[sid]) for sid in stratum["right_store_ids"]]) for stratum in planned["strata"]]
            row.update(exact_overlap_test(strata))
            row.update(overlap_bootstrap(strata, row["contrast_id"]))
            row["status"] = "COMPUTED_POSTHOC_SOURCE_RUNTIME_OVERLAP"
            cs.require(row["assignments_evaluated"] == planned["allocation_count"], "Test modified frozen eligibility")
        comparisons.append(row)
    adjust_342(comparisons)
    summary = []
    for condition in cs.CONDITIONS:
        rows = [r for r in comparisons if r["condition"] == condition]
        computed = [r for r in rows if r["exact_two_sided_p"] is not None]
        summary.append({"condition": condition, "original_family_slots": len(rows), "computed_overlap_contrasts": len(computed),
                        "held_slots": len(rows) - len(computed), "global_Holm_family_size": 342,
                        "Holm_rejections_at_0p05": sum(r["holm_below_0p05"] for r in computed),
                        "n_left_overlap_range": [min(r["n_left_overlap"] for r in computed), max(r["n_left_overlap"] for r in computed)] if computed else None,
                        "n_right_overlap_range": [min(r["n_right_overlap"] for r in computed), max(r["n_right_overlap"] for r in computed)] if computed else None,
                        "allocation_count_range": [min(r["assignments_evaluated"] for r in computed), max(r["assignments_evaluated"] for r in computed)] if computed else None,
                        "effect_CIs_withheld_singleton": sum(r.get("effect_ci_status") == "WITHHELD_SINGLETON_WEIGHTED_CELL" for r in computed)})
    result = {"version": VERSION, "input_sha256": input_hash, "eligibility_plan_sha256": plan_hash,
              "hardware_contract_sha256": cs.sha((HERE / "HARDWARE_OVERLAP_CONTRACT.md").read_bytes()),
              "script_sha256": cs.sha(Path(__file__).read_bytes()),
              "runtime": {"python": platform.python_version(), "numpy": np.__version__},
              "input_provenance": data["provenance"], "all_350_runs_preserved_descriptively": True,
              "mixed_runtime_runs_retained_descriptively": 11, "single_runtime_candidates": 339,
              "eligibility_uses_outcomes": False, "family_size": 342,
              "computed_overlap_contrasts": sum(r["exact_two_sided_p"] is not None for r in comparisons),
              "held_slots": sum(r["exact_two_sided_p"] is None for r in comparisons),
              "native_statistics_entered_common_family": False, "new_experiments_run": False,
              "generic_framework_superiority_certified": False,
              "limitations": ["Posthoc conditional overlap estimand differs by framework pair",
                              "Hardware control does not prove random assignment or remove every scheduling/numerical confound",
                              "Singleton cells lack empirically estimable variance; corresponding effect intervals withheld",
                              "No equivalence or independent-agent-population claim from nonrejection",
                              "Full source-only mixed-runtime tests are assumption-dependent sensitivity only"],
              "tables": {"condition_summary": summary, "hardware_overlap_comparisons": comparisons,
                         "hardware_overlap_strata": strata_rows, "hardware_overlap_exclusions": exclusions}}
    cs.write_json(output / "HARDWARE_OVERLAP_STATISTICS.json", result)
    for name, rows in result["tables"].items():
        cs.write_csv(output / (name + ".csv"), rows)
    sensitivity = source_sensitivity(data)
    cs.write_json(output / "SOURCE_ONLY_SENSITIVITY.json", sensitivity)
    cs.write_csv(output / "source_only_sensitivity_comparisons.csv", sensitivity["contrasts"])
    cs.write_csv(output / "source_only_FR_empirical_intervals.csv", sensitivity["group_FR_intervals_assumption_dependent"])
    print(json.dumps({"output": str(output), "summary": summary,
                      "overall_Holm_rejections": sum(r.get("holm_below_0p05") is True for r in comparisons)}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=HERE / "FROZEN_STATISTICAL_INPUTS.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    run(args.inputs, args.output, args.plan_only)


if __name__ == "__main__":
    main()
