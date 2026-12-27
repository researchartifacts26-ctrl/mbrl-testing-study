"""Portable saved-record native recomputation; no experimental code or Drive writes.

Public API:
    result = recompute(native_closure_dict, guidance_morph_closure_dict,
                       verify_source_tables=True, check_power=False)

Inputs are the two files produced by prepare_portable_native_inputs.py. The extra
raw-normalized guidance records are necessary: this program does not treat rendered
tables as underlying observations. Standard-library-only by default. Optional SciPy
power verification checks the saved noncentral-F calculations; it is not a new test.

This is NOT a replay of all original ZIP receipts/rollouts. It checks frozen-record
commitments, recomputes native decisions and aggregates, and compares them with
the original saved results. Keep the full archive audit and its provenance alongside.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path


class NativeRecomputeError(ValueError):
    pass


def require(value, message):
    if not value:
        raise NativeRecomputeError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _at(value, path):
    for part in path.lstrip("/").split("/"):
        if not part:
            continue
        part = part.replace("~1", "/").replace("~0", "~")
        value = value[int(part)] if isinstance(value, list) else value[part]
    return value


def verify_commitment(value, record):
    require(record["sha256"] == digest(value), "Frozen omitted-field digest mismatch: " + record["path"])
    require(len(value) == record["length"], "Frozen omitted-field length mismatch: " + record["path"])


def equivalent(left, right, path=""):
    """Small roundoff tolerance only; bool is not interchangeable with 0/1."""
    if isinstance(left, bool) or isinstance(right, bool):
        require(type(left) is type(right) and left == right, "Boolean mismatch: " + path)
    elif isinstance(left, (int, float)) and isinstance(right, (int, float)):
        require(math.isfinite(left) and math.isfinite(right), "Nonfinite value: " + path)
        require(math.isclose(left, right, rel_tol=1e-11, abs_tol=1e-14), "Numeric mismatch: " + path)
    elif isinstance(left, dict) and isinstance(right, dict):
        require(set(left) == set(right), "Mapping keys mismatch: " + path)
        for key in left:
            equivalent(left[key], right[key], path + "/" + key)
    elif isinstance(left, list) and isinstance(right, list):
        require(len(left) == len(right), "List length mismatch: " + path)
        for i, (a, b) in enumerate(zip(left, right)):
            equivalent(a, b, path + "/" + str(i))
    else:
        require(type(left) is type(right) and left == right, "Value mismatch: " + path)


def fisher_two_sided(table):
    """Exact 2x2 Fisher, probability-ordering two-sided rule, integer arithmetic."""
    require(len(table) == 2 and all(len(row) == 2 for row in table), "Fisher requires 2x2 table")
    require(all(type(v) is int and v >= 0 for row in table for v in row), "Fisher counts must be nonnegative integers")
    a, b = table[0]
    c, d = table[1]
    n1, n2, success = a + b, c + d, a + c
    total = n1 + n2
    if total == 0:
        return 1.0
    denominator = math.comb(total, success)
    observed = math.comb(n1, a) * math.comb(n2, success - a)
    numerator = sum(math.comb(n1, x) * math.comb(n2, success - x)
                    for x in range(max(0, success - n2), min(n1, success) + 1)
                    if math.comb(n1, x) * math.comb(n2, success - x) <= observed)
    return min(1.0, numerator / denominator)


def exact_mcnemar(new_failure, repaired):
    require(type(new_failure) is int and type(repaired) is int and min(new_failure, repaired) >= 0,
            "McNemar discordance counts must be nonnegative integers")
    n = new_failure + repaired
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(new_failure, repaired) + 1)) / (2 ** n))


def muprl_pair(original, mutant):
    require(len(original) == len(mutant) > 0 and all(type(v) is bool for v in original + mutant),
            "Native pair requires aligned nonempty Boolean failure arrays")
    n = len(original)
    fo, fm = sum(original), sum(mutant)
    table = [[n - fo, fo], [n - fm, fm]]
    p_fisher = fisher_two_sided(table)
    new = sum(not o and m for o, m in zip(original, mutant))
    repaired = sum(o and not m for o, m in zip(original, mutant))
    p_paired = exact_mcnemar(new, repaired)
    weaker = fo > fm
    successes = n - fo
    return {"n": n, "original_failures": fo, "mutant_failures": fm,
            "fisher_p_value": p_fisher, "native_killed": p_fisher < .05 and not weaker,
            "original_weaker": weaker, "paired_mcnemar_p_value": p_paired,
            "paired_killed_diagnostic": p_paired < .05 and not weaker,
            "mutant_failure_given_original_success": new / successes if successes else None,
            "original_success_denominator": successes,
            "triviality_undefined_reason": None if successes else "original_never_succeeded",
            "contingency": table, "discordant_new_failure": new, "discordant_repaired": repaired}


def muprl_calibration(pairs):
    require(len(pairs) == 10, "Ten native training pairs required")
    valid = [p for p in pairs if not p["original_weaker"]]
    require(valid, "All originals weaker; scalar calibration is undefined")
    fractions = [p["mutant_failure_given_original_success"] for p in pairs]
    all_known = all(v is not None for v in fractions)
    rate = sum(p["native_killed"] for p in valid) / len(valid)
    triviality = sum(fractions) / len(fractions) if all_known else None
    return {"status": "complete" if all_known else "inconclusive_triviality",
            "observed_pairs": 10, "eligible_pairs": len(valid),
            "weaker_original_pairs_excluded": 10 - len(valid),
            "kill_rate": rate, "killable": rate >= .5, "likely_equivalent": rate < .5,
            "kill_rate_threshold": .5, "triviality_threshold": .9,
            "triviality_fraction": triviality,
            "trivial": triviality > .9 if triviality is not None else None,
            "triviality_reason": None if all_known else "original_success_denominator_missing_in_some_pairs"}


def verify_rl_test(test, *, check_power=False):
    """Arithmetic crosscheck from saved z/d; not a refit without raw block scores."""
    require(test["status"] == "complete", "Only complete native GLM records supported")
    n, m = test["n_original"], test["n_mutant"]
    require(type(n) is int and type(m) is int and min(n, m) >= 2, "Invalid native sample sizes")
    z, d, saved_p = test["source_gaussian_glm_statistic"], test["cohen_d"], test["p_value"]
    require(all(math.isfinite(v) for v in (z, d, saved_p)) and d >= 0 and 0 <= saved_p <= 1, "Invalid native GLM values")
    require(math.isclose(abs(z) * math.sqrt(1/n + 1/m), d, rel_tol=1e-11, abs_tol=1e-13), "Saved GLM z/effect inconsistency")
    p_from_z = math.erfc(abs(z) / math.sqrt(2))
    if saved_p == 0:
        # scipy.stats.norm.sf can underflow before math.erfc's subnormal tail does.
        require(p_from_z < 1e-300, "Saved zero p is not compatible with tail underflow")
        p_check = "source_zero_compatible_with_numerical_underflow"
    else:
        require(math.isclose(saved_p, p_from_z, rel_tol=2e-10, abs_tol=1e-320), "Native Gaussian p-value mismatch")
        p_check = "matched_erfc_gaussian_two_sided_tail"
    require(test["native_killed"] is (saved_p < .05 and d >= .5), "Native GLM/effect decision mismatch")
    require(test["direction"] == ("mutant_lower" if test["mean_mutant"] < test["mean_original"] else "mutant_higher_or_equal"), "Saved direction mismatch")
    power_status = "not_recomputed_scipy_optional"
    if check_power:
        try:
            from scipy import stats
        except ImportError as error:
            raise NativeRecomputeError("SciPy is required when check_power=True") from error
        critical = stats.f.isf(.05, 1, n + m - 2)
        for field, effect in (("source_power_d_as_f", d), ("corrected_two_group_power_d_over_2", d/2)):
            nc = (n + m) * effect * effect
            value = float(stats.f.sf(critical, 1, n + m - 2) if nc == 0 else stats.ncf.sf(critical, 1, n + m - 2, nc))
            require(math.isclose(value, test[field], rel_tol=1e-10, abs_tol=1e-12), "Native power arithmetic mismatch: " + field)
        power_status = "both_source_and_corrected_conventions_recomputed"
    require(test["source_power_eligible"] is (test["source_power_d_as_f"] >= .8), "Native source-power eligibility mismatch")
    expected_filtered = test["native_killed"] if test["source_power_eligible"] else None
    require(test["native_killed_after_source_power_filter"] is expected_filtered, "Filtered native decision mismatch")
    paired = test["paired_exact_signflip_p_value"]
    require(isinstance(paired, (int, float)) and 0 <= paired <= 1, "Invalid saved paired diagnostic")
    require(math.isclose(paired * (2 ** n), round(paired * (2 ** n)), abs_tol=1e-10), "Saved paired diagnostic is outside exact sign grid")
    return {"native_p_value_saved": saved_p, "gaussian_p_from_saved_z": p_from_z,
            "p_arithmetic_check": p_check, "power_check": power_status,
            "paired_diagnostic": "retained_not_refit_per_block_score_vectors_not_inputs_here"}


def _state(tests):
    kills = sum(t["native_killed"] is True for t in tests)
    if any(t["native_killed"] is None for t in tests):
        return "unresolved_native_statistics"
    return ("not_killed_in_any_tested_environment" if kills == 0 else
            "killed_in_every_tested_environment" if kills == len(tests) else
            "nontrivial_partial_killing_eligible_for_HOM_selection")


def regenerate_native(native, *, check_power=False):
    rl = native["full_native_decisions"]["RLMutation"]
    mu = native["full_native_decisions"]["μPRL"]
    require(len(rl["first_order_tests"]) == 10 and rl["training_blocks"] == 10,
            "Expected ten first-order configurations across ten training blocks")
    require(len(rl["boundary_search_evidence"]) == 28, "Expected 28 saved boundary-search tests")
    rl_receipt = next(r for r in native["original_terminal_receipts"] if r["framework"] == "RLMutation")
    commitment_count = 0
    for bound in rl_receipt["native_decision_to_terminal_field_checks"]:
        verify_commitment(_at(rl, bound["path"]), bound)
        commitment_count += 1
    tests, summaries, arithmetic = [], [], []
    require(len(rl["boundary_environments"]) == 9, "Expected saved nine-environment profile")
    computed_nontrivial = []
    for config, rows in rl["first_order_tests"].items():
        require(len(rows) == 9, "Missing RLMutation environment")
        require({r["environment_index"] for r in rows} == set(range(9)), "Duplicate/missing native environment")
        for r in rows:
            require(r["environment"] == rl["boundary_environments"][r["environment_index"]], "Environment mapping mismatch")
            arithmetic.append({"configuration": config, "environment_index": r["environment_index"],
                               **verify_rl_test(r, check_power=check_power)})
            tests.append({"framework": "RLMutation", "source": "C", "configuration": config, **r})
        state = _state(rows)
        if state == "nontrivial_partial_killing_eligible_for_HOM_selection":
            computed_nontrivial.append(config)
        summaries.append({"framework": "RLMutation", "source": "C", "configuration": config,
                          "operator": config.split("_")[0], "training_blocks": rl["training_blocks"],
                          "native_environments": len(rows),
                          "native_killed_environments": sum(r["native_killed"] is True for r in rows),
                          "native_not_killed_environments": sum(r["native_killed"] is False for r in rows),
                          "undefined_verdict_environments": sum(r["native_killed"] is None for r in rows),
                          "native_state": state, "selected_for_HOM_parent_set": config in computed_nontrivial,
                          "minimum_native_p_value": min(r["p_value"] for r in rows),
                          "maximum_native_p_value": max(r["p_value"] for r in rows),
                          "minimum_absolute_cohen_d": min(r["cohen_d"] for r in rows),
                          "maximum_absolute_cohen_d": max(r["cohen_d"] for r in rows),
                          "source_power_filter_eligible_environments": sum(r["source_power_eligible"] is True for r in rows),
                          "paired_signflip_min_p": min(r["paired_exact_signflip_p_value"] for r in rows),
                          "paired_signflip_max_p": max(r["paired_exact_signflip_p_value"] for r in rows),
                          "native_details_recovered": True})
    require(sorted(computed_nontrivial) == sorted(rl["nontrivial_first_order_configurations"]), "HOM-parent eligibility mismatch")
    require(not computed_nontrivial and not rl["higher_order_results"] and not rl["pending_higher_order_configurations"],
            "This frozen snapshot expects a resolved empty HOM set")
    for search in rl["boundary_search_evidence"]:
        verify_rl_test(search["source_test"], check_power=check_power)
    pair_rows, computed_pairs = [], defaultdict(list)
    require(len(mu["calibration"]) == 10, "Expected ten presampled μPRL configurations")
    blocks = native["muprl_block_evidence"]
    require(len(blocks) == 10 and {b["training_block"] for b in blocks} == set(range(1, 11)),
            "Missing or duplicate μPRL training block")
    for block in blocks:
        receipt = next(r for r in native["original_terminal_receipts"] if r["framework"] == "μPRL"
                       and r["stage"] == "native_block" and r["training_block"] == block["training_block"])
        for bound in receipt["block_note_to_terminal_field_checks"]:
            verify_commitment(_at(block, bound["path"]), bound)
            commitment_count += 1
        require(len(block["original_failures"]) == 25 and len(block["mutants"]) == 10, "Wrong μPRL block profile")
        require({m["configuration"] for m in block["mutants"]} == set(mu["calibration"]),
                "Missing or duplicate μPRL configuration within block")
        require(block["population_verdict_id"] == mu["population_verdict_id"], "μPRL population identity mismatch")
        for mutant in block["mutants"]:
            saved = mutant["pair_result"]
            calculated = muprl_pair(block["original_failures"], mutant["failures"])
            equivalent(calculated, saved, "/μPRL/" + mutant["configuration"] + "/" + str(block["training_block"]))
            computed_pairs[mutant["configuration"]].append(calculated)
            # Preserve exact archived numbers after independently checking them.
            pair_rows.append({"framework": "μPRL", "configuration": mutant["configuration"],
                              "operator": mutant["operator"], "training_block": block["training_block"],
                              "training_seed": block["training_seed"], "original_training_id": block["original_training_id"],
                              "mutant_training_id": mutant["training_instance_id"],
                              "original_mutant_pair_id": mutant["original_mutant_pair_id"],
                              "training_prefix_verified_saved": mutant["training_prefix_verified"],
                              "training_episode_counts": mutant["training_episode_counts"],
                              "population_calibration_eligible": not calculated["original_weaker"], **saved})
    calibration, selectable = [], []
    for config, saved in mu["calibration"].items():
        pairs = computed_pairs[config]
        calculated = muprl_calibration(pairs)
        equivalent(calculated, saved, "/μPRL/calibration/" + config)
        if calculated["killable"] and calculated["trivial"] is False:
            selectable.append(config)
        valid = [r for r in pairs if not r["original_weaker"]]
        kills = sum(r["native_killed"] for r in valid)
        calibration.append({"framework": "μPRL", "configuration": config, "operator": config.split("_")[0],
                            **saved, "killed_pairs_numerator": kills, "not_killed_eligible_pairs": len(valid) - kills,
                            "selected_for_generator_comparison": config in selectable,
                            "classification": "not_killable_at_prespecified_population_threshold",
                            "equivalence_interpretation": "native likely_equivalent label is not proof of statistical equivalence"})
    require(not selectable and mu["selected_configurations"] == [], "Unexpected eligible μPRL mutant")
    require(mu["mutation_score_weak"] is None and mu["mutation_score_strong"] is None
            and mu["sensitivity"] is None, "Undefined scores must stay null")
    operators = {}
    for wrapper in native["raw_operator_eligibility_notes"]:
        record = wrapper["record"]
        require(record["kind"] == "operator_eligibility", "Invalid raw eligibility note")
        for op, statement in record["operators"].items():
            key = (record["framework"], op)
            require(key not in operators or operators[key] == statement, "Contradictory operator eligibility")
            operators[key] = statement
    tables = {"rlmutation_first_order_tests": tests, "rlmutation_first_order_summary": summaries,
              "rlmutation_boundary_environments": [{"environment_index": i, **v} for i, v in enumerate(rl["boundary_environments"])],
              "rlmutation_boundary_search": [{"search_order": i, "values": r["values"], **r["source_test"]}
                                             for i, r in enumerate(rl["boundary_search_evidence"])],
              "muprl_training_pair_tests": pair_rows, "muprl_configuration_calibration": calibration,
              "operator_eligibility": [{"framework": fw, "operator": op, "eligibility_statement": text}
                                       for (fw, op), text in sorted(operators.items())]}
    return tables, arithmetic, commitment_count


def _condition_summary(rows, keys):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["condition"]].append(row)
    result = []
    for condition, group in sorted(grouped.items()):
        r = {"condition": condition, "runs": len(group)}
        for key in keys:
            values = [x[key] for x in group]
            r.update({key + "_min": min(values), key + "_max": max(values),
                      key + "_total": sum(values), key + "_mean": sum(values)/len(values)})
        result.append(r)
    return result


def regenerate_guidance(guidance):
    require("raw_normalized_evidence" in guidance, "Portable raw-normalized evidence is required; rendered tables are not inputs")
    runs = guidance["raw_normalized_evidence"]["runs"]
    require(len(runs) == 100 and len({r["store_id"] for r in runs}) == 100,
            "Missing or duplicate normalized run")
    gmbt, updates, morph, relations, assets = [], [], [], [], {}
    for run in runs:
        require(digest({k: v for k, v in run.items() if k != "normalized_record_digest"}) == run["normalized_record_digest"],
                "Normalized source record digest mismatch")
        common = {k: run[k] for k in ("store_id", "source", "condition", "tester_rep")}
        terminal = run["original_terminal_method_summary"]
        summary = terminal["summary"]
        require(terminal["record_type"] == "method_summary" and terminal["status"] == "complete", "Incomplete raw terminal")
        require(run["terminal_binding"]["store_id"] == run["store_id"]
                and run["terminal_binding"]["terminal_projection_matches_full_original"] is True,
                "Frozen terminal binding missing")
        if run["framework"] == "GMBT":
            require(summary["variant"] == "GMBT_corrected_discrete_novelty_score_function", "Unexpected GMBT variant")
            require(run["episode_columns"] == ["scope_index", "role", "generator_variant", "nonzero_novelty_updates"], "Unknown episode schema")
            require(all(len(row) == len(run["episode_columns"]) for row in run["episode_rows"]), "Malformed episode row")
            episodes = [dict(zip(run["episode_columns"], row)) for row in run["episode_rows"]]
            require(len(episodes) == 500 and {r["scope_index"] for r in episodes} == set(range(500)), "GMBT evaluation order is incomplete")
            notes = [w["record"] for w in run["optimizer_notes"] if "novelty_gradient_norm" in w["record"]]
            norms = [n["novelty_gradient_norm"] for n in notes]
            require(norms and all(type(n) in (int, float) and math.isfinite(n) and n >= 0 for n in norms),
                    "Invalid novelty gradient norm")
            require(norms == summary["novelty_gradient_norms"] and len(norms) == summary["joint_updates"], "Joint update mismatch")
            require(sum(n > 0 for n in norms) == summary["nonzero_novelty_updates"], "Nonzero update mismatch")
            generated = [r for r in episodes if r["generator_variant"] == "DDPM_score_function_terminal_novelty_v1"]
            guided = sum(r["nonzero_novelty_updates"] > 0 for r in generated)
            require(guided == summary["guided_executions"], "Generated guidance exposure mismatch")
            gmbt.append({**common, "variant": summary["variant"], "evaluation_episodes": len(episodes),
                         "generated_episodes": len(generated), "normal_episodes": len(episodes) - len(generated),
                         "joint_updates": len(norms), "nonzero_novelty_updates": sum(n > 0 for n in norms),
                         "generated_after_nonzero_guidance": guided, "zero_novelty_updates": sum(n == 0 for n in norms),
                         "min_novelty_gradient_norm": min(norms), "max_novelty_gradient_norm": max(norms),
                         "unfinished_cycle_normal": summary["unfinished_cycle"]["normal"],
                         "unfinished_cycle_generated": summary["unfinished_cycle"]["generated"],
                         "native_guidance_telemetry_verified": True,
                         "benefit_relative_to_unguided_ablation_established": False})
            updates.extend({**common, "update_order": i, **{k: v for k, v in note.items() if k not in ("record_type", "note_id")}}
                           for i, note in enumerate(notes))
        elif run["framework"] == "MDPMorph":
            require(len(run["threshold_asset_notes"]) == 1, "Multiple MDPMorph assets per run")
            asset = run["threshold_asset_notes"][0]["record"]
            threshold_id = digest(asset["thresholds"])
            assets.setdefault(threshold_id, {"asset": asset, "runs": 0})["runs"] += 1
            require(run["decision_columns"] == ["claim", "metric", "verdict", "threshold", "direction"], "Unknown MR schema")
            require(all(len(row) == len(run["decision_columns"]) for row in run["decision_rows"]), "Malformed MR row")
            decisions = [dict(zip(run["decision_columns"], row)) for row in run["decision_rows"]]
            alarms, denominators = Counter(), Counter()
            for r in decisions:
                mr = r["claim"].removeprefix("MDPMorph_")
                threshold = asset["thresholds"][mr]
                require(type(r["metric"]) in (int, float) and math.isfinite(r["metric"]), "Invalid MR metric")
                require(r["direction"] in ("lower", "upper"), "Invalid MR direction")
                require(r["threshold"] == threshold["threshold"] and r["direction"] == threshold["direction"], "MR threshold mismatch")
                alarm = r["metric"] <= r["threshold"] if r["direction"] == "lower" else r["metric"] >= r["threshold"]
                require(r["verdict"] == ("violated" if alarm else "pass"), "Native MR verdict mismatch")
                alarms[mr] += int(alarm)
                denominators[mr] += 1
            require(dict(alarms) == summary["relation_alarms"], "MR run aggregate mismatch")
            require(len(denominators) == len(asset["thresholds"]) == 9 and
                    set(denominators) == set(asset["thresholds"]), "Missing native relation")
            require(set(denominators.values()) == {summary["metamorphic_input_groups"]} == {100}, "MR denominator mismatch")
            morph.append({**common, "variant": summary["variant"], "threshold_asset_digest": threshold_id,
                          "metamorphic_input_groups": 100, "relation_decisions": len(decisions),
                          "relation_alarms": dict(alarms), "native_deterministic_theorem_applicable": False,
                          "heldout_details_projected_omitted": True})
            relations.extend({**common, "relation": mr, "groups": denominators[mr],
                              "violated": alarms[mr], "pass": denominators[mr] - alarms[mr],
                              "threshold_asset_digest": threshold_id,
                              "threshold": asset["thresholds"][mr]["threshold"],
                              "direction": asset["thresholds"][mr]["direction"]} for mr in sorted(alarms))
        else:
            raise NativeRecomputeError("Unknown normalized framework")
    require(len(gmbt) == 50 and len(morph) == 50, "Expected fifty runs per framework")
    threshold_rows = [{"threshold_asset_digest": key, "observed_runs": value["runs"], "relation": mr, **row}
                      for key, value in assets.items() for mr, row in value["asset"]["thresholds"].items()]
    return {"gmbt_guidance_runs": gmbt,
            "gmbt_guidance_condition_summary": _condition_summary(gmbt, ["joint_updates", "nonzero_novelty_updates", "generated_after_nonzero_guidance"]),
            "gmbt_joint_optimizer_updates": updates, "mdpmorph_numeric_thresholds": threshold_rows,
            "mdpmorph_run_summary": morph, "mdpmorph_relation_run_results": relations}


def recompute(native, guidance, *, verify_source_tables=True, check_power=False):
    native_tables, arithmetic, bindings = regenerate_native(native, check_power=check_power)
    guidance_tables = regenerate_guidance(guidance)
    if verify_source_tables:
        for key, value in native_tables.items():
            equivalent(value, native["tables"][key], "/native_tables/" + key)
        for key, value in guidance_tables.items():
            equivalent(value, guidance["tables"][key], "/guidance_tables/" + key)
    return {"version": "pets_native_portable_recomputation_v1", "all_checks_passed": True,
            "full_source_archive_audit_reperformed": False,
            "new_experiments_started": False, "new_hypothesis_family_introduced": False,
            "original_native_results_replaced": False,
            "native_fisher_and_mcnemar_pair_tests_recomputed": len(native_tables["muprl_training_pair_tests"]),
            "native_glm_arithmetic_checks_from_saved_z": len(arithmetic),
            "native_boundary_search_arithmetic_checks": len(native_tables["rlmutation_boundary_search"]),
            "native_omission_hash_bindings_verified": bindings,
            "native_power_arithmetic_recomputed": check_power,
            "source_native_test_tables_crosschecked": verify_source_tables,
            "native_original_per_block_glm_scores_supplied_to_this_module": False,
            "native_glm_score_vector_refit_performed": False,
            "gmbt_runs_recomputed_from_normalized_events": len(guidance_tables["gmbt_guidance_runs"]),
            "mdpmorph_decisions_recomputed_from_normalized_metrics": sum(r["groups"] for r in guidance_tables["mdpmorph_relation_run_results"]),
            "tables": {**native_tables, **guidance_tables}, "glm_arithmetic_checks": arithmetic,
            "scope": [
                "Frozen input byte hashes must be pinned by the notebook/package manifest.",
                "Original omitted-list commitments are checked where retained; normalized-run digests detect changed frozen observations.",
                "Recompute source pair tests and native decisions; retain the original numeric fields after agreement, not new native decisions.",
                "GLM checks here use saved z and effects; a separate score-vector stage may refit means, variances and paired sign-flips where original per-block vectors are available.",
                "The original archive integrity audit is separate and must not be replaced by this portable calculation.",
                "MDPMorph held-out validation outcome details remain separate optional enrichment; no FPR is inferred from calibration fitting zeros."
            ]}


def _json_pairs(pairs):
    out = {}
    for k, v in pairs:
        require(k not in out, "Duplicate JSON key")
        out[k] = v
    return out


def parse_json(raw):
    return json.loads(raw, object_pairs_hook=_json_pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(NativeRecomputeError("Nonfinite JSON literal")))


def _write_result(output, result):
    require(not output.exists(), "Output must be a new directory; no overwrite")
    output.mkdir(parents=True)
    with (output / "NATIVE_RECOMPUTATION.json").open("xb") as f:
        f.write(canonical(result) + b"\n")
    for name, rows in result["tables"].items():
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with (output / (name + ".csv")).open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in row.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--guidance", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-power", action="store_true")
    args = parser.parse_args()
    result = recompute(parse_json(args.native.read_bytes()), parse_json(args.guidance.read_bytes()), check_power=args.check_power)
    _write_result(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("tables", "glm_arithmetic_checks", "scope")}, indent=2))
