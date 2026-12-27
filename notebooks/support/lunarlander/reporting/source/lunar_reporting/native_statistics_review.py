"""Recompute RLMutation statistics from exact saved training-pair summaries.

No campaign module is imported. The equations reproduce native_statistics.py
218--260 (SHA256 3d8ea26c8ee893c74f430e18f2a0abb903fd4a4dfc1d6470df759b4564728823).
Multiplicity reproduces the declared complete-unit family in analysis.py
264--284 (SHA256 b976e2507cbad26abc984f4ea20e1e990183b1990758ede34ae2500cbec59013).
Recomputed arithmetic does not verify the saved underlying episode returns,
independence of training branches, full-training fidelity or independent truth.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import product
import json
import math

import numpy as np
from scipy.stats import f, ncf, norm


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False)


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _pvalue(value):
    return _finite(value) and 0 <= value <= 1


def _key(wrapper):
    row = wrapper["record"]
    return (wrapper["unit_id"], wrapper["framework"],
            _canonical(row.get("operator")), _canonical(row.get("point")))


def recompute_rlmutation_distribution(original, mutant, *, alpha=0.05,
                                      effect_threshold=0.5, power_threshold=0.8):
    """Reproduce the evaluated equations, preserving source-power semantics."""
    x, y = np.asarray(original, float), np.asarray(mutant, float)
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("One scalar held-out mean per training branch is required")
    if min(len(x), len(y)) < 2 or not np.isfinite(x).all() or not np.isfinite(y).all():
        return {"native_killed": None, "status": "insufficient_independent_training_instances"}
    n, m = len(x), len(y)
    variance = ((n-1)*x.var(ddof=1)+(m-1)*y.var(ddof=1))/(n+m-2)
    difference = float(x.mean()-y.mean())
    if variance <= 0:
        return {"native_killed": False if difference == 0 else None,
                "status": "zero_within_population_variance", "mean_difference": difference,
                "p_value": 1.0 if difference == 0 else None,
                "cohen_d": 0.0 if difference == 0 else None}
    d = abs(difference)/np.sqrt(variance)
    p = float(2*norm.sf(abs(difference)/np.sqrt(variance*(1/n+1/m))))
    critical = float(f.isf(alpha, 1, n+m-2))
    corrected = float(1-ncf.cdf(critical, 1, n+m-2, d*d*n*m/(n+m)))
    artifact = float(1-ncf.cdf(critical, 1, n+m-2, d*d*(n+m)))
    native = None if artifact < power_threshold else bool(p < alpha and d >= effect_threshold)
    ratios = y/x if x.shape == y.shape and np.all(x > 0) else None
    return {"status": "computed" if native is not None else "inconclusive_source_power_rule",
            "native_killed": native, "p_value": p, "cohen_d": float(d),
            "mean_difference": difference, "source_artifact_power": artifact,
            "corrected_two_group_power": corrected,
            "source_ratio_kill_fraction": float(np.mean(ratios < 0.9)) if ratios is not None else None,
            "source_ratio_killed": bool(np.mean(ratios < 0.9) >= 0.8) if ratios is not None else None,
            "ratio_undefined_reason": None if ratios is not None else "Original mean returns are not all positive or groups are unmatched",
            "score_unit": "one held-out mean return per independently trained continuation branch"}


def recompute_exact_paired_mean(original, mutant):
    x, y = np.asarray(original, float), np.asarray(mutant, float)
    if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape or not 1 <= len(x) <= 20 or not np.isfinite(x-y).all():
        raise ValueError("Exact sign-flip requires 1..20 finite matched branch means")
    difference = x-y
    observed = abs(float(difference.mean()))
    return sum(abs(float(np.dot(signs, difference)/len(difference))) >= observed-1e-12
               for signs in product([-1, 1], repeat=len(difference))) / (2**len(difference))


def holm_adjust(pvalues):
    if not all(_pvalue(p) for p in pvalues):
        raise ValueError("Holm adjustment requires finite p-values in [0,1]")
    order = sorted(range(len(pvalues)), key=lambda i: (pvalues[i], i))
    adjusted, previous = [None]*len(pvalues), 0.0
    for rank, index in enumerate(order):
        previous = max(previous, (len(pvalues)-rank)*pvalues[index])
        adjusted[index] = min(1.0, previous)
    return adjusted


def _agrees(saved, value, *, rtol, atol):
    if type(value) in (int, float):
        return _finite(saved) and math.isclose(float(saved), float(value), rel_tol=rtol, abs_tol=atol)
    if value is None or type(value) is bool:
        return saved is value
    return type(saved) is type(value) and saved == value


def _completion(coverage):
    by_unit, issues = {}, []
    for row in coverage:
        uid = row.get("unit_id")
        flags = [row[k] for k in ("complete", "head_complete") if k in row]
        complete = any(flag is True for flag in flags)
        if uid in by_unit and by_unit[uid] != complete:
            issues.append({"kind": "conflicting_unit_completion", "unit_id": uid})
            complete = False
        by_unit[uid] = complete
    return by_unit, issues


def review_native_statistics(summary_records, coverage=(), *, episode_means=None,
                             required_training_pairs=10, rtol=1e-9, atol=1e-12):
    """Verify native population arithmetic and declared unit-wise Holm families.

    Input records are exact current-summary wrappers, with nested ``record``.
    Optional episode cross-checks use ``episode_means[unit_id][record_id]`` with
    finite original_mean_return/mutant_mean_return and
    ``episode_identities_verified=True``. They must be derived upstream from
    actual current episodes; this function never infers them from saved means.
    """
    records, coverage = list(summary_records), list(coverage)
    _canonical([records, coverage, episode_means])
    if type(required_training_pairs) is not int or not 2 <= required_training_pairs <= 20:
        raise ValueError("Expected 2..20 required independent training pairs")
    pairs, populations = defaultdict(list), defaultdict(list)
    for wrapper in records:
        if wrapper.get("framework") != "RLMutation":
            continue
        if not isinstance(wrapper.get("record"), dict) or not wrapper.get("unit_id"):
            raise ValueError("RLMutation wrapper lacks exact nested record or unit ID")
        category = wrapper.get("record_category")
        if category == "native_decisions":
            pairs[_key(wrapper)].append(wrapper)
        elif category == "population_decisions":
            populations[_key(wrapper)].append(wrapper)
    completed, issues = _completion(coverage)
    results, invalid_units = [], set()
    for key, pair_rows in pairs.items():
        if key not in populations:
            invalid_units.add(key[0])
            issues.append({"kind": "pair_group_without_declared_population", "unit_id": key[0],
                           "operator_json": key[2], "point_json": key[3]})
    for key, pop_wrappers in sorted(populations.items(), key=lambda item: _canonical(item[0])):
        wrapper = pop_wrappers[0]
        pop = wrapper["record"]
        entry = {k: wrapper.get(k) for k in ("framework", "unit_id", "condition", "tester_rep")}
        entry.update({"population_verdict_id": pop.get("population_verdict_id"),
                      "operator": pop.get("operator"), "point": pop.get("point"),
                      "procedure_status": pop.get("status"), "required_pairs": pop.get("required_pairs"),
                      "declared_independent_pairs": pop.get("independent_pairs"),
                      "saved_native": pop.get("native"),
                      "saved_paired_signflip_p_value": pop.get("paired_signflip_p_value"),
                      "saved_native_alarm": pop.get("native_alarm"),
                      "input_pair_record_count": len(pairs[key]), "exact_membership_verified": False,
                      "unique_original_training_ids": None, "unique_mutant_training_ids": None,
                      "raw_episode_mean_crosscheck": "not_supplied",
                      "training_pair_mean_checks": [], "numeric_checks": [],
                      "recomputed_native": None, "recomputed_paired_signflip_p_value": None,
                      "arithmetic_verified": False, "independent_training_verified": False,
                      "native_validity_certified": False, "issues": []})
        variants = {_canonical(w["record"]) for w in pop_wrappers}
        if len(pop_wrappers) != 1:
            entry["issues"].append("duplicate_or_conflicting_population_records")
        unique = {}
        for pair_wrapper in pairs[key]:
            pair = pair_wrapper["record"]
            ids = (pair.get("original_training_id"), pair.get("mutant_training_id"))
            if not all(type(v) is str and v for v in ids):
                entry["issues"].append("missing_training_identity")
                continue
            if ids in unique:
                entry["issues"].append("conflicting_training_pair" if _canonical(unique[ids]) != _canonical(pair) else "duplicate_training_pair")
            else:
                unique[ids] = pair
        originals = {a for a, _ in unique}
        mutants = {b for _, b in unique}
        entry["unique_training_pairs"] = len(unique)
        entry["unique_original_training_ids"] = len(originals)
        entry["unique_mutant_training_ids"] = len(mutants)
        if len(originals) != len(unique) or len(mutants) != len(unique) or originals & mutants:
            entry["issues"].append("training_population_not_one_to_one_distinct_original_mutant_branches")
        declared = pop.get("training_pairs")
        declared_ids = ([(r.get("original_training_id"), r.get("mutant_training_id")) for r in declared]
                        if isinstance(declared, list) and all(isinstance(r, dict) for r in declared) else None)
        entry["exact_membership_verified"] = (
            declared_ids is not None and Counter(declared_ids) == Counter(unique.keys())
            and type(pop.get("independent_pairs")) is int
            and pop["independent_pairs"] == len(unique)
            and pop.get("required_pairs") == required_training_pairs)
        if not entry["exact_membership_verified"]:
            entry["issues"].append("declared_training_pair_membership_or_required_count_mismatch")
        if pop.get("status") == "population_pending" or len(unique) < required_training_pairs:
            entry["verification_status"] = "population_pending_no_final_statistic"
            results.append(entry)
            continue
        if len(unique) != required_training_pairs:
            entry["issues"].append("unexpected_training_population_size")
        x, y = [], []
        for ids, pair in unique.items():
            left, right = pair.get("original_mean_return"), pair.get("mutant_mean_return")
            if not _finite(left) or not _finite(right):
                entry["issues"].append("missing_or_nonfinite_saved_training_branch_mean")
                continue
            x.append(left); y.append(right)
            check = {"original_training_id": ids[0], "mutant_training_id": ids[1],
                     "record_id": pair.get("record_id"), "saved_original_mean_return": left,
                     "saved_mutant_mean_return": right, "raw_episode_mean_verified": None}
            if episode_means is not None:
                measured = (episode_means.get(key[0]) or {}).get(pair.get("record_id"))
                if not isinstance(measured, dict) or measured.get("episode_identities_verified") is not True:
                    check["episode_crosscheck_status"] = "unavailable_identity_verified_episode_means"
                else:
                    agree = all(_agrees(measured.get(field), pair[field], rtol=rtol, atol=atol)
                                for field in ("original_mean_return", "mutant_mean_return"))
                    check["raw_episode_mean_verified"] = agree
                    check["episode_crosscheck_status"] = "verified" if agree else "mismatch"
                    if not agree:
                        entry["issues"].append("saved_training_branch_mean_differs_from_current_episode_mean")
            entry["training_pair_mean_checks"].append(check)
        if episode_means is not None:
            statuses = [r["raw_episode_mean_verified"] for r in entry["training_pair_mean_checks"]]
            entry["raw_episode_mean_crosscheck"] = (
                "verified" if len(statuses) == required_training_pairs and all(v is True for v in statuses)
                else "mismatch" if any(v is False for v in statuses) else "incomplete")
        if entry["issues"]:
            entry["verification_status"] = "blocked_identity_or_mean_evidence"
            invalid_units.add(key[0]); results.append(entry)
            continue
        native = recompute_rlmutation_distribution(x, y)
        signflip = recompute_exact_paired_mean(x, y)
        saved_native = pop.get("native") if isinstance(pop.get("native"), dict) else {}
        for field, value in native.items():
            if field == "score_unit":
                continue
            match = field in saved_native and _agrees(saved_native.get(field), value, rtol=rtol, atol=atol)
            entry["numeric_checks"].append({"field": "native." + field,
                "saved": saved_native.get(field), "recomputed": value,
                "saved_field_present": field in saved_native, "agrees": match})
        entry["numeric_checks"].append({"field": "paired_signflip_p_value",
            "saved": pop.get("paired_signflip_p_value"), "recomputed": signflip,
            "saved_field_present": "paired_signflip_p_value" in pop,
            "agrees": _agrees(pop.get("paired_signflip_p_value"), signflip, rtol=rtol, atol=atol)})
        entry["numeric_checks"].append({"field": "native_alarm",
            "saved": pop.get("native_alarm"), "recomputed": native.get("native_killed"),
            "saved_field_present": "native_alarm" in pop,
            "agrees": "native_alarm" in pop and pop["native_alarm"] is native.get("native_killed")})
        entry["recomputed_native"] = native
        entry["recomputed_paired_signflip_p_value"] = signflip
        entry["arithmetic_verified"] = all(c["agrees"] for c in entry["numeric_checks"])
        entry["verification_status"] = "saved_summary_arithmetic_verified" if entry["arithmetic_verified"] else "saved_summary_arithmetic_mismatch"
        if not entry["arithmetic_verified"]:
            entry["issues"].append("saved_native_statistics_do_not_match_recomputation")
            invalid_units.add(key[0])
        results.append(entry)
    multiplicity = []
    by_unit = defaultdict(list)
    for row in results:
        by_unit[row["unit_id"]].append(row)
        issues.extend({"kind": issue, "unit_id": row["unit_id"],
                       "population_verdict_id": row["population_verdict_id"]} for issue in row["issues"])
    for uid, family in sorted(by_unit.items()):
        complete = completed.get(uid) is True and all(r["procedure_status"] != "population_pending" for r in family)
        verified = uid not in invalid_units and all(r["arithmetic_verified"] for r in family)
        for test in ("source_Gaussian_GLM", "paired_training_block_signflip"):
            raw = [(r["recomputed_native"] or {}).get("p_value") if test == "source_Gaussian_GLM"
                   else r["recomputed_paired_signflip_p_value"] for r in family]
            adjusted = holm_adjust([p if _pvalue(p) else 1.0 for p in raw]) if complete and verified else [None]*len(raw)
            for row, p, adj in zip(family, raw, adjusted):
                valid = complete and verified and _pvalue(p)
                multiplicity.append({"framework": "RLMutation", "unit_id": uid,
                    "condition": row["condition"], "tester_rep": row["tester_rep"],
                    "population_verdict_id": row["population_verdict_id"], "operator": row["operator"], "point": row["point"],
                    "test": test, "family": uid + "/" + test + "/all_declared_operators_and_environment_points",
                    "family_size": len(family), "unit_family_complete": complete,
                    "family_arithmetic_verified": verified, "p_raw": p,
                    "p_holm": adj if valid else None, "holm_reject_0_05": bool(adj <= .05) if valid else None,
                    "source_native_alarm": row["saved_native_alarm"],
                    "source_native_status": (row["saved_native"] or {}).get("status"),
                    "status": "computed" if valid else "incomplete_family_unverified_or_undefined_test",
                    "family_coverage_basis": "Current unit completion and all supplied declared population groups; no cross-tester pooling.",
                    "interpretation": "Native source-power verdict is retained separately. A Holm result does not override an inconclusive native gate or establish independent truth."})
    return {"schema": "muzero_lunarlander_native_statistics_recomputation_v1",
            "verification_rows": results, "multiplicity": multiplicity, "issues": issues,
            "numeric_tolerance": {"relative": rtol, "absolute": atol},
            "required_training_pairs": required_training_pairs,
            "saved_population_count": len(results),
            "arithmetic_verified_populations": sum(r["arithmetic_verified"] for r in results),
            "raw_episode_returns_verified_by_this_module": False,
            "independent_training_verified": False, "native_validity_certified": False,
            "scope": "Recomputed saved branch-mean statistics and complete declared unit-family multiplicity; no model, policy or experiment execution."}
