"""Deterministic, saved-data-only PETS fixed-source independent-run statistics.

Only this script's new output directory is written. No original experiment module
is imported, no environment runs, and no collection lock is inspected or changed.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path
import platform
import sys
import zipfile

import numpy as np

VERSION = "pets_publication_independent_source_stratified_stats_v1"
HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
DEFAULT_ANALYSIS = WORKSPACE / "pets_harmonized_v1/reference_pets/ANALYSIS.json"
DEFAULT_COMPARISON = WORKSPACE / "pets_harmonized_v1/deliverables/report/PRIOR_EXPLORATORY_COMPARISON.json"
DEFAULT_CODE = WORKSPACE / "pets_t4_recovery/v3/recovered_gpu_v3/c_dependencies/PETS_RLMutation_C_Continuation/frozen_core/PETS_Pendulum_Complete/pets_revision"
DEFAULT_METADATA = HERE.parent / "recovered_sources/PETS_Pendulum_Evidence_Audit_v1_2_20261201T144702Z.zip"
ANALYSIS_SHA = "eeb2da8cdafc5f786f44a7cca6c7118c94b5a60754016948077391ed0dcafa00"
COMPARISON_SHA = "fa5662bb2bbe3b1e456b0a72bf3dd6ff20f72c2784ba411613db45016d81c199"
CAMPAIGN_MANIFEST_SHA = "af8e44c0e1884c55ee655f795a908ca9572c7fedc4fb0570f41cdcdea34a1599"
SOURCE_ID = "31dfafdf8f6ce79f6adce9ce49d54d63d9b90607ec333664d1b9c0268d2c4f83"
CONFIG_ID = "ed0625b39bc06c051cd9356ecdcf23105eaa34aeaa38657b8719c5cdb8d2c82b"
FRAMEWORKS = ("CureFuzz", "FS", "GMBT", "Indago", "MDPFuzz", "MDPMorph", "QD-Testing")
CONDITIONS = ("clean", "sham", "cem_low_elites", "dyn_delta_0p9", "member_lock_0")
SOURCES = ("A", "B")
BOOTSTRAPS = 10000
ALPHA = Fraction(1, 20)


def require(value, message):
    if not value:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_json(path):
    raw = Path(path).read_bytes()
    return json.loads(raw), sha(raw)


def write_json(path, value):
    with Path(path).open("xb") as stream:
        stream.write(canonical(value) + b"\n")


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, sort_keys=True)
                             if isinstance(v, (dict, list, tuple)) else v
                             for k, v in row.items()})


def exact_fraction(row):
    n, failures = row["primary_eligible_episodes"], row["failures"]
    require(type(n) is int and n > 0 and type(failures) is int and 0 <= failures <= n,
            "Invalid common-episode count")
    value = Fraction(failures, n)
    require(float(value) == row["common_failure_rate"], "Stored FR/count mismatch")
    return value


def rng_for(label):
    seed_hex = sha(canonical([VERSION, label]))[:32]
    return np.random.default_rng(int(seed_hex, 16)), seed_hex


def common_integer_rates(left, right):
    all_values = [x for source in SOURCES for x in left[source] + right[source]]
    denominator = math.lcm(*(x.denominator for x in all_values))
    integers = {source: ([int(x * denominator) for x in left[source]],
                         [int(x * denominator) for x in right[source]])
                for source in SOURCES}
    require(denominator * len(all_values) < np.iinfo(np.int64).max // 4,
            "Exact integer-rate denominator exceeds supported range")
    return integers, denominator


def exact_stratified_label_test(left, right):
    """Equal allocation per source, no pairing, all label allocations and ties."""
    integers, denominator = common_integer_rates(left, right)
    sums, total_sum, left_sum, left_n, counts = [], 0, 0, 0, []
    for source in SOURCES:
        x, y = integers[source]
        require(len(x) == len(y) and len(x) > 0, "Unbalanced source allocation")
        pooled = x + y
        values = np.asarray([sum(pooled[i] for i in c)
                             for c in itertools.combinations(range(len(pooled)), len(x))], dtype=np.int64)
        sums.append(values)
        total_sum += sum(pooled)
        left_sum += sum(x)
        left_n += len(x)
        counts.append(len(values))
    require(len(sums) == 2, "This verified design has exactly two source strata")
    permuted = 2 * np.add.outer(sums[0], sums[1]) - total_sum
    observed = 2 * left_sum - total_sum
    extreme = int(np.count_nonzero(np.abs(permuted) >= abs(observed)))
    assignments = math.prod(counts)
    p = Fraction(extreme, assignments)
    return {"exact_two_sided_p": float(p), "p_exact_numerator": p.numerator,
            "p_exact_denominator": p.denominator,
            "extreme_assignments": extreme, "assignments_evaluated": assignments,
            "assignments_per_source": dict(zip(SOURCES, counts)),
            "statistic_scaled_integer": observed, "statistic_denominator": left_n * denominator,
            "mean_FR_difference_left_minus_right": float(Fraction(observed, left_n * denominator)),
            "mean_difference_percentage_points": float(Fraction(100 * observed, left_n * denominator)),
            "tie_rule": "absolute_integer_statistic_greater_than_or_equal"}


def cliffs_delta(x, y):
    return float(np.sign(np.asarray(x)[:, None] - np.asarray(y)[None, :]).mean())


def interval(samples, observed, label):
    samples = np.asarray(samples, dtype=float)
    lo, hi = np.quantile(samples, (0.025, 0.975), method="linear")
    degenerate = bool(np.all(samples == samples[0]))
    return {label: float(observed), label + "_ci95_low": None if degenerate else float(lo),
            label + "_ci95_high": None if degenerate else float(hi),
            label + "_empirical_bootstrap_low": float(lo),
            label + "_empirical_bootstrap_high": float(hi),
            label + "_ci_status": "WITHHELD_DEGENERATE_EMPIRICAL_DISTRIBUTION" if degenerate else "POINTWISE_EXPLORATORY_PERCENTILE",
            label + "_bootstrap_distribution_degenerate": degenerate}


def bootstrap_group(values, label, resamples=BOOTSTRAPS):
    rng, seed = rng_for(label)
    draws = []
    observed = []
    for source in SOURCES:
        x = np.asarray([float(v) for v in values[source]], dtype=float)
        require(len(x) == 5, "Expected five observations per source")
        draws.append(x[rng.integers(len(x), size=(resamples, len(x)))].mean(axis=1))
        observed.extend(x.tolist())
    dist = 100 * np.mean(draws, axis=0)
    return {**interval(dist, 100 * np.mean(observed), "mean_FR_percent"),
            "sd_FR_percentage_points": float(100 * np.std(observed, ddof=1)),
            "minimum_run_FR_percent": float(100 * min(observed)),
            "maximum_run_FR_percent": float(100 * max(observed)),
            "bootstrap_seed_hex": seed, "bootstrap_resamples": resamples}


def bootstrap_contrast(left, right, label, resamples=BOOTSTRAPS):
    rng, seed = rng_for(label)
    integers, denominator = common_integer_rates(left, right)
    xparts, yparts, xd, yd, within, within_draws = [], [], [], [], [], []
    for source in SOURCES:
        x, y = (np.asarray(v, dtype=np.int64) for v in integers[source])
        require(len(x) == len(y) == 5, "Expected five observations per source/framework")
        xs = x[rng.integers(len(x), size=(resamples, len(x)))]
        ys = y[rng.integers(len(y), size=(resamples, len(y)))]
        xparts.append(x); yparts.append(y); xd.append(xs); yd.append(ys)
        within.append(cliffs_delta(x, y))
        within_draws.append(np.sign(xs[:, :, None] - ys[:, None, :]).mean(axis=(1, 2)))
    x, y = np.concatenate(xparts), np.concatenate(yparts)
    xs, ys = np.concatenate(xd, axis=1), np.concatenate(yd, axis=1)
    differences = 100 * (xs.mean(axis=1) - ys.mean(axis=1)) / denominator
    pooled_delta = np.sign(xs[:, :, None] - ys[:, None, :]).mean(axis=(1, 2))
    observed_difference = 100 * (float(x.mean()) - float(y.mean())) / denominator
    return {**interval(differences, observed_difference, "mean_difference_percentage_points"),
            **interval(pooled_delta, cliffs_delta(x, y), "cliffs_delta_balanced_mixture"),
            **interval(np.mean(within_draws, axis=0), np.mean(within), "cliffs_delta_source_standardized"),
            "bootstrap_seed_hex": seed, "bootstrap_resamples": resamples,
            "left_degenerate_within_each_source": all(len(set(left[s])) == 1 for s in SOURCES),
            "right_degenerate_within_each_source": all(len(set(right[s])) == 1 for s in SOURCES)}


def holm_adjust(rows):
    """Held slots count toward family size but have no observed/adjusted p."""
    entries = [(Fraction(row["p_exact_numerator"], row["p_exact_denominator"])
                if row["status"] == "COMPUTED_POSTHOC_SOURCE_STRATIFIED" else Fraction(1), i)
               for i, row in enumerate(rows)]
    running = Fraction(0)
    for rank, (value, index) in enumerate(sorted(entries)):
        running = min(Fraction(1), max(running, (len(rows) - rank) * value))
        row = rows[index]
        if row["status"] == "COMPUTED_POSTHOC_SOURCE_STRATIFIED":
            row.update(holm_adjusted_p=float(running), holm_adjusted_exact_numerator=running.numerator,
                       holm_adjusted_exact_denominator=running.denominator,
                       holm_below_0p05=bool(running <= ALPHA))


def source_design_audit(analysis, code):
    hashes = analysis["source_definition_evidence"]["file_sha256"]
    for name, expected in hashes.items():
        require(sha((code / name).read_bytes()) == expected, "Original source hash changed: " + name)
    checks = {
        "context.py": ['self.seed=seed_from(study_config.seed,framework,condition,rep,identity.get("stage"))',
                       'self.rng=np.random.default_rng(self.seed)'],
        "statistics.py": ['def compare_independent(', 'permutation_type="independent"',
                          'Rep numbers alone do not create matched blocks.', 'genuine_matching_verified'],
        "analysis.py": ['inference=compare_independent(', 'Equal repetition numbers do not establish pairing.'],
        "methods_fuzz.py": ['Shared deterministic fit, independent tester sampling streams.'],
        "methods_guided.py": ['_seed([ctx.identity, "qd_environment"])', '_seed([ctx.identity, "qd_controller"])'],
    }
    locations = []
    for name, needles in checks.items():
        lines = (code / name).read_text(encoding="utf-8").splitlines()
        for needle in needles:
            found = [i + 1 for i, line in enumerate(lines) if needle in line]
            require(len(found) == 1, f"Source-design witness absent/ambiguous: {needle}")
            locations.append({"file": name, "line": found[0], "source_text": needle,
                              "file_sha256": hashes[name]})
    return {"source_id": SOURCE_ID, "verified_code_file_count": len(hashes),
            "source_module_imported_or_executed": False, "design_witnesses": locations,
            "seed_recipe": "SHA256_canonical([study_seed,framework,condition,rep,stage])[:16] modulo (2**32-1)",
            "effective_root_seed_readback_verified": False,
            "runtime_monkeypatch_absence_certified": False,
            "within_source_runtime_hardware_homogeneity_certified": False,
            "rep_number_pairing_supported": False,
            "independent_tester_stream_design_supported": True}


def manifest_binding(metadata_path):
    member = "evidence/" + CAMPAIGN_MANIFEST_SHA + ".json"
    with zipfile.ZipFile(metadata_path) as archive:
        require(archive.namelist().count(member) == 1, "Missing/duplicate original campaign manifest")
        raw = archive.read(member)
    require(sha(raw) == CAMPAIGN_MANIFEST_SHA, "Original campaign manifest changed")
    manifest = json.loads(raw)
    cfg = manifest["scientific_config"]
    require(sha(canonical(cfg)) == CONFIG_ID == manifest["scientific_config_id"],
            "Original scientific configuration digest mismatch")
    require(manifest["source_id"] == SOURCE_ID, "Original manifest source identity differs")
    require(type(cfg["seed"]) is int, "Original seed not integer")
    return {"archive_member": member, "manifest_sha256": CAMPAIGN_MANIFEST_SHA,
            "scientific_config_id": CONFIG_ID, "root_seed": cfg["seed"],
            "controller_backend": cfg["controller_backend"],
            "method_settings_override_names": sorted(cfg["method_settings"]),
            "device_and_thread_fields_excluded_from_scientific_id_by_source": True,
            "scope": "Hash-bound saved campaign configuration, not per-session runtime attestation"}


def derive(analysis_path, comparison_path, code, output, metadata_path=DEFAULT_METADATA):
    analysis, analysis_hash = read_json(analysis_path)
    comparison, comparison_hash = read_json(comparison_path)
    require(analysis_hash == ANALYSIS_SHA, "Publication input does not match frozen snapshot")
    require(comparison_hash == COMPARISON_SHA, "Archived comparison input changed")
    design = source_design_audit(analysis, code)
    frozen_binding = manifest_binding(metadata_path)
    design.update(effective_root_seed_readback_verified=True, frozen_manifest_binding=frozen_binding)
    all_runs = analysis["tables"]["run_metrics"]
    runs = [r for r in all_runs if r.get("comparison_candidate") is True]
    old_runs = {r["store_id"]: r for r in comparison["tables"]["run_metrics"]
                if r.get("comparison_candidate") is True}
    require(len(runs) == len(old_runs) == 350, "Candidate set changed")
    require(len({r["store_id"] for r in runs}) == 350, "Duplicate store")
    groups = defaultdict(lambda: defaultdict(list))
    for row in runs:
        require(row["store_id"] in old_runs, "Candidate differs from archived family")
        for field in ("framework", "condition", "tester_rep", "source", "failures", "primary_eligible_episodes"):
            require(row[field] == old_runs[row["store_id"]][field], "Frozen run identity/outcome mismatch")
        require(row["source_id"] == SOURCE_ID and row["scientific_config_id"] == CONFIG_ID,
                "Run source/configuration identity differs")
        require(row["execution_variant"] == "original_AB" and row["stage"] == "testing",
                "Foreign execution variant/unit")
        require(row["source"] in SOURCES, "Unplanned source")
        groups[(row["condition"], row["framework"])][row["source"]].append(row)
    require(set(groups) == set(itertools.product(CONDITIONS, FRAMEWORKS)), "Common-method matrix differs")
    condition_bindings = []
    for condition in CONDITIONS:
        rs = [r for r in runs if r["condition"] == condition]
        binding = {key: sorted({r[key] for r in rs}) for key in
                   ("study_id", "source_id", "scientific_config_id", "controller_id", "model_id", "subject_id", "oracle_id", "taxonomy_id")}
        require(all(len(value) == 1 for value in binding.values()), "Condition contains unstratified subject identities")
        condition_bindings.append({"condition": condition, **{k: v[0] for k, v in binding.items()}})
    values, group_rows, run_rows = {}, [], []
    context_seeds = []
    for (condition, method), source_rows in sorted(groups.items()):
        require(set(source_rows) == set(SOURCES), "Missing source stratum")
        values[(condition, method)] = {}
        for source in SOURCES:
            rows = sorted(source_rows[source], key=lambda r: r["tester_rep"])
            expected = list(range(1, 6)) if source == "A" else list(range(6, 11))
            require([r["tester_rep"] for r in rows] == expected, "Source/repetition allocation differs")
            values[(condition, method)][source] = [exact_fraction(r) for r in rows]
            for row in rows:
                seed_parts = [frozen_binding["root_seed"], method, condition, row["tester_rep"], "testing"]
                context_seed = int(sha(canonical(seed_parts))[:16], 16) % (2**32 - 1)
                context_seeds.append(context_seed)
                run_rows.append({**{k: row[k] for k in ("store_id", "source", "framework", "condition", "tester_rep",
                                                        "primary_eligible_episodes", "failures", "common_failure_rate",
                                                        "source_id", "scientific_config_id", "controller_id", "model_id")},
                                 "source_derived_context_seed": context_seed,
                                 "seed_status": "DERIVED_FROM_HASH_BOUND_SOURCE_AND_FROZEN_CONFIG_NOT_RNG_TRACE_READBACK"})
        stats = bootstrap_group(values[(condition, method)], ["group", condition, method])
        group_rows.append({"condition": condition, "framework": method, "n_independent_tester_runs": 10,
                           "n_source_A": 5, "n_source_B": 5, **stats,
                           "estimand": "equal_A_B_weighted_fixed_controller_conditional_mean_FR"})
    require(len(set(context_seeds)) == 350, "Hash-derived context seed collision")
    design.update(candidate_context_seed_count=350, distinct_candidate_context_seeds=350,
                  seed_collision_observed=False, complete_saved_rng_trace_readback_verified=False)
    archived = comparison["tables"]["paired_FR_comparisons"]
    require(len(archived) == 342, "Original planned family changed")
    require(len({r["contrast_id"] for r in archived}) == 342, "Duplicate planned contrast")
    pair_rows, supersession = [], []
    for old in archived:
        condition, left, right = old["condition"], old["left_framework"], old["right_framework"]
        labels = {k: old[k] for k in ("contrast_id", "condition", "left_framework", "right_framework",
                                      "left_variant", "right_variant")}
        row = {**labels, "status": "HELD", "exact_two_sided_p": None, "holm_adjusted_p": None,
               "holm_below_0p05": None, "holm_family_size_including_held": 342,
               "held_slots_in_adjustment_only": 237, "paired": False,
               "test": "independent_run_labels_permuted_within_A_B_source_strata",
               "hold_reasons": old.get("hold_reasons", []),
               "source_strata": ["A", "B"], "source_weights": [0.5, 0.5],
               "direction_note": old["direction_note"], "post_hoc": True}
        eligible = ((condition, left) in values and (condition, right) in values
                    and old["left_variant"] == old["right_variant"] == "original_AB")
        require(eligible == (old.get("exact_signflip_two_sided_p") is not None),
                "Eligibility would change original planned contrast set")
        if eligible:
            lv, rv = values[(condition, left)], values[(condition, right)]
            exact = exact_stratified_label_test(lv, rv)
            bootstrap = bootstrap_contrast(lv, rv, ["pair", old["contrast_id"]])
            require(math.isclose(exact["mean_difference_percentage_points"], bootstrap["mean_difference_percentage_points"],
                                 abs_tol=1e-12), "Bootstrap/exact point estimate mismatch")
            row.update(status="COMPUTED_POSTHOC_SOURCE_STRATIFIED", n_left=10, n_right=10,
                       n_per_source_per_framework=5, hold_reasons=[])
            row.update({**bootstrap, **exact})
        pair_rows.append(row)
        supersession.append({**labels, "previous_status": old["status"],
                             "previous_paired_signflip_p": old.get("exact_signflip_two_sided_p"),
                             "previous_paired_Holm_p": old.get("holm_adjusted_p"),
                             "current_status": row["status"],
                             "reason": "Equal rep labels did not establish matched blocks; original source specifies independent tester streams" if eligible else "Original methodological hold retained",
                             "previous_result_retained_in_immutable_input": True})
    require(sum(r["status"] != "HELD" for r in pair_rows) == 105, "Computed contrast count changed")
    holm_adjust(pair_rows)
    summary = []
    for condition in CONDITIONS:
        rows = [r for r in pair_rows if r["condition"] == condition]
        computed = [r for r in rows if r["status"] != "HELD"]
        summary.append({"condition": condition, "planned_family_slots_in_condition": len(rows),
                        "computed_pairs": len(computed), "held_pairs": len(rows) - len(computed),
                        "global_Holm_family_size": 342,
                        "Holm_rejections_at_0p05": sum(r["holm_below_0p05"] for r in computed),
                        "all_candidate_observed_FR_equal_one": all(r["failures"] == r["primary_eligible_episodes"]
                                                                  for r in runs if r["condition"] == condition)})
    result = {"version": VERSION, "protocol_status": "POSTHOC_DESIGN_CORRECTION_SOURCE_STRATIFIED",
              "experimental_execution_enabled": False, "source_files_modified": False,
              "source_audit": design, "condition_bindings": condition_bindings,
              "inputs": {"publication_analysis_sha256": analysis_hash, "archived_comparison_sha256": comparison_hash,
                         "contract_sha256": sha((HERE / "STATISTICAL_CONTRACT.md").read_bytes()),
                         "script_sha256": sha(Path(__file__).read_bytes())},
              "runtime": {"python": platform.python_version(), "numpy": np.__version__},
              "statistical_unit": "complete_tester_run_conditional_on_fixed_subject_and_shared_assets",
              "strata": {"A": {"reps": [1, 2, 3, 4, 5], "weight": 0.5},
                         "B": {"reps": [6, 7, 8, 9, 10], "weight": 0.5}},
              "bootstrap": {"resamples": BOOTSTRAPS, "method": "stratified_independent_runs_percentile",
                            "confidence_level": 0.95, "simultaneous_intervals": False,
                            "degenerate_intervals_withheld": True, "degenerate_empirical_bounds_retained": True},
              "null": "identical_conditional_run_FR_distributions_within_each_source_stratum",
              "exchangeability": "assumed_within_source_under_null_supported_by_source_design_not_empirically_proved",
              "rep_number_pairing": False, "all_planned_family_slots": 342,
              "computed_contrasts": 105, "held_contrasts": 237,
              "exact_assignments_per_computed_contrast": 63504,
              "min_attainable_nonzero_two_sided_p": float(Fraction(2, 63504)),
              "min_first_step_Holm_p": float(Fraction(342 * 2, 63504)),
              "native_p_values_entered_into_common_family": False,
              "all_publication_claims_finalized": False,
              "limitations": ["Post-hoc analysis; no claim of preregistration",
                              "Five runs per framework/source; conditional small-sample bootstrap",
                              "No inference across independently trained agents",
                              "Complete within-source runtime/hardware histories unavailable in compact snapshot",
                              "No causal superiority, native detector-accuracy or equivalence claim from common FR",
                              "Actual saved counts499/500 retained; no denominator replacement",
                              "237 unavailable contrasts retain null observed p-values; placeholders are adjustment-only"],
              "tables": {"condition_summary": summary, "group_FR_intervals": group_rows,
                         "source_stratified_FR_comparisons": pair_rows,
                         "supersession_audit": supersession, "independent_run_inputs": run_rows}}
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "STATISTICS.json", result)
    for name, rows in result["tables"].items():
        write_csv(output / (name + ".csv"), rows)
    write_json(output / "SOURCE_DESIGN_AUDIT.json", design)
    print(json.dumps({"output": str(output), "candidate_runs": len(runs),
                      "computed": 105, "held": 237, "global_family": 342,
                      "condition_summary": summary}, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, default=DEFAULT_ANALYSIS)
    parser.add_argument("--comparison", type=Path, default=DEFAULT_COMPARISON)
    parser.add_argument("--code", type=Path, default=DEFAULT_CODE)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output", type=Path, required=True,
                        help="New directory only; existing outputs are never overwritten")
    args = parser.parse_args()
    derive(args.analysis, args.comparison, args.code, args.output, args.metadata)


if __name__ == "__main__":
    main()
