"""Portable publication-closure regression tests; saved data only.

Payload use prefers ../inputs/INPUT_MANIFEST.json and verifies every input byte.
The explicit workspace fallback exists only for development before packaging.
No large original archive, experimental import, GPU or source-data write is used.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import unittest


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent.parent
# The packaged code directory contains all these modules. In development their
# explicit sibling directories are used; no directory search or dynamic execution.
for folder in (HERE, HERE.parent / "native", HERE.parent / "evidence", HERE.parent / "stats"):
    if folder.is_dir() and str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from replicate import load_inputs, semantic_checks, strict_json, validate_native_refits
from recompute_native_tables import (NativeRecomputeError, recompute as recompute_native,
                                     exact_mcnemar, fisher_two_sided, verify_rl_test)
from recompute_evidence_tables import recompute as recompute_evidence
from closure_tables import build, fixed_panel_recompute


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


@lru_cache(maxsize=1)
def inputs():
    requested = os.environ.get("PETS_CLOSURE_INPUT_DIR")
    payload_inputs = Path(requested) if requested else HERE.parent / "inputs"
    if requested or (payload_inputs / "INPUT_MANIFEST.json").is_file():
        result, _ = load_inputs(payload_inputs)
        return result
    root = WORKSPACE
    old = root / "pets_harmonized_v1/deliverables/report"
    paths = {
        "ORIGINAL_ANALYSIS.json": root / "pets_harmonized_v1/reference_pets/ANALYSIS.json",
        "ORIGINAL_EXPLORATORY_COMPARISON.json": old / "PRIOR_EXPLORATORY_COMPARISON.json",
        "PREFIX_EVIDENCE.json": old / "PREFIX_EVIDENCE.json",
        "SOURCE_DEFINITION_SETTINGS.json": old / "SOURCE_DEFINITION_SETTINGS.json",
        "REFERENCE_REPORTING_CONTRACT.json": old / "REFERENCE_REPORTING_CONTRACT.json",
        "SOURCE_PROVENANCE.json": old / "SOURCE_PROVENANCE.json",
        "EVIDENCE_CLOSURE.json": root / "pets_closure_v1/evidence/results_v2/evidence_closure.json",
        "NATIVE_CLOSURE.json": root / "pets_closure_v1/native/portable_inputs_v1/native_closure.json",
        "GUIDANCE_MORPH_CLOSURE.json": root / "pets_closure_v1/native/portable_inputs_v1/guidance_morph_closure.json",
        "FROZEN_STATISTICAL_INPUTS.json": root / "pets_closure_v1/stats/FROZEN_STATISTICAL_INPUTS.json",
        "EXPECTED_HARDWARE_STATISTICS.json": root / "pets_closure_v1/stats/results_hardware_v1/HARDWARE_OVERLAP_STATISTICS.json",
        "INDEPENDENT_FIXED_PANEL.json": root / "pets_closure_v1/fixed_panel/independent_fixed_panel.json",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Neither a pinned payload nor the development inputs are available: " + ", ".join(missing))
    return {key: strict_json(path.read_bytes()) for key, path in paths.items()}


def build_frozen(data):
    return build(data["ORIGINAL_ANALYSIS.json"], data["ORIGINAL_EXPLORATORY_COMPARISON.json"],
                 data["PREFIX_EVIDENCE.json"], data["SOURCE_DEFINITION_SETTINGS.json"],
                 data["EVIDENCE_CLOSURE.json"], data["NATIVE_CLOSURE.json"],
                 data["GUIDANCE_MORPH_CLOSURE.json"], data["EXPECTED_HARDWARE_STATISTICS.json"],
                 data["INDEPENDENT_FIXED_PANEL.json"])


class ClosureSnapshotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = inputs()

    def test_snapshot_semantic_checks(self):
        proof = semantic_checks(self.data)
        self.assertEqual(proof["common_runs"], 350)
        self.assertEqual(proof["common_episodes"], 174962)
        self.assertEqual(proof["failures"], 100719)
        self.assertTrue(proof["prefix_denominators_reconciled"])

    def test_common_candidate_status_change_rejected(self):
        changed = dict(self.data)
        analysis = deepcopy(self.data["ORIGINAL_ANALYSIS.json"])
        next(r for r in analysis["tables"]["run_metrics"] if r["comparison_candidate"])["comparison_candidate"] = False
        changed["ORIGINAL_ANALYSIS.json"] = analysis
        with self.assertRaisesRegex(ValueError, "cohort"):
            semantic_checks(changed)

    def test_frozen_statistics_identity_change_rejected(self):
        changed = dict(self.data)
        statistical = deepcopy(self.data["FROZEN_STATISTICAL_INPUTS.json"])
        statistical["candidate_runs"][0]["source"] = "not_the_saved_source"
        changed["FROZEN_STATISTICAL_INPUTS.json"] = statistical
        with self.assertRaisesRegex(ValueError, "identity"):
            semantic_checks(changed)

    def test_prefix_count_change_rejected(self):
        changed = dict(self.data)
        prefix = deepcopy(self.data["PREFIX_EVIDENCE.json"])
        prefix["first_failure_physical_rows"][0]["failures"] += 1
        changed["PREFIX_EVIDENCE.json"] = prefix
        with self.assertRaisesRegex(ValueError, "Prefix outcome"):
            semantic_checks(changed)

    def test_first_failure_is_charged_count_not_zero_based_position(self):
        rows = self.data["PREFIX_EVIDENCE.json"]["first_failure_physical_rows"]
        self.assertEqual(len(rows), 350)
        self.assertTrue(all(r["event_observed"] is True for r in rows))
        for row in rows:
            self.assertEqual(row["first_failure_charged_evaluation_count"],
                             row["first_failure_scope_index_zero_based"] + 1)
            self.assertIsNone(row["exact_TTF_seconds"])

    def test_prefix_coverage_preserves_499_vs_500(self):
        rows = self.data["PREFIX_EVIDENCE.json"]["run_prefix_rows"]
        for budget, n in ((50, 350), (100, 350), (250, 350), (300, 350), (500, 312)):
            selected = [r for r in rows if r["prefix_budget"] == budget]
            self.assertEqual(len(selected), 350)
            self.assertEqual(sum(r["prefix_attained"] for r in selected), n)
        runs = [r for r in self.data["ORIGINAL_ANALYSIS.json"]["tables"]["run_metrics"] if r["comparison_candidate"]]
        self.assertEqual(Counter(r["primary_eligible_episodes"] for r in runs), {500: 312, 499: 38})

    def test_upstream_readonly_claims_are_scoped(self):
        evidence = self.data["EVIDENCE_CLOSURE.json"]
        self.assertIs(evidence["input_files_modified"], False)
        self.assertIs(evidence["locks_modified"], False)
        self.assertIs(evidence["new_experiments_started"], False)
        self.assertIs(evidence["verification"]["raw_trace_arrays_reverified"], False)
        self.assertIs(self.data["NATIVE_CLOSURE.json"]["new_experiments_started"], False)
        self.assertIs(self.data["GUIDANCE_MORPH_CLOSURE.json"]["new_experiments_started"], False)


class NativeAndEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = inputs()

    def test_native_recalculation_not_rendered_table_copy(self):
        result = recompute_native(self.data["NATIVE_CLOSURE.json"], self.data["GUIDANCE_MORPH_CLOSURE.json"])
        self.assertTrue(result["all_checks_passed"])
        self.assertEqual(result["native_fisher_and_mcnemar_pair_tests_recomputed"], 100)
        self.assertEqual(result["native_glm_arithmetic_checks_from_saved_z"], 90)
        self.assertEqual(result["native_boundary_search_arithmetic_checks"], 28)
        self.assertEqual(result["mdpmorph_decisions_recomputed_from_normalized_metrics"], 45000)
        self.assertEqual(result["gmbt_runs_recomputed_from_normalized_events"], 50)
        self.assertFalse(result["full_source_archive_audit_reperformed"])
        self.assertFalse(result["original_native_results_replaced"])
        self.assertEqual(sum(r["native_killed"] for r in result["tables"]["rlmutation_first_order_tests"]), 72)
        self.assertEqual(sum(r["native_killed"] for r in result["tables"]["muprl_training_pair_tests"]), 1)

    def test_native_omission_hash_tamper_rejected(self):
        native = deepcopy(self.data["NATIVE_CLOSURE.json"])
        first = next(iter(native["full_native_decisions"]["RLMutation"]["first_order_tests"].values()))[0]
        first["native_killed"] = not first["native_killed"]
        with self.assertRaisesRegex(NativeRecomputeError, "digest mismatch"):
            recompute_native(native, self.data["GUIDANCE_MORPH_CLOSURE.json"])

    def test_no_selected_muprl_population_is_undefined_not_zero(self):
        native = self.data["NATIVE_CLOSURE.json"]["full_native_decisions"]["μPRL"]
        self.assertEqual(native["selected_configurations"], [])
        for field in ("mutation_score_weak", "mutation_score_strong", "sensitivity"):
            self.assertIsNone(native[field])

    def test_fixed_panel_sixty_cases_not_detection_matrix(self):
        data = self.data["INDEPENDENT_FIXED_PANEL.json"]
        rows = fixed_panel_recompute(data)
        self.assertEqual(len(data["case_rows"]), 60)
        self.assertEqual(len(rows), 5)
        self.assertTrue(all(r["fixed_cases"] == 12 and r["recorded_draw_match"] == 12 for r in rows))
        cem = next(r for r in rows if r["condition"] == "cem_low_elites")
        self.assertEqual(cem["new_failures"], 11)
        self.assertEqual(cem["inherited_failures"], 1)
        self.assertFalse(data["apfd_closure"]["catalogue_is_common_framework_detection_matrix"])
        self.assertEqual(data["apfd_closure"]["status"], "CLOSED_NOT_ESTIMABLE_BY_DESIGN")

    def test_fixed_panel_oracle_tamper_rejected(self):
        panel = deepcopy(self.data["INDEPENDENT_FIXED_PANEL.json"])
        panel["case_rows"][0]["fault_failure"] = not panel["case_rows"][0]["fault_failure"]
        with self.assertRaisesRegex(ValueError, "oracle disagreement"):
            fixed_panel_recompute(panel)

    def test_counterfactual_attribution_and_clock_coverage(self):
        data = self.data["EVIDENCE_CLOSURE.json"]
        recomputed = recompute_evidence(data)
        self.assertEqual(len(data["counterfactual_cases"]), 4228)
        groups = recomputed["counterfactual_by_condition"]
        self.assertEqual(sum(r["matched_cases"] for r in groups), 4228)
        self.assertEqual(sum(r["unresolved_cases"] for r in groups), 0)
        expected = {"cem_low_elites": (940, 460), "dyn_delta_0p9": (0, 384), "member_lock_0": (22, 393)}
        for row in groups:
            self.assertEqual((row["induced_failure"], row["inherited_failure"]), expected[row["condition"]])
            self.assertEqual(sum(row[k] for k in ("induced_failure", "inherited_failure", "fault_pass_clean_fail", "both_pass")), row["matched_cases"])
        clocks = recomputed["timing_coverage_by_framework"]
        self.assertEqual(sum(r["runs"] for r in clocks), 350)
        self.assertEqual(sum(r["closed_recorded_active_clocks"] for r in clocks), 332)
        self.assertEqual(sum(r["first_failure_active_clocks_without_prior_tail"] for r in clocks), 349)
        self.assertEqual(sum(r["mixed_hardware_runs"] for r in clocks), 11)
        self.assertTrue(all(r["end_to_end_cost_available"] is False for r in clocks))
        self.assertEqual(sum(r["saved_session_receipts"] for r in recomputed["hardware_profiles"]), 1027)

    def test_counterfactual_false_matching_claim_rejected(self):
        data = deepcopy(self.data["EVIDENCE_CLOSURE.json"])
        data["counterfactual_cases"][0]["request_replay_verified"] = False
        with self.assertRaises(ValueError):
            recompute_evidence(data)


class PlainNativeFormulaTests(unittest.TestCase):
    def test_native_refit_mismatch_blocks_publication(self):
        result = {"summary": dict(first_order_tests_refit=80, tests_matching_saved=80,
                   tests_with_mismatch=0, native_kill_matches=80, first_order_refits_held=10,
                   boundary_search_refits_held=28, boundary_search_tests_refit=0)}
        self.assertTrue(validate_native_refits(result))
        for key, value in (("tests_matching_saved", 79), ("tests_with_mismatch", 1),
                           ("native_kill_matches", 79), ("first_order_tests_refit", 79)):
            changed = deepcopy(result)
            changed["summary"][key] = value
            with self.assertRaisesRegex(ValueError, "disagree"):
                validate_native_refits(changed)
        changed = deepcopy(result)
        changed["summary"]["boundary_search_refits_held"] = 27
        with self.assertRaisesRegex(ValueError, "scope changed"):
            validate_native_refits(changed)

    def test_exact_native_pair_formulas(self):
        self.assertAlmostEqual(fisher_two_sided([[17, 8], [9, 16]]), .04647993597471809, places=14)
        self.assertEqual(exact_mcnemar(8, 0), .0078125)

    def test_gaussian_native_rule_synthetic_and_tamper(self):
        z = -math.sqrt(5)
        row = {"status": "complete", "n_original": 10, "n_mutant": 10,
               "source_gaussian_glm_statistic": z, "cohen_d": 1.0,
               "p_value": math.erfc(abs(z) / math.sqrt(2)), "native_killed": True,
               "mean_original": 0.0, "mean_mutant": -1.0, "direction": "mutant_lower",
               "source_power_d_as_f": .9, "corrected_two_group_power_d_over_2": .6,
               "source_power_eligible": True, "native_killed_after_source_power_filter": True,
               "paired_exact_signflip_p_value": 2 / 1024}
        self.assertIn("matched_erfc", verify_rl_test(row)["p_arithmetic_check"])
        changed = dict(row, p_value=.5)
        with self.assertRaisesRegex(NativeRecomputeError, "p-value mismatch"):
            verify_rl_test(changed)
        with self.assertRaisesRegex(NativeRecomputeError, "decision mismatch"):
            verify_rl_test(dict(row, native_killed=False))


class ClosureTableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = inputs()
        cls.before = {k: fingerprint(v) for k, v in cls.data.items()}
        cls.product, cls.derived, cls.evidence, cls.panel = build_frozen(cls.data)

    def test_table_and_figure_contracts(self):
        ids = [t["id"] for t in self.product["tables"]]
        self.assertEqual(len(ids), 28)
        self.assertEqual(set(ids), {"T" + str(i) for i in range(1, 6)} | {"S" + str(i) for i in range(1, 24)})
        self.assertEqual(set(self.product["figure_data"]), {"F1", "F2", "F3", "SF1", "SF2", "SF3", "SF4"})
        for table in self.product["tables"]:
            self.assertTrue(all(len(row) == len(table["columns"]) for row in table["rows"]))

    def test_f3_is_selected_attribution_not_common_fr(self):
        cells = self.product["figure_data"]["F3"]
        observed = [r for r in cells if r["denominator"] is not None]
        self.assertEqual(sum(r["denominator"] for r in observed), 4228)
        self.assertEqual(sum(r["numerator"] for r in observed), 962)
        self.assertTrue(all(r["status"] == "SAVED_STRONG_MATCH_SELECTED_CASES" for r in observed))
        for row in observed:
            self.assertAlmostEqual(row["value"], 100 * row["numerator"] / row["denominator"])
        missing = [r for r in cells if r["denominator"] is None]
        self.assertTrue(missing)
        self.assertTrue(all(r["value"] is None and r["missing_code"] == "NE" for r in missing))

    def test_publication_scope_is_not_complete_experimental_claim(self):
        self.assertTrue(self.product["summary"]["saved_data_analysis_complete"])
        self.assertFalse(self.product["summary"]["scientific_validity_finalized"])
        limits = {r["id"]: r for r in self.derived["closure_limitations"]}
        self.assertEqual(limits["APFD_BY_DESIGN"]["classification"], "CLOSED_NOT_ESTIMABLE_BY_DESIGN")
        self.assertEqual(limits["MDPMORPH_OPTIONAL_HELDOUT"]["classification"], "OPTIONAL_EXACT_ONE_FILE_ENRICHMENT")

    def test_derived_status_does_not_retain_superseded_completion_flags(self):
        summary = self.derived["summary"]
        self.assertTrue(summary["saved_data_analysis_complete"])
        self.assertTrue(summary["new_significance_tests_performed"])
        self.assertTrue(summary["all_required_publication_analyses_completed"])
        self.assertEqual(summary["publication_ready"], "SUPPORTED_CLAIMS_WITH_DOCUMENTED_LIMITS")
        self.assertFalse(summary["scientific_validity_finalized"])
        self.assertEqual(self.derived["original_summary_before_closure"], self.data["ORIGINAL_ANALYSIS.json"]["summary"])

    def test_historical_projections_and_current_starIa_status_are_labelled(self):
        tables = {t["id"]: t for t in self.product["tables"]}
        starla = next(r for r in tables["S1"]["rows"] if r[0] == "STARLA")
        self.assertNotIn("dispute stays unresolved", starla[1])
        self.assertIn("record-complete", starla[1])
        self.assertIn("historical_", tables["S22"]["notes"])
        self.assertIn("statistics/", tables["S12"]["notes"])

    def test_pure_build_did_not_modify_frozen_inputs(self):
        self.assertEqual(self.before, {k: fingerprint(v) for k, v in self.data.items()})

    def test_no_experimental_modules_imported(self):
        self.assertFalse(any(name == "pets_revision" or name.startswith("pets_revision.") for name in sys.modules))
        self.assertFalse(any(name == "gymnasium" or name.startswith("gymnasium.") for name in sys.modules))


if __name__ == "__main__":
    unittest.main(verbosity=2)
