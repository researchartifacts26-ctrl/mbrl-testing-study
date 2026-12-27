"""Mathematical/evidence-contract tests; all input observations are fixtures."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from crafter_revision.analysis_extra import supplemental_tables, SET_UNITS, ASSOCIATIONS
from crafter_revision.config import SEARCH_FRAMEWORKS
from crafter_revision.util import EvidenceError, digest


def configuration():
    return {"repetitions": list(range(1, 11)), "conditions": ["rssm_memory_scale"],
            "master_seed": 73, "statistics": {"alpha": .05, "supplemental_permutation_resamples": 1999}}


def observed_run(framework="DLBT", rep=1, *, failures=2, count=4, seconds=1800.,
                 hardware="DEVELOPMENT_CPU", names=None, semantic_names=None):
    run_id = digest(["DEVELOPMENT", framework, rep])
    rows, attempts = [], {}
    for index in range(1, count + 1):
        fail = index <= failures
        case = names[index - 1] if names else f"case_{index}"
        semantic = semantic_names[index - 1] if semantic_names else f"semantic_{index}"
        row = {"episode_id": digest([run_id, index]), "physical_execution_index": index,
               "case_id": case, "oracle_eligible": True, "failure": fail,
               "common_endpoint_eligible": framework in SEARCH_FRAMEWORKS,
               "stage": "production", "output_role": "tested_subject", "role": "search",
               "semantic_group": {"fixture_semantic": semantic}, "fault_instance_id": "fixture_fault",
               "execution_seconds": 1., "inclusive_elapsed_to_completion_seconds": float(index),
               "inclusive_elapsed_to_completion_observed": True}
        rows.append(row)
        attempt_id = digest([run_id, "attempt", index])
        attempts[attempt_id] = {"attempt_id": attempt_id, "physical_index": index,
                                "completed": True, "request_key": str(index), "role": "search"}
    identity = {"framework": framework, "condition": "rssm_memory_scale", "tester_rep": rep,
                "model_id": "DEVELOPMENT_MODEL", "scientific_config_id": "DEVELOPMENT_SCIENCE"}
    session = {"closed": True, "timing_complete": True, "hardware_id": hardware,
               "worker": {"gpu_workers": 1, "cpu_workers": 1, "worker_count": 1}}
    run = {"run_id": run_id, "identity": identity, "rows": rows,
           "journal": SimpleNamespace(attempts=attempts, sessions={"fixture_session": session})}
    metric = {"run_id": run_id, **identity, "status": "completed",
              "common_comparison_eligible": framework in SEARCH_FRAMEWORKS,
              "charged_physical_executions": count, "eligible_task_episodes": count,
              "task_failures": failures, "distinct_failing_cases": len({r["case_id"] for r in rows if r["failure"]}),
              "failure_rate": failures / count if count else None,
              "marginal_testing_seconds": seconds, "observed_wall_seconds_lower_bound": seconds,
              "timing_complete": True}
    return run, metric


def analyze(pairs, truth=(), config=None):
    return supplemental_tables([p[0] for p in pairs], [p[1] for p in pairs], list(truth), config or configuration())


class SupplementalAnalysisTests(unittest.TestCase):
    def test_measured_rates_require_positive_complete_time_and_eligible_units(self):
        good = observed_run(failures=2, count=4, seconds=1800., names=["repeated", "repeated", "other", "last"])
        zero = observed_run(rep=2, failures=0, count=4, seconds=1800.)
        missing = observed_run(rep=3)
        missing[1].update(timing_complete=False, marginal_testing_seconds=None)
        native = observed_run("RLMutation")
        empty = observed_run(rep=4, failures=0, count=0)
        nonpositive = observed_run(rep=5, seconds=0.)
        result = analyze([good, zero, missing, native, empty, nonpositive])
        costs = {row["run_id"]: row for row in result["measured_cost_effectiveness"]}
        self.assertEqual(costs[good[1]["run_id"]]["failures_per_hour"], 4.)
        self.assertEqual(costs[good[1]["run_id"]]["distinct_failing_cases_per_hour"], 2.)
        self.assertEqual(costs[good[1]["run_id"]]["charged_executions_per_hour"], 8.)
        self.assertEqual(costs[zero[1]["run_id"]]["failures_per_hour"], 0.)
        for pair in (missing, native, empty, nonpositive):
            self.assertIsNone(costs[pair[1]["run_id"]]["failures_per_hour"])
            self.assertTrue(costs[pair[1]["run_id"]]["rate_reason"])
        self.assertFalse(any(row["framework"] == "RLMutation" for row in result["cumulative_discovery_curves"]))
        json.dumps(result, allow_nan=False)

    def test_curves_charge_control_and_interrupted_attempt_without_imputing_timing(self):
        run, metric = observed_run(failures=0, count=4)
        run["rows"][0].update(execution_seconds=10., inclusive_elapsed_to_completion_seconds=12.)
        run["rows"][1].update(output_role="comparison_control", common_endpoint_eligible=False,
                               failure=True, execution_seconds=20., inclusive_elapsed_to_completion_seconds=40.)
        run["rows"].pop(2)
        run["rows"][2].update(failure=True, execution_seconds=5.,
            inclusive_elapsed_to_completion_seconds=50., inclusive_elapsed_to_completion_observed=False)
        attempt = list(run["journal"].attempts.values())[2]
        attempt.update(completed=False, interrupted=True,
                       recovery_evidence={"observed_elapsed_seconds_lower_bound": 3., "unobserved_tail_missing": True})
        metric.update(eligible_task_episodes=2, task_failures=1, distinct_failing_cases=1,
                      failure_rate=.5, timing_complete=False, marginal_testing_seconds=None)
        points = analyze([(run, metric)])["cumulative_discovery_curves"]
        self.assertEqual(len(points), 4)
        self.assertEqual(points[1]["cumulative_execution_seconds"], 30.)
        self.assertEqual(points[1]["cumulative_task_failures"], 0)
        self.assertEqual(points[1]["cumulative_comparison_controls"], 1)
        last = points[-1]
        self.assertEqual(last["cumulative_charged_executions"], 4)
        self.assertEqual(last["cumulative_eligible_task_episodes"], 2)
        self.assertEqual(last["cumulative_task_failures"], 1)
        self.assertEqual(last["cumulative_distinct_failing_cases"], 1)
        self.assertEqual(last["cumulative_execution_seconds_lower_bound"], 38.)
        self.assertIsNone(last["cumulative_execution_seconds"])
        self.assertIsNone(last["cumulative_inclusive_wall_seconds"])
        self.assertEqual(last["cumulative_observed_wall_seconds_lower_bound"], 50.)
        self.assertTrue(last["wall_time_reason"])

    def test_ten_run_rank_association_keeps_full_planned_holm_family(self):
        pairs = [observed_run(rep=i, failures=i, count=10, seconds=3600. / i) for i in range(1, 11)]
        result = analyze(pairs)["effectiveness_efficiency_associations"]
        family_size = len(SEARCH_FRAMEWORKS) * len(ASSOCIATIONS)
        self.assertEqual(len(result), family_size)
        tested = [row for row in result if row["framework"] == "DLBT"]
        self.assertEqual(len(tested), 2)
        for row in tested:
            self.assertAlmostEqual(row["rho"], 1.)
            self.assertEqual(row["planned_family_size"], family_size)
            self.assertGreaterEqual(row["p_value"], 1 / 2000)
            self.assertAlmostEqual(row["p_holm"], min(1., row["p_value"] * family_size))
            self.assertIn("Monte_Carlo", row["p_value_method"])
        unavailable = [row for row in result if row["framework"] != "DLBT"]
        self.assertTrue(all(row["rho"] is None and row["p_holm"] is None for row in unavailable))

    def test_missing_constant_or_incompatible_run_groups_never_receive_fabricated_zero(self):
        cases = {
            "missing": [observed_run(rep=i, failures=i, count=10) for i in range(1, 10)],
            "constant": [observed_run(rep=i, failures=5, count=10, seconds=3600. / i) for i in range(1, 11)],
            "hardware": [observed_run(rep=i, failures=i, count=10, seconds=3600. / i,
                                      hardware="OTHER_CPU" if i == 10 else "DEVELOPMENT_CPU") for i in range(1, 11)],
        }
        for name, pairs in cases.items():
            with self.subTest(name=name):
                rows = [r for r in analyze(pairs)["effectiveness_efficiency_associations"] if r["framework"] == "DLBT"]
                self.assertTrue(all(r["rho"] is None and r["p_value"] is None and r["reason"] for r in rows))

    def test_physical_curve_intervals_use_all_ten_runs_only_at_shared_reached_prefixes(self):
        pairs = [observed_run(rep=i, failures=i, count=400 if i == 10 else 500)
                 for i in range(1, 11)]
        result = analyze(pairs)
        rows = {row["physical_execution_prefix"]: row
                for row in result["aggregate_physical_discovery_curves"]
                if row["framework"] == "DLBT" and row["endpoint"] == "cumulative_distinct_failing_cases"}
        self.assertEqual(rows[300]["n_runs_used"], 10)
        self.assertEqual(rows[300]["mean"], 5.5)
        self.assertLess(rows[300]["ci_low"], rows[300]["mean"])
        self.assertGreater(rows[300]["ci_high"], rows[300]["mean"])
        self.assertEqual(rows[300]["bootstrap_resamples"], 2000)
        self.assertEqual(rows[400]["n_runs_used"], 10)
        self.assertEqual(rows[500]["runs_with_reached_prefix"], 9)
        self.assertEqual(rows[500]["n_runs_used"], 0)
        self.assertIsNone(rows[500]["mean"])
        self.assertIsNone(rows[500]["ci_low"])
        self.assertFalse(rows[500]["extrapolated"])
        time_rows = [row for row in result["aggregate_time_discovery_curves"] if row["framework"] == "DLBT"]
        self.assertEqual(max(row["wall_seconds"] for row in time_rows), 400.)
        self.assertTrue(all(row["n_runs_used"] == 10 for row in time_rows))

    def test_time_curve_support_stops_at_missing_boundary_and_omits_unidentifiable_cohort(self):
        pairs = [observed_run(rep=i, failures=2, count=4) for i in range(1, 11)]
        pairs[-1][0]["rows"][2]["inclusive_elapsed_to_completion_observed"] = False
        result = analyze(pairs)
        rows = [row for row in result["aggregate_time_discovery_curves"] if row["framework"] == "DLBT"]
        self.assertEqual(max(row["wall_seconds"] for row in rows), 2.)
        at_end = next(row for row in rows if row["wall_seconds"] == 2. and row["endpoint"] == "cumulative_task_failures")
        self.assertEqual(at_end["mean"], 2.)
        self.assertIn("step_function", at_end["interpolation"])
        pairs[-1][0]["rows"][0]["inclusive_elapsed_to_completion_observed"] = False
        result = analyze(pairs)
        rows = [row for row in result["aggregate_time_discovery_curves"] if row["framework"] == "DLBT"]
        self.assertTrue(all(row["mean"] is None and row["wall_seconds"] is None for row in rows))
        self.assertTrue(all("no_shared_positive" in row["reason"] for row in rows))

    def test_descriptive_pareto_requires_strict_domination_with_compatible_scope(self):
        slow = observed_run("DLBT", failures=1, count=4, seconds=3600.)
        better = observed_run("QD-Testing", failures=2, count=4, seconds=1800.)
        incompatible = observed_run("STARLA", failures=4, count=4, seconds=1., hardware="OTHER_CPU")
        rows = analyze([slow, better, incompatible])["descriptive_pareto"]
        rows = {r["framework"]: r for r in rows if r["effectiveness_endpoint"] == "distinct_failing_cases"}
        self.assertFalse(rows["DLBT"]["observed_nondominated"])
        self.assertEqual(rows["DLBT"]["dominated_by_run_ids"], [better[0]["run_id"]])
        self.assertTrue(rows["QD-Testing"]["observed_nondominated"])
        self.assertIsNone(rows["STARLA"]["observed_nondominated"])
        self.assertTrue(rows["STARLA"]["reason"])
        tied = observed_run("DLBT", failures=2, count=4, seconds=1800.)
        rows = analyze([tied, better])["descriptive_pareto"]
        self.assertTrue(all(r["observed_nondominated"] is True for r in rows))

    def test_observed_overlap_retains_component_unknowns_and_is_not_true_fault_recall(self):
        left = observed_run("DLBT", failures=2, count=2, names=["X", "Y"], semantic_names=["alpha", "shared"])
        right = observed_run("QD-Testing", failures=2, count=2, names=["Y", "Z"], semantic_names=["shared", "beta"])
        truth = []
        for run, _ in (left, right):
            row = next(r for r in run["rows"] if r["case_id"] == "Y")
            truth.append({"source_run_id": run["run_id"], "source_episode_id": row["episode_id"],
                          "source_case_id": "Y", "fault_instance_id": "fixture_fault",
                          "clean_episode_id": "clean_" + row["episode_id"],
                          "faulty_episode_id": "validation_" + row["episode_id"],
                          "replay_verified": True, "induced_failure": True, "classification": "behavioural"})
        output = analyze([left, right], truth)
        rows = {row["positive_set_unit"]: row for row in output["observed_complementarity"]
                if row["left"] == "DLBT" and row["right"] == "QD-Testing"}
        self.assertAlmostEqual(rows[SET_UNITS[0]]["observed_positive_jaccard"], 1 / 3)
        self.assertAlmostEqual(rows[SET_UNITS[1]]["observed_positive_jaccard"], 1 / 3)
        component = rows[SET_UNITS[2]]
        self.assertEqual(component["observed_positive_jaccard"], 1.)
        self.assertEqual(component["left_unknown_component_execution_units"], 1)
        self.assertEqual(component["right_unknown_component_execution_units"], 1)
        self.assertIsNone(component["truth_recall"])
        self.assertIsNone(component["true_fault_overlap"])
        missing = next(r for r in output["observed_complementarity"]
                       if r["left"] == "DLBT" and r["right"] == "STARLA" and r["positive_set_unit"] == SET_UNITS[0])
        self.assertIsNone(missing["observed_positive_jaccard"])
        self.assertIsNone(missing["right_positive_count"])

    def test_empty_positive_union_and_read_only_contract(self):
        pairs = [observed_run("DLBT", failures=0), observed_run("QD-Testing", failures=0)]
        before = deepcopy(pairs)
        config = configuration()
        old_config = deepcopy(config)
        output = analyze(pairs, config=config)
        row = next(r for r in output["observed_complementarity"]
                   if r["left"] == "DLBT" and r["right"] == "QD-Testing" and r["positive_set_unit"] == SET_UNITS[0])
        self.assertIsNone(row["observed_positive_jaccard"])
        self.assertEqual(row["overlap_reason"], "empty_observed_positive_union")
        self.assertEqual(pairs, before)
        self.assertEqual(config, old_config)
        json.dumps(output, allow_nan=False)
        with self.assertRaises(EvidenceError):
            analyze([pairs[0], pairs[0]])

    def test_actual_reader_and_runtime_control_cost_contract(self):
        from crafter_revision.analysis import read_runs, summarize_run
        from crafter_revision.config import settings
        from crafter_revision.planning import jobs
        from crafter_revision.runtime import RuntimeContext
        from tests.test_native_runtime_integration import RuntimeFixtureSubject, runtime_fixture_runner
        with tempfile.TemporaryDirectory() as directory:
            config = settings(project_root=str(Path(directory) / "results"),
                local_work_root=str(Path(directory) / "local"), development_fixture=True,
                episode={"max_steps": 4, "horizon_change_justification": "development fixture only"})
            subject = RuntimeFixtureSubject()
            job = jobs(config, {"model_id": subject.model_id}, reps=[1], frameworks=["SBF"], conditions=["clean"])[0]
            ctx = RuntimeContext(config, job, subject, lambda **kw: None, episode_runner=runtime_fixture_runner)
            ctx.evaluate({"world_seed": 1}, key="tested")
            ctx.evaluate({"world_seed": 1}, key="control", subject="clean", role="independent_control")
            ctx.set_status("completed")
            ctx.close()
            before = (ctx.directory / "HEAD.json").read_bytes()
            runs = read_runs(config, reps=[1])
            metrics = [summarize_run(run, config) for run in runs]
            output = supplemental_tables(runs, metrics, [], config)
            curve = output["cumulative_discovery_curves"]
            self.assertEqual(len(curve), 2)
            self.assertEqual(curve[-1]["cumulative_comparison_controls"], 1)
            self.assertEqual(curve[-1]["cumulative_eligible_task_episodes"], 1)
            cost = output["measured_cost_effectiveness"][0]
            self.assertEqual(cost["charged_physical_executions"], 2)
            self.assertEqual(cost["eligible_task_episodes"], 1)
            self.assertEqual(cost["failures_per_hour"], 0.)
            self.assertEqual(before, (ctx.directory / "HEAD.json").read_bytes())
            json.dumps(output, allow_nan=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
