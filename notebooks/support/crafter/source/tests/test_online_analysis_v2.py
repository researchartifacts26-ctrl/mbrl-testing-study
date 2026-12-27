"""Saved-journal synthetic tests: no environment, policy, weights or training."""
from copy import deepcopy
import csv
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from crafter_revision.config import DEFAULT, FRAMEWORKS, paths, scientific_config
from crafter_revision.online_analysis_v2 import compact_episode, rollup, update_context
from crafter_revision.persistence import Journal
from crafter_revision.util import digest, read_json, write_json


class OnlineSavedEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.cfg = deepcopy(DEFAULT)
        self.cfg.update(project_root=str(self.root), local_work_root=str(self.root / "local"),
                        study_id="synthetic_v2", protocol="synthetic_h250")
        self.cfg["episode"].update(max_steps=250, horizon_origin="synthetic",
                                   horizon_change_justification="synthetic verification only")
        self.cfg["failure_evidence"] = {"policy_horizons": [100, 250]}

    def tearDown(self):
        self.temp.cleanup()

    def context(self, rep=1, condition="clean", extra=None, stage="production"):
        identity = dict(study_id=self.cfg["study_id"], framework="QD-Testing", condition=condition,
                        tester_rep=rep, model_id="synthetic_model", stage=stage,
                        scientific_config_id=digest(scientific_config(self.cfg)))
        identity.update(extra or {})
        run_id = digest(identity)
        return SimpleNamespace(config=self.cfg, job={"identity": identity}, run_id=run_id,
            framework="QD-Testing", condition=condition, rep=rep, stage=stage,
            status="completed", status_reason=None,
            journal=Journal(self.root / "journal" / run_id, identity))

    def episode(self, ctx, index, *, failure=False, **updates):
        row = dict(episode_id=f"{ctx.run_id}_{index}", case_id=f"case_{index}",
            framework=ctx.framework, condition=ctx.condition, experiment_condition=ctx.condition,
            tester_rep=ctx.rep, stage=ctx.stage, physical_execution_index=index,
            output_role="tested_subject", common_endpoint_eligible=True, oracle_eligible=True,
            failure=failure, failure_types=["death"] if failure else [], death=failure,
            diagnostic_types=[], cost={"environment_steps": 100}, execution_seconds=2.0,
            policy_length=100, policy_return=1.0, distinct_achievements=1,
            newly_unlocked_achievements={"collect_wood": 1}, case={"world_seed": index, "agent_seed": 3},
            trace_path="deliberately_missing_trace.npz", trace_sha256="unused_by_analysis",
            failure_evidence={"schema": "crafter_observed_outcomes_v2", "status": "available",
                "outcome_types": ["death"] if failure else ["administrative_truncation"],
                "symptom_types": ["food_depleted"], "precursor_counts": {"food_depleted": 4},
                "death_cause": "unresolved" if failure else None, "execution_issue_types": [],
                "horizon_outcomes": [{"policy_horizon": 100, "available": True, "death": failure,
                    "common_task_failure": failure, "new_distinct_achievements": 1, "policy_return": 1.0},
                    {"policy_horizon": 250, "available": False, "common_task_failure": None}]})
        row.update(updates)
        attempt = f"attempt_{index}"
        ctx.journal.append("execution_started", {"attempt_id": attempt, "request_key": str(index), "physical_index": index})
        ctx.journal.append("episode", {"attempt_id": attempt, "request_key": str(index),
                                     "request_identity": digest(row), "result": row})
        return row

    def session(self, ctx, session_id, closed, seconds):
        ctx.journal.append("session", {"session_id": session_id, "closed": closed,
            "timing_complete": closed, "cost": {"inclusive_elapsed_seconds": seconds,
                                                   "exclusive_seconds": {"physical_agent_execution": seconds / 2}}})

    def csv(self, filename):
        with (paths(self.cfg)["reviews"] / "live_v2" / filename).open(encoding="utf-8-sig", newline="") as file:
            return list(csv.DictReader(file))

    def test_idempotent_real_journal_resume_preserves_identity_and_no_trace_read(self):
        ctx = self.context()
        self.episode(ctx, 1, failure=True)
        first = update_context(ctx, force=True)
        head = ctx.journal.head_hash
        repeated = update_context(ctx, force=True)
        self.assertEqual(repeated["committed_episodes"], 1)
        self.assertEqual(ctx.journal.head_hash, head)
        self.assertIsNone(update_context(ctx))
        self.episode(ctx, 2)
        second = update_context(ctx, force=True)
        resumed = self.context()
        rebuilt = update_context(resumed, force=True)
        for key in ("committed_episodes", "common_task_failures", "common_failure_rate", "horizon_outcomes", "journal_head_sha256"):
            self.assertEqual(rebuilt[key], second[key])
        self.assertEqual(first["common_failure_rate"], 1)
        self.assertEqual(second["common_failure_rate"], .5)
        filename = f"runs/production/{ctx.run_id}/episode_metrics.csv"
        self.assertEqual(len(self.csv(filename)), 2)

    def test_control_setup_monitor_variant_excluded_and_symptom_is_not_failure(self):
        ctx = self.context()
        self.episode(ctx, 1)
        self.episode(ctx, 2, failure=True, output_role="comparison_control")
        self.episode(ctx, 3, failure=True, output_role="native_variant")
        self.episode(ctx, 4, failure=True, case={"setup_only": True})
        self.episode(ctx, 5, failure=True, case={"native_monitor": {"kind": "stop_at_state"}})
        value = update_context(ctx, force=True)
        self.assertEqual(value["committed_episodes"], 5)
        self.assertEqual(value["common_eligible_episodes"], 1)
        self.assertEqual(value["common_task_failures"], 0)
        self.assertEqual(value["observed_outcome_counts"], {"administrative_truncation": 1})
        self.assertEqual(value["symptom_episode_counts"], {"food_depleted": 1})
        self.assertEqual(value["primary_failure_type_counts"], {})
        self.assertEqual(value["horizon_outcomes"][0]["available"], 1)
        self.assertEqual(value["horizon_outcomes"][1]["unavailable"], 1)

    def test_native_claim_units_and_unavailable_are_not_pooled_or_true_positives(self):
        ctx = self.context()
        row = self.episode(ctx, 1)
        for i, (unit, alarm) in enumerate([("pair", True), ("pair", False), ("pair", None), ("population", True)]):
            ctx.journal.append("decision", {"decision_id": str(i), "claim": "violation", "unit": unit,
                "unit_id": f"unit{i}", "native_alarm": alarm, "evidence_episode_ids": [row["episode_id"]],
                "native_variant": "reviewed_subset"})
        value = update_context(ctx, force=True)
        pair = next(g for g in value["native_claims"] if g["unit"] == "pair")
        self.assertEqual((pair["positive"], pair["negative"], pair["unavailable"]), (1, 1, 1))
        self.assertEqual(value["native_decision_records"], 4)
        self.assertIsNone(value["native_fault_detection_accuracy"])
        self.assertEqual(len(value["native_claims"]), 2)
        self.assertEqual(len(self.csv(f"runs/production/{ctx.run_id}/native_decision_index.csv")), 4)

    def test_censored_times_and_matched_steps_do_not_reconstruct_tails(self):
        ctx = self.context()
        self.episode(ctx, 1, cost={"environment_steps": 10}, execution_seconds=2)
        self.episode(ctx, 2, cost={"environment_steps": 90}, execution_seconds=None)
        self.session(ctx, "lost_session", False, 5)
        self.session(ctx, "current", True, 7)
        value = update_context(ctx, force=True)
        self.assertIsNone(value["total_invocation_seconds"])
        self.assertEqual(value["observed_invocation_seconds_lower_bound"], 12)
        self.assertEqual(value["recorded_completed_physical_steps"], 100)
        self.assertEqual(value["matched_timed_physical_steps"], 10)
        self.assertEqual(value["milliseconds_per_matched_physical_step"], 200)
        self.assertEqual(value["missing_execution_timer_records"], 1)

    def test_missing_evidence_and_real_component_delta_names_remain_explicit(self):
        ctx = self.context(condition="rssm_memory_scale")
        self.episode(ctx, 1, failure_evidence={}, activation={"injection_applied": True,
            "numerically_effective": True, "memory_delta_norm": 2.5, "rssm_transition_read": True})
        value = update_context(ctx, force=True)
        self.assertEqual(value["common_failure_evidence_missing_records"], 1)
        self.assertEqual(value["common_failure_evidence_available_records"], 0)
        self.assertEqual(value["fault_activation"]["component_delta_maxima"]["memory_delta_norm"], 2.5)
        self.assertEqual(value["fault_activation"]["rssm_transition_read_records"], 1)
        self.assertIsNone(compact_episode({"execution_seconds": float("nan")})["execution_seconds"])

    def test_empty_all18_and_protocol_and_other_study_is_rejected(self):
        value = rollup(self.cfg)
        self.assertEqual(value["observed_runs"], 0)
        rows = self.csv("all18_availability.csv")
        self.assertEqual({r["framework"] for r in rows}, set(FRAMEWORKS))
        self.assertTrue(all(r["availability"] == "not_started_or_prerequisite_pending" for r in rows))
        ctx = self.context()
        self.episode(ctx, 1)
        summary = update_context(ctx, force=True)
        bad = {**summary, "study_id": "historical_540"}
        write_json(paths(self.cfg)["reviews"] / "live_v2/runs/production/other/summary.json", bad)
        value = rollup(self.cfg)
        report = read_json(value["report"])
        self.assertEqual(report["observed_runs"], 1)
        self.assertEqual(len(report["rejected_summaries"]), 1)
        self.assertEqual(report["policy_horizon"], 250)
        self.assertEqual(report["protocol"], "synthetic_h250")

    def test_run_spread_is_unweighted_and_ambiguous_repetition_is_unavailable(self):
        one, two = self.context(rep=1), self.context(rep=2)
        self.episode(one, 1, failure=True)
        for i in range(1, 4):
            self.episode(two, i, failure=False)
        update_context(one, force=True); update_context(two, force=True)
        rollup(self.cfg)
        row = self.csv("stability_and_execution_cost.csv")[0]
        self.assertEqual(float(row["mean_run_common_failure_rate"]), .5)
        self.assertEqual(int(row["complete_common_tester_repetitions"]), 2)
        conflicting = self.context(rep=1, extra={"dependency_id": "different_native_asset"})
        self.episode(conflicting, 1)
        update_context(conflicting, force=True)
        rollup(self.cfg)
        row = self.csv("stability_and_execution_cost.csv")[0]
        self.assertEqual(row["ambiguous_repetition_identities"], "True")
        self.assertEqual(row["mean_run_common_failure_rate"], "")

    def test_interrupted_attempts_charge_progress_without_becoming_failures(self):
        ctx = self.context()
        ctx.journal.append("execution_started", {"attempt_id": "lost", "request_key": "lost", "physical_index": 1})
        ctx.journal.append("interruption", {"attempt_id": "lost", "observed_steps_lower_bound": 13})
        self.episode(ctx, 2, failure=True)
        value = update_context(ctx, force=True)
        self.assertEqual(value["charged_physical_executions"], 2)
        self.assertEqual(value["committed_episodes"], 1)
        self.assertEqual(value["common_task_failures"], 1)
        self.assertEqual(value["first_common_failure_physical_execution"], 2)
        self.assertEqual(value["observed_interrupted_steps_lower_bound"], 13)

    def test_different_fixed_subject_assets_are_not_one_stability_sample(self):
        one = self.context(rep=1)
        two = self.context(rep=2, extra={"model_id": "different_model"})
        self.episode(one, 1, failure=True)
        self.episode(two, 1)
        update_context(one, force=True); update_context(two, force=True)
        rollup(self.cfg)
        row = self.csv("stability_and_execution_cost.csv")[0]
        self.assertEqual(row["incompatible_subject_assets"], "True")
        self.assertEqual(row["mean_run_common_failure_rate"], "")


if __name__ == "__main__":
    unittest.main()
