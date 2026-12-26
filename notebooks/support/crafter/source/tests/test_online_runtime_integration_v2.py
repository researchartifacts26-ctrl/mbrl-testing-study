"""Actual runtime/checkpoint/leader hooks with synthetic physical executions."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from crafter_revision.campaign import Campaign, run
from crafter_revision.config import overnight_settings, paths, scientific_config
from crafter_revision.runtime import RuntimeContext
from crafter_revision.util import digest, read_json


class FixtureSubject:
    model_id = "online_integration_fixture"
    identity = {"model_id": model_id, "development_fixture": True}
    base_staged_manifest = {"development_fixture": True}
    staged_manifest = base_staged_manifest

    def synchronize(self):
        pass


class RuntimeOnlineIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.config = overnight_settings(project_root=str(root), local_work_root=str(root / "local"),
            study_id="synthetic_overnight_integration", development_fixture=True,
            execution={"online_analysis_options": {"every_episodes": 2, "every_seconds": 120}})
        identity = dict(study_id=self.config["study_id"], framework="QD-Testing", condition="clean", tester_rep=1,
            model_id=FixtureSubject.model_id, scientific_config_id=digest(scientific_config(self.config)))
        self.job = dict(framework="QD-Testing", condition="clean", tester_rep=1,
                        identity=identity, job_id=digest(identity))
        self.executed = 0
        self.summary_path = paths(self.config)["reviews"] / "live_v2/runs/production" / self.job["job_id"] / "summary.json"

    def tearDown(self):
        self.temp.cleanup()

    def runner(self, subject, case, config, condition, trace_path, on_step):
        self.executed += 1
        np.savez_compressed(trace_path, actions=np.asarray([1, 2]), rewards=np.asarray([0.0, 1.0]))
        on_step({"step": 2})
        return dict(valid=True, oracle_eligible=True, failure=False, failure_types=[], diagnostic_types=[],
            length=2, policy_length=2, policy_return=1.0, truncated=True, terminated=False,
            achievements={"collect_wood": 1}, newly_unlocked_achievements={"collect_wood": 1},
            distinct_achievements=1, cost={"environment_steps": 2},
            environment_id="synthetic_env", action_sequence_hash="synthetic_actions", activation={},
            failure_evidence={"schema": "crafter_observed_outcomes_v2", "status": "available",
                "outcome_types": ["administrative_truncation"], "symptom_types": [], "execution_issue_types": [],
                "precursor_counts": {}, "horizon_outcomes": []})

    def context(self):
        return RuntimeContext(self.config, self.job, FixtureSubject(), lambda **_: None,
                              episode_runner=self.runner)

    def test_periodic_and_final_hooks_publish_real_journal_progress(self):
        ctx = self.context()
        ctx.set_status("running")
        for index in range(1, 4):
            ctx.evaluate({"world_seed": index}, key=str(index))
            ctx.checkpoint({"cursor": index})
            value = read_json(self.summary_path)
            self.assertEqual(value["committed_episodes"], 1 if index < 3 else 3)
        ctx.set_status("completed")
        final = ctx.close()
        value = read_json(self.summary_path)
        self.assertEqual(value["status"], "completed")
        self.assertEqual(value["committed_episodes"], 3)
        self.assertEqual(value["common_task_failures"], 0)
        self.assertEqual(value["policy_horizon"], 250)
        self.assertTrue(value["recorded_session_snapshots_closed"])
        self.assertTrue(value["reporting_tail_unrecorded"])
        self.assertFalse(value["invocation_timing_complete"])
        self.assertIsNone(value["total_invocation_seconds"])
        # The final authoritative session includes analysis performed after
        # the summary's measured boundary; its newer head is not reconstructed.
        self.assertGreater(ctx.journal.index, value["journal_record_count"])
        latest = ctx.journal.sessions[ctx.session_id]
        self.assertIn("online_analysis", latest["cost"]["exclusive_seconds"])
        self.assertEqual(final["physical_executions"], 3)
        self.assertFalse((ctx.directory / "online_analysis_error.json").exists())

    def test_resume_reuses_episode_keys_and_native_decisions_without_double_count(self):
        first = self.context()
        first.set_status("running")
        expected = first.evaluate({"world_seed": 17}, key="saved")
        first.checkpoint({"cursor": 1}, decisions=[{"decision_id": "native_one", "claim": "fixture_claim",
            "unit": "paired_trial", "unit_id": "pair1", "native_alarm": False,
            "evidence_episode_ids": [expected["episode_id"]]}])
        first.close()
        resumed = self.context()
        got = resumed.evaluate({"world_seed": 17}, key="saved")
        resumed.checkpoint({"cursor": 1})
        resumed.set_status("completed")
        resumed.close()
        value = read_json(self.summary_path)
        self.assertEqual(got["episode_id"], expected["episode_id"])
        self.assertEqual(self.executed, 1)
        self.assertEqual(value["charged_physical_executions"], 1)
        self.assertEqual(value["committed_episodes"], 1)
        self.assertEqual(value["native_decision_records"], 1)

    def test_failed_export_preserves_experiment_and_final_retry_works(self):
        ctx = self.context()
        ctx.evaluate({"world_seed": 8}, key="saved")
        with patch("crafter_revision.online_analysis_v2.update_context", side_effect=OSError("synthetic disk error")):
            ctx.checkpoint({"cursor": 1})
        error = read_json(ctx.directory / "online_analysis_error.json")
        self.assertFalse(error["rerun_environment_required"])
        self.assertEqual(len(ctx.journal.requests), 1)
        ctx.set_status("completed")
        ctx.close()
        self.assertEqual(read_json(self.summary_path)["committed_episodes"], 1)
        self.assertEqual(self.executed, 1)

    def test_leader_rollup_throttle_shard_ownership_and_analysis_only(self):
        campaign = Campaign(self.config, subject=FixtureSubject(), heartbeat=lambda **_: None)
        first = campaign._online_rollup()
        self.assertEqual(first["observed_runs"], 0)
        self.assertIsNone(campaign._online_rollup())
        campaign.config["execution"].update(worker_index=1, worker_count=2)
        shard = campaign._online_rollup(force=True)
        self.assertEqual(shard["status"], "worker_summaries_saved")
        with patch.object(Campaign, "restore", side_effect=AssertionError("analysis must not restore subject")):
            result = run(self.config, mode="analyze_only")
        report = read_json(result["report"])
        self.assertEqual(len(report["all18_availability"]), 18)
        self.assertEqual(report["policy_horizon"], 250)


if __name__ == "__main__":
    unittest.main()
