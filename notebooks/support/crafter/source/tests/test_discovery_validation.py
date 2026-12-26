"""Independent discovery validation with real runtime journals, fixture physics.

These tests exercise evidence classification and durable execution accounting.
They never load the user's checkpoint and do not assert production fault exposure.
"""
from __future__ import annotations

from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
import csv
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np

from crafter_revision.analysis import review
from crafter_revision.campaign import Campaign
from crafter_revision.config import settings, paths
from crafter_revision.planning import jobs
from crafter_revision.runtime import RuntimeContext
from crafter_revision.util import EvidenceError, digest, file_hash


class FixtureDisconnection(Exception):
    pass


class FixtureSubject:
    model_id = "DEVELOPMENT_DISCOVERY_SUBJECT"
    identity = {"model_id": model_id, "development_fixture": True}
    base_identity = identity
    base_staged_manifest = {"model_id": model_id, "artifact_id": model_id,
                            "development_fixture": True}
    staged_manifest = base_staged_manifest

    def synchronize(self):
        pass


class DiscoveryRunner:
    """Declared deterministic fixture worlds and intervention activation cases."""
    def __init__(self, scenarios, *, validation=False):
        self.scenarios = scenarios
        self.validation = validation
        self.calls = []
        self.counts = Counter()

    def __call__(self, subject, case, config, condition, trace_path, on_step):
        seed = int(case["world_seed"])
        scenario = self.scenarios[seed]
        faulty = condition["id"] != "clean"
        self.calls.append((seed, condition["id"]))
        self.counts[(seed, condition["id"])] += 1
        failure = bool(scenario.get("fault_failure" if faulty else "clean_failure", False))
        action = 2 if faulty and scenario.get("changed_actions", True) else 1
        if faulty and self.validation and scenario.get("search_not_reproduced"):
            action = 3
        if not faulty and self.validation and scenario.get("clean_not_replayed"):
            action = 1 + (self.counts[(seed, condition["id"])] % 2)
        actions = np.full(4, action, dtype=np.int32)
        fingerprints = [digest([seed, "initial"])] + [digest([seed, i, action]) for i in range(1, 5)]
        np.savez_compressed(trace_path, actions=actions, rewards=np.full(4, -1. if failure else 1.),
            observations=np.full((5, 8, 8, 3), seed % 256, dtype=np.uint8),
            state_fingerprints=np.asarray(fingerprints),
            semantic_state_features=np.zeros((5, 8), dtype=float))
        on_step({"step": 4})
        activation = {} if scenario.get("missing_activation") or not faulty else {
            "active": scenario.get("active", True),
            "max_abs_delta": scenario.get("delta", 1.)}
        result = {"valid": True, "oracle_eligible": True, "failure": failure,
            "failure_types": ["death"] if failure else [], "return": -4. if failure else 4.,
            "length": 4, "achievements": {"collect_wood": 1}, "truncated": False,
            "process_error": None, "activation": activation, "environment_id": "DEVELOPMENT_DISCOVERY_ENV",
            "cost": {"environment_steps": 4}}
        if not scenario.get("missing_action_hash"):
            result["action_sequence_hash"] = digest(actions.tolist())
        if not scenario.get("missing_initial_fingerprint"):
            result["initial_state_fingerprint"] = fingerprints[0]
        return result


class FixtureCampaign(Campaign):
    def __init__(self, config, subject, runner):
        super().__init__(config, subject=subject, heartbeat=lambda **kw: None)
        self.runner = runner
        self.validation_contexts = []
        self.interrupt_after_commit = None

    def _ctx(self, job, stage="production"):
        ctx = RuntimeContext(self.config, job, self.subject, self.heartbeat, stage=stage,
                             episode_runner=self.runner)
        ctx.session_budget = self.session_budget
        ctx.baseline_subject_identity = deepcopy(self.subject.base_identity)
        self.validation_contexts.append(ctx)
        if self.interrupt_after_commit is not None:
            evaluate = ctx.evaluate
            def interrupting_evaluate(*args, **kwargs):
                result = evaluate(*args, **kwargs)
                if len(ctx.journal.requests) == self.interrupt_after_commit:
                    self.interrupt_after_commit = None
                    raise FixtureDisconnection("fixture disconnect after durable validation episode")
                return result
            ctx.evaluate = interrupting_evaluate
        return ctx


class DiscoveryValidationIntegration(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.config = settings(project_root=str(self.root / "results"),
            local_work_root=str(self.root / "local"), development_fixture=True,
            episode={"max_steps": 4, "horizon_change_justification": "development fixture only"})
        self.subject = FixtureSubject()

    def tearDown(self):
        self.temporary.cleanup()

    def source(self, scenarios, order=None, condition="rssm_memory_scale"):
        job = jobs(self.config, {"model_id": self.subject.model_id}, reps=[1],
                   frameworks=["SBF"], conditions=[condition])[0]
        runner = DiscoveryRunner(scenarios)
        ctx = RuntimeContext(self.config, job, self.subject, lambda **kw: None,
                             episode_runner=runner)
        for index, seed in enumerate(order if order is not None else scenarios):
            case = {"world_seed": seed, "agent_seed": seed + 1000}
            if scenarios[seed].get("observation_transform"):
                case["observation_transform"] = deepcopy(scenarios[seed]["observation_transform"])
            ctx.evaluate(case, key=f"fixture/search/{index}")
        ctx.set_status("completed")
        ctx.close()
        validation_runner = DiscoveryRunner(scenarios, validation=True)
        campaign = FixtureCampaign(self.config, self.subject, validation_runner)
        return campaign, ctx, validation_runner

    @staticmethod
    def snapshot(directory):
        return {str(path.relative_to(directory)): file_hash(path)
                for path in Path(directory).rglob("*") if path.is_file()}

    def test_induced_inherited_masked_inactive_ineffective_and_unknown_are_distinct(self):
        scenarios = {
            0: {"clean_failure": False, "fault_failure": True},
            1: {"clean_failure": True, "fault_failure": True},
            2: {"changed_actions": False},
            3: {"changed_actions": False, "active": False, "delta": 0.},
            4: {"changed_actions": False, "delta": 0.},
            5: {"fault_failure": True, "missing_activation": True},
        }
        campaign, ctx, runner = self.source(scenarios)
        before = self.snapshot(ctx.directory)
        result = campaign.validate_discoveries(ctx.job, ctx.journal)
        by_case = {row["source_case_id"]: row for row in result["pairs"]}
        truth = {row["result"]["case"]["world_seed"]: by_case[row["result"]["case_id"]]
                 for row in ctx.journal.requests.values()}
        self.assertTrue(truth[0]["induced_failure"])
        self.assertEqual(truth[0]["classification"], "behavioural")
        self.assertTrue(truth[1]["inherited_failure"])
        self.assertFalse(truth[1]["induced_failure"])
        self.assertEqual(truth[1]["classification"], "inherited")
        self.assertEqual(truth[2]["classification"], "masked")
        self.assertFalse(truth[2]["induced_failure"])
        self.assertEqual(truth[3]["classification"], "inactive")
        self.assertFalse(truth[3]["induced_failure"])
        self.assertEqual(truth[4]["classification"], "numerically_ineffective")
        self.assertFalse(truth[4]["induced_failure"])
        self.assertIsNone(truth[5]["induced_failure"])
        self.assertEqual(truth[5]["classification"], "unresolved")
        self.assertEqual(len(runner.calls), 18)
        self.assertEqual(before, self.snapshot(ctx.directory))

        with redirect_stdout(io.StringIO()):
            report = review(self.config, reps=[1], sample_traces=1)
        directory = Path(report["review_html"]).parent
        with (directory / "component_detection_rep_01.csv").open(encoding="utf-8-sig") as stream:
            summary = list(csv.DictReader(stream))[0]
        self.assertEqual(int(summary["verified_induced_cases"]), 1)
        self.assertEqual(int(summary["verified_inherited_cases"]), 1)
        self.assertEqual(int(summary["unknown_truth_cases"]), 1)
        self.assertEqual(before, self.snapshot(ctx.directory))

    def test_missing_or_nonreproduced_matching_evidence_stays_unknown(self):
        scenarios = {
            10: {"fault_failure": True, "missing_initial_fingerprint": True},
            11: {"fault_failure": True, "missing_action_hash": True},
            12: {"fault_failure": True, "search_not_reproduced": True},
            13: {"fault_failure": True, "clean_not_replayed": True},
        }
        campaign, ctx, _ = self.source(scenarios)
        result = campaign.validate_discoveries(ctx.job, ctx.journal)
        self.assertEqual(len(result["pairs"]), 4)
        self.assertTrue(all(row["induced_failure"] is None for row in result["pairs"]))
        self.assertTrue(all(row["replay_verified"] is False for row in result["pairs"]))

    def test_completed_validation_reuses_manifest_and_has_no_new_physical_work(self):
        campaign, ctx, runner = self.source({0: {"fault_failure": True}})
        first = campaign.validate_discoveries(ctx.job, ctx.journal)
        validation_before = self.snapshot(campaign.validation_contexts[-1].directory)
        second = campaign.validate_discoveries(ctx.job, ctx.journal)
        self.assertEqual(first, second)
        self.assertEqual(len(runner.calls), 3)
        self.assertEqual(len(campaign.validation_contexts), 1)
        self.assertEqual(validation_before, self.snapshot(campaign.validation_contexts[-1].directory))

    def test_interruption_after_commit_reuses_triples_without_rewriting_search(self):
        campaign, ctx, runner = self.source({0: {"fault_failure": True}, 1: {"clean_failure": True, "fault_failure": True}})
        before = self.snapshot(ctx.directory)
        campaign.interrupt_after_commit = 4
        with self.assertRaises(FixtureDisconnection):
            campaign.validate_discoveries(ctx.job, ctx.journal)
        self.assertEqual(len(runner.calls), 4)
        result = campaign.validate_discoveries(ctx.job, ctx.journal)
        self.assertEqual(len(result["pairs"]), 2)
        self.assertEqual(len(runner.calls), 6)
        self.assertEqual(len(campaign.validation_contexts[-1].journal.attempts), 6)
        self.assertEqual(campaign.validation_contexts[-1].journal.status, "completed")
        self.assertEqual(before, self.snapshot(ctx.directory))

    def test_first_distinct_case_sampling_obeys_63_execution_workload(self):
        scenarios = {seed: {"fault_failure": True} for seed in range(25)}
        scenarios.update({seed: {"changed_actions": False} for seed in range(100, 105)})
        order = [0, 0, *range(1, 25), *range(100, 105)]
        campaign, ctx, runner = self.source(scenarios, order)
        result = campaign.validate_discoveries(ctx.job, ctx.journal)
        expected_ids = []
        for request in ctx.journal.requests.values():
            row = request["result"]
            if row["case"]["world_seed"] in [*range(18), 100, 101, 102] and row["case_id"] not in expected_ids:
                expected_ids.append(row["case_id"])
        self.assertEqual([row["source_case_id"] for row in result["pairs"]], expected_ids)
        self.assertEqual(len(result["pairs"]), 21)
        self.assertEqual(len(runner.calls), 63)
        self.assertEqual(len(campaign.validation_contexts[-1].journal.attempts), 63)
        self.assertEqual(result["physical_validation_cap"], 64)
        self.assertEqual(result["unsampled_case_truth"], "unknown")

    def test_clean_search_does_not_create_fault_validation_work(self):
        campaign, ctx, runner = self.source({0: {"clean_failure": True}}, condition="clean")
        self.assertIsNone(campaign.validate_discoveries(ctx.job, ctx.journal))
        self.assertEqual(runner.calls, [])
        self.assertEqual(campaign.validation_contexts, [])

    def test_composite_adaptive_sensor_intervention_has_no_pure_component_truth(self):
        campaign, ctx, _ = self.source({0: {"fault_failure": True,
            "observation_transform": {"kind": "fgsm", "epsilon": .01}}})
        result = campaign.validate_discoveries(ctx.job, ctx.journal)
        truth = result["pairs"][0]
        self.assertEqual(truth["classification"], "unresolved_composite_intervention")
        self.assertIsNone(truth["induced_failure"])
        self.assertIsNone(truth["behavioural_positive"])
        self.assertIn("conditional_on_sensor_attack", truth["causal_scope"])

    def test_impossible_validation_sampling_budget_is_rejected_before_execution(self):
        with self.assertRaises(EvidenceError):
            settings(reference={"discovery_failure_cases": 20, "discovery_nonfailure_cases": 3})

    def test_interrupted_attempts_exhaust_fixed_cap_and_save_partial_without_aborting_other_work(self):
        scenarios = {seed: {"fault_failure": True} for seed in range(18)}
        scenarios.update({seed: {"changed_actions": False} for seed in range(100, 103)})
        campaign, ctx, runner = self.source(scenarios)
        before = self.snapshot(ctx.directory)
        interruptions = 2
        def disconnect_before_episode_commit(*args, **kwargs):
            nonlocal interruptions
            result = runner(*args, **kwargs)
            if interruptions:
                interruptions -= 1
                raise FixtureDisconnection("fixture interruption after physical work, before episode commit")
            return result
        campaign.runner = disconnect_before_episode_commit
        # These are real RuntimeContext execution_started records without an
        # episode commit. Recovery charges both attempts; it cannot refund them.
        for _ in range(2):
            with self.assertRaises(FixtureDisconnection):
                campaign.validate_discoveries(ctx.job, ctx.journal)
        self.assertEqual(len(runner.calls), 2)
        with redirect_stdout(io.StringIO()):
            result = campaign.validate_discoveries(ctx.job, ctx.journal)
        validation = campaign.validation_contexts[-1]
        self.assertFalse(result["validation_complete"])
        self.assertEqual(result["status"], "inconclusive")
        self.assertEqual(result["physical_validation_cap"], 64)
        self.assertEqual(validation.evaluation_cap, 64)
        self.assertEqual(validation.remaining, 0)
        self.assertEqual(len(validation.journal.attempts), 64)
        self.assertEqual(len(validation.journal.requests), 62)
        self.assertEqual(sum(bool(a.get("interrupted")) for a in validation.journal.attempts.values()), 2)
        self.assertEqual(len(runner.calls), 64)
        unknown = [row for row in result["pairs"] if row["induced_failure"] is None]
        self.assertEqual(len(result["pairs"]), 21)
        self.assertEqual(len(unknown), 1)
        self.assertEqual(unknown[0]["classification"], "unresolved_validation_incomplete")
        folder = paths(self.config)["artifacts"] / "discovery_validation" / ctx.job["job_id"]
        self.assertTrue((folder / "validation_partial.json").is_file())
        self.assertFalse((folder / "validation_manifest.json").exists())
        self.assertEqual(before, self.snapshot(ctx.directory))

        # Returning the partial result lets independent work continue with its
        # own prospective cap. It does not enlarge the exhausted validation run.
        other_job = jobs(self.config, {"model_id": self.subject.model_id}, reps=[2],
                         frameworks=["SBF"], conditions=["rssm_memory_scale"])[0]
        other = RuntimeContext(self.config, other_job, self.subject, lambda **kw: None,
                               episode_runner=DiscoveryRunner(scenarios))
        other.evaluate({"world_seed": 0, "agent_seed": 1000}, key="other-independent-work")
        other.close()
        self.assertEqual(len(other.journal.requests), 1)
        self.assertEqual(other.remaining, 499)
        self.assertEqual(validation.evaluation_cap, 64)

        # Review must consume the partial manifest and retain the one unresolved
        # triple instead of omitting it or converting it into a negative.
        with redirect_stdout(io.StringIO()):
            report = review(self.config, reps=[1], sample_traces=1)
        report_directory = Path(report["review_html"]).parent
        with (report_directory / "component_detection_rep_01.csv").open(encoding="utf-8-sig") as stream:
            summary = list(csv.DictReader(stream))[0]
        self.assertEqual(int(summary["sampled_cases"]), 21)
        self.assertEqual(int(summary["known_truth_cases"]), 20)
        self.assertEqual(int(summary["unknown_truth_cases"]), 1)
        self.assertEqual(before, self.snapshot(ctx.directory))


if __name__ == "__main__":
    unittest.main(verbosity=2)
