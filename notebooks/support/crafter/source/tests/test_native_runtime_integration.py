"""Native methods against actual RuntimeContext/Journal/ArtifactStore.

Physics and checkpoint tensors below are marked development fixtures. The tests
exercise production orchestration contracts, not the user's real GPU agent.
"""
from __future__ import annotations
from copy import deepcopy
from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from crafter_revision import native
from crafter_revision.native_assets import NativeAssetManager, PendingNativeArtifact, base_job
from crafter_revision.config import settings, paths
from crafter_revision.planning import jobs
from crafter_revision.runtime import RuntimeContext
from crafter_revision.analysis import read_runs, summarize_run, review
from crafter_revision.util import digest, BudgetExhausted
from crafter_revision.fs_evidence import capture_initial_episode_status, initial_trace_fields


class SimulatedDisconnection(Exception):
    pass


class RuntimeFixtureSubject:
    def __init__(self):
        self.model_id = "DEVELOPMENT_NATIVE_BASE"
        self.base_staged_manifest = {"artifact_id": self.model_id, "model_id": self.model_id,
                                     "development_fixture": True}
        self.staged_manifest = deepcopy(self.base_staged_manifest)
        self.identity = {"development_fixture": True, "source_commit": "fixture",
                         "effective_config": {"agent": {"horizon": 333, "imag_loss": {"actent": .0003},
                                                          "slowvalue": {"every": 1, "rate": .02}}}}
        self.base_identity = deepcopy(self.identity)
        self.switches = []
        self.learning_calls = []

    def synchronize(self):
        pass

    def switch_checkpoint(self, staged):
        self.staged_manifest = deepcopy(staged)
        self.model_id = staged["model_id"]
        self.identity = {**self.base_identity, "active_checkpoint": self.model_id}
        self.switches.append(staged["artifact_id"])

    def run_learning_job(self, job, directory, heartbeat=None, resume_manifest=None):
        self.learning_calls.append(deepcopy(job))
        return {"status": "completed", "optimizer_updates": 1, "physical_steps": 4,
                "imagined_steps": 8, "development_fixture": True,
                "staged_manifest": {"artifact_id": job["training_instance_id"],
                                    "model_id": "TENSOR_" + job["training_instance_id"],
                                    "development_fixture": True}}


def runtime_fixture_runner(subject, case, config, condition, trace_path, on_step):
    seed = int(case["world_seed"])
    is_derived = subject.model_id.startswith("TENSOR_")
    failure = is_derived and seed % 4 < 2
    score = float(seed % 100) / 10. - (5. if failure else 0.)
    color = np.asarray([seed % 256, (seed // 256) % 256, (seed // 65536) % 256], np.uint8)
    images = np.zeros((5, 16, 16, 3), np.uint8)
    images[:] = color
    np.savez_compressed(trace_path, observations=images, actions=np.ones(4, dtype=np.int32),
        proposed_actions=np.ones(4, dtype=np.int32),
        rewards=np.full(4, score / 4), terminated=np.asarray([False, False, False, True]),
        **initial_trace_fields(capture_initial_episode_status(9, 0, 10000)),
        health=np.asarray([9,9,9,9,0 if failure else 9]),
        state_fingerprints=np.asarray([digest([seed, i]) for i in range(5)]),
        semantic_state_features=np.tile(np.asarray([1., 1, 1, 1, .5, .5, 1 / 22, 1]), (5, 1)),
        action_probabilities=np.full((4, 17), 1 / 17))
    on_step({"step": 4})
    return {"valid": True, "oracle_eligible": True, "failure": bool(failure),
            "failure_types": ["death"] if failure else [], "return": score, "length": 4,
            "achievements": {"collect_wood": 1}, "process_error": None,
            "environment_id": "DEVELOPMENT_NATIVE_ENV", "activation": {},
            "truncated": False, "cost": {"environment_steps": 4},
            "raw_model_witness": subject.model_id}


class NativeRuntimeIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = settings(project_root=str(self.root / "results"),
            local_work_root=str(self.root / "local"), development_fixture=True,
            episode={"max_steps": 4, "horizon_change_justification": "development fixture only"},
            frameworks={"AdaStop": {"score_budget": 24, "scores_per_arm_per_look": 3,
                                    "permutations": 199},
                        "FS": {"property_episodes": 3}})
        self.subject = RuntimeFixtureSubject()

    def tearDown(self):
        self.tmp.cleanup()

    def context(self, name, condition=None, config=None, subject=None):
        config = config or self.config
        subject = subject or self.subject
        condition = condition or ("native" if name in {"F-Oracle", "AlphaTest", "RLMutation", "μPRL"} else "clean")
        planned = jobs(config, {"model_id": "DEVELOPMENT_NATIVE_BASE"}, reps=[config["first_rep"]],
                       frameworks=[name], conditions=[condition])
        ctx = RuntimeContext(config, planned[0], subject, lambda **kw: None,
                             episode_runner=runtime_fixture_runner)
        ctx.baseline_subject_identity = deepcopy(subject.base_identity)
        return ctx

    def normalized(self, ctx):
        return [(request["result"]["episode_id"], request["result"]["case"],
                 request["result"]["return"], request["result"]["model_id"])
                for request in ctx.journal.requests.values()]

    def test_adastop_actual_journal_lost_feedback_resume_and_claim_truth(self):
        original_config = deepcopy(self.config)
        original_config["project_root"] = str(self.root / "baseline")
        reference = self.context("AdaStop", config=original_config)
        native.run_framework(reference)
        reference.close()
        ctx = self.context("AdaStop")
        real_evaluate = ctx.evaluate
        def interrupt_after_commit(*args, **kwargs):
            result = real_evaluate(*args, **kwargs)
            if len(ctx.journal.requests) == 8:
                raise SimulatedDisconnection()
            return result
        ctx.evaluate = interrupt_after_commit
        with self.assertRaises(SimulatedDisconnection):
            native.run_framework(ctx)
        resumed = self.context("AdaStop", subject=RuntimeFixtureSubject())
        native.run_framework(resumed, deepcopy(resumed.journal.state))
        resumed.close()
        self.assertEqual(self.normalized(reference), self.normalized(resumed))
        self.assertEqual(len(resumed.journal.attempts), 24)
        self.assertEqual(len(resumed.journal.decisions), 1)
        decision = resumed.journal.decisions[0]
        self.assertFalse(decision["truth"])
        self.assertEqual(decision["alarm"], decision["native_alarm"])
        self.assertEqual(decision["unit_id"], decision["independent_truth"]["unit_id"])

    def test_native_cap_is_explicit_and_cache_hits_are_not_fresh_executions(self):
        config = deepcopy(self.config)
        config["budgets"]["physical_evaluations"] = 2
        config["frameworks"]["RLMutation"]["native_evaluation_cap"] = 4
        ctx = self.context("RLMutation", config=config)
        self.assertEqual(ctx.remaining, 4)
        for index in range(4):
            ctx.evaluate({"world_seed": index}, key=str(index), role="native_mutation_original")
        row = ctx.evaluate({"world_seed": 0}, key="0", role="native_mutation_original")
        self.assertEqual(row["physical_execution_index"], 1)
        self.assertEqual(len(ctx.journal.attempts), 4)
        with self.assertRaises(BudgetExhausted):
            ctx.evaluate({"world_seed": 8}, key="five", role="native_mutation_original")
        ctx.close()

    def test_real_native_receipt_switch_batches_and_nested_reference_drift(self):
        ctx = self.context("RLMutation")
        receipt = {"training_instance_id": "training_A", "staged_manifest": {
            "artifact_id": "training_A", "model_id": "TENSOR_A", "development_fixture": True}}
        for index in range(3):
            row = ctx.evaluate({"world_seed": index}, key=f"mutant/{index}",
                               role="native_mutation_mutant", subject=receipt)
            self.assertEqual(row["raw_model_witness"], "TENSOR_A")
        self.assertEqual(self.subject.switches, ["training_A"])
        # A nested shared-reference producer changes the resident model outside
        # this context. The next same-selector request must restore the mutant.
        self.subject.switch_checkpoint(self.subject.base_staged_manifest)
        row = ctx.evaluate({"world_seed": 8}, key="mutant/after_reference",
                           role="native_mutation_mutant", subject=receipt)
        self.assertEqual(row["raw_model_witness"], "TENSOR_A")
        self.assertEqual(self.subject.switches[-1], "training_A")
        self.assertEqual(len(self.subject.switches), 3)
        ctx.close()

    def test_pending_prerequisite_preserves_actual_durable_method_state(self):
        ctx = self.context("RLMutation")
        before = {"assets": {}, "baseline_pairs": {}, "sentinel": "durable first block prefix"}
        ctx.checkpoint(before)
        output = native.run_framework(ctx, deepcopy(ctx.journal.state))
        self.assertEqual(output["status"], "pending_prerequisite")
        self.assertEqual(ctx.journal.state, before)
        self.assertEqual(len(ctx.journal.requests), 0)
        self.assertEqual(self.subject.learning_calls, [])
        self.assertFalse(ctx.journal.decisions[-1]["scientific_inapplicability"])
        ctx.close()

    def test_pending_reason_can_advance_without_conflicting_immutable_evidence(self):
        ctx = self.context("RLMutation")
        native.run_framework(ctx)
        first = deepcopy(ctx.journal.decisions[-1])
        ctx.config["native_learning"].update(allow_new_learning=True,
                                             allowed_job_families=["matched_learning"])
        native.run_framework(ctx, deepcopy(ctx.journal.state))
        second = ctx.journal.decisions[-1]
        self.assertEqual(first["training_instance_id"], second["training_instance_id"])
        self.assertNotEqual(first["reason"], second["reason"])
        self.assertNotEqual(first["decision_id"], second["decision_id"])
        self.assertEqual(len(ctx.journal.decisions), 2)
        self.assertEqual(ctx.status, "pending_prerequisite")
        self.assertEqual(self.subject.learning_calls, [])
        ctx.close()

    def test_population_verdict_id_is_separate_and_not_multiplied_by_tester_anchor(self):
        ctx = self.context("RLMutation")
        first = native._decision(ctx, "population/example", claim="fixture_population_claim",
                                 unit="independent_training_population", status="inconclusive")
        other_config = deepcopy(self.config)
        other_config["first_rep"] = 7
        other = self.context("RLMutation", config=other_config)
        second = native._decision(other, "population/example", claim="fixture_population_claim",
                                  unit="independent_training_population", status="inconclusive")
        self.assertNotEqual(first["decision_id"], second["decision_id"])
        self.assertEqual(first["population_verdict_id"], second["population_verdict_id"])
        self.assertNotEqual(first["population_verdict_id"], first["decision_id"])
        ctx.close()
        other.close()

    def test_native_manager_global_invocation_cap_and_true_reuse(self):
        config = deepcopy(self.config)
        config["native_learning"].update(origin_kind="from_start", allow_new_learning=True,
            allowed_job_families=["matched_learning"], steps=4, max_updates=1,
            max_new_jobs_this_invocation=1)
        first = self.context("RLMutation", config=config)
        shared = {"new_learning_jobs": 0}
        first.session_budget = shared
        job = base_job(config, self.subject.base_identity, block=1)
        receipt = NativeAssetManager(first).ensure(job)
        self.assertEqual(shared["new_learning_jobs"], 1)
        self.assertEqual(len(self.subject.learning_calls), 1)
        self.assertGreater(first.cost.snapshot()["exclusive_seconds"]["native_learning"], 0)
        second = self.context("μPRL", config=config)
        second.session_budget = shared
        reused = NativeAssetManager(second).ensure(job)
        self.assertTrue(reused["reused"])
        self.assertEqual(reused["training_instance_id"], receipt["training_instance_id"])
        self.assertEqual(len(self.subject.learning_calls), 1)
        with self.assertRaises(PendingNativeArtifact):
            NativeAssetManager(second).ensure(base_job(config, self.subject.base_identity, block=2))
        self.assertEqual(shared["new_learning_jobs"], 1)
        first.close(); second.close()

    def test_nonowner_native_preparation_never_writes_job_state(self):
        config = deepcopy(self.config)
        config["execution"].update(worker_count=2, worker_index=1, preparation_worker_index=0)
        ctx = self.context("RLMutation", config=config)
        manager = NativeAssetManager(ctx)
        job = base_job(config, self.subject.base_identity, block=1)
        with self.assertRaises(PendingNativeArtifact) as caught:
            manager.ensure(job)
        self.assertIn("preparation worker", str(caught.exception))
        self.assertFalse((manager.root / job["training_instance_id"]).exists())
        ctx.close()

    def test_first_block_gate_covers_every_learning_family_but_allows_exact_reuse(self):
        config = deepcopy(self.config)
        config["native_learning"].update(origin_kind="from_start", allow_new_learning=True,
            allowed_job_families=["foracle_reward_variation", "alphatest_continuation"],
            steps=4, max_updates=1, max_new_jobs_this_invocation=20,
            blocks_this_invocation=[1])
        ctx = self.context("F-Oracle", config=config)
        manager = NativeAssetManager(ctx)
        for family in ("foracle_reward_variation", "alphatest_continuation"):
            missing = base_job(config, self.subject.base_identity, block=2, family=family)
            with self.assertRaises(PendingNativeArtifact) as caught:
                manager.ensure(missing)
            self.assertIn("invocation selection", str(caught.exception))
            self.assertFalse((manager.root / missing["training_instance_id"]).exists())
        self.assertEqual(self.subject.learning_calls, [])
        # A previously completed block is an immutable dependency, so selecting
        # block one cannot force its retraining or make it unavailable.
        config["native_learning"]["blocks_this_invocation"] = [2]
        completed = NativeAssetManager(ctx).ensure(missing)
        config["native_learning"]["blocks_this_invocation"] = [1]
        reused = NativeAssetManager(ctx).ensure(missing)
        self.assertTrue(reused["reused"])
        self.assertEqual(reused["training_instance_id"], completed["training_instance_id"])
        self.assertEqual(len(self.subject.learning_calls), 1)
        ctx.close()

    def test_native_origin_manifest_content_controls_identity_not_location(self):
        manifest_a = self.root / "learner_a.json"
        manifest_b = self.root / "learner_b.json"
        value = {"checkpoint_dir": "/fixture/source/checkpoint", "model_id": "fixture_model",
                 "files": [{"path": "/fixture/source/checkpoint/agent.pkl", "sha256": "a" * 64}]}
        manifest_a.write_text(json.dumps(value))
        manifest_b.write_text(json.dumps(value, indent=2))
        config = deepcopy(self.config)
        config["native_learning"].update(source_training_manifest=str(manifest_a),
                                         replay_manifest={"directory": "/fixture/replay", "files": []})
        first = base_job(config, self.subject.base_identity, block=1)
        config["native_learning"]["source_training_manifest"] = str(manifest_b)
        relocated = base_job(config, self.subject.base_identity, block=1)
        self.assertEqual(first["training_instance_id"], relocated["training_instance_id"])
        value["files"][0]["sha256"] = "b" * 64
        manifest_b.write_text(json.dumps(value))
        changed = base_job(config, self.subject.base_identity, block=1)
        self.assertNotEqual(first["training_instance_id"], changed["training_instance_id"])

    def test_fs_production_context_preserves_property_evidence(self):
        ctx = self.context("FS")
        native.run_framework(ctx)
        ctx.close()
        self.assertEqual(ctx.journal.status, "completed")
        properties = [row for row in ctx.journal.decisions if row.get("claim") == "formal_problem_domain_property"]
        self.assertEqual(len(properties), 3)
        self.assertTrue(all(row["native_alarm"] is False for row in properties))
        self.assertTrue(all(row["properties"]["initial_not_terminal"] for row in properties))

    def test_native_population_jobs_are_not_ten_duplicate_training_populations(self):
        planned = jobs(self.config, {"model_id": "DEVELOPMENT_NATIVE_BASE"})
        for name in ("F-Oracle", "AlphaTest", "RLMutation", "μPRL", "CUSUM-RL"):
            selected = [job for job in planned if job["framework"] == name]
            self.assertEqual(len(selected), 1, name + " duplicates one shared population/dataset across tester reps")
        self.assertEqual(len([job for job in planned if job["framework"] == "AdaStop"]),
                         10 * len(self.config["conditions"]))

    def test_native_mixed_subject_rate_is_not_a_common_episode_failure_rate(self):
        ctx = self.context("RLMutation")
        receipt = {"training_instance_id": "training_A", "staged_manifest": {
            "artifact_id": "training_A", "model_id": "TENSOR_A", "development_fixture": True}}
        ctx.evaluate({"world_seed": 0}, key="original", role="native_mutation_original", subject="clean")
        ctx.evaluate({"world_seed": 0}, key="mutant", role="native_mutation_mutant", subject=receipt)
        ctx.set_status("pending_prerequisite", "fixture population incomplete")
        ctx.close()
        run = read_runs(self.config, reps=[1])[0]
        metrics = summarize_run(run, self.config)
        self.assertFalse(metrics["common_comparison_eligible"])
        self.assertIsNone(metrics["failure_rate"])
        self.assertIn("native", metrics["failure_rate_reason"])

    def test_review_keeps_native_roles_and_claim_matched_fpr_and_is_read_only(self):
        adastop = self.context("AdaStop")
        native.run_framework(adastop)
        adastop.close()
        ctx = self.context("RLMutation")
        receipt = {"training_instance_id": "training_A", "staged_manifest": {
            "artifact_id": "training_A", "model_id": "TENSOR_A", "development_fixture": True}}
        ctx.evaluate({"world_seed": 0}, key="original", role="native_mutation_original", subject="clean")
        ctx.evaluate({"world_seed": 0}, key="mutant", role="native_mutation_mutant", subject=receipt)
        native._decision(ctx, "unknown_truth", claim="fixture_unknown_claim",
                         unit="independent_training_population", native_alarm=True, status="inconclusive")
        ctx.set_status("pending_prerequisite", "fixture population incomplete")
        ctx.close()
        before = {str(path): path.read_bytes() for path in paths(self.config)["runs"].glob("rep_*/*/HEAD.json")}
        with redirect_stdout(io.StringIO()):
            result = review(self.config, reps=[1], sample_traces=2)
        directory = Path(result["review_html"]).parent
        with (directory / "claim_specific_false_positives_rep_01.csv").open(encoding="utf-8-sig") as stream:
            false_positives = list(csv.DictReader(stream))
        known = next(row for row in false_positives if row["framework"] == "AdaStop")
        unknown = next(row for row in false_positives if row["claim"] == "fixture_unknown_claim")
        self.assertEqual(int(known["fpr_denominator"]), 1)
        self.assertEqual(int(unknown["fpr_denominator"]), 0)
        self.assertEqual(int(unknown["unknown"]), 1)
        self.assertEqual(unknown["fpr"], "")
        with (directory / "native_outcomes_by_subject_role_rep_01.csv").open(encoding="utf-8-sig") as stream:
            native_outcomes = list(csv.DictReader(stream))
        self.assertEqual(len(native_outcomes), 2)
        by_role = {row["role"]: row for row in native_outcomes}
        self.assertEqual(float(by_role["native_mutation_original"]["descriptive_task_failure_rate"]), 0.)
        self.assertEqual(float(by_role["native_mutation_mutant"]["descriptive_task_failure_rate"]), 1.)
        after = {str(path): path.read_bytes() for path in paths(self.config)["runs"].glob("rep_*/*/HEAD.json")}
        self.assertEqual(before, after)
        self.assertEqual(self.subject.learning_calls, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
