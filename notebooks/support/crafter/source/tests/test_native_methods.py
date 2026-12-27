"""Development fixtures only: no user's checkpoint is loaded by this suite."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import hashlib
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from crafter_revision import native
from crafter_revision.native_assets import base_job, digest, NativeAssetManager, PendingNativeArtifact
from crafter_revision.fs_evidence import capture_initial_episode_status, initial_trace_fields
from crafter_revision.native_stats import (SequentialPermutation, conditional_boundaries,
    compliance_series, fuzzy_membership, fuzzy_trend, linear_cusum,
    paired_binary_evidence, source_gaussian_glm)


class FixtureContext:
    """Real adaptive mechanics over deterministic synthetic traces, never production evidence."""
    def __init__(self, directory, framework="AdaStop", condition="clean", config=None):
        self.config = {"master_seed": 81, "episode": {"max_steps": 4},
                       "development_fixture": True, "frameworks": {framework: {}},
                       "native_learning": {"training_blocks": 2},
                       "oracle": {"minimum_distinct_achievements": 1}}
        if config:
            self.config.update(config)
        self.framework, self.condition, self.rep = framework, condition, 1
        self.run_id, self.model_id = "fixture_run", "fixture_model"
        self.workdir = self.artifacts = Path(directory)
        self.rng = np.random.default_rng(81)
        self.subject = SimpleNamespace(identity={"model_id": "fixture_model", "source_commit": "fixture",
            "effective_config": {"agent": {"horizon": 333, "imag_loss": {"actent": .0003},
                                             "slowvalue": {"rate": .02, "every": 1}}}})
        self.rows, self.decisions, self.saved, self.traces = {}, {}, {}, {}
        self.status, self.reason = "new", None
        self.interrupt_after = None
        self.cap = 100000
        self.session_budget = {"new_learning_jobs": 0}

    @property
    def remaining(self):
        return self.cap - len(self.rows)

    @property
    def exhausted(self):
        return self.remaining <= 0

    def heartbeat(self, **kwargs):
        pass

    def set_status(self, status, reason=None):
        self.status, self.reason = status, reason

    def checkpoint(self, state, **kwargs):
        self.saved = deepcopy(state)
        json.dumps(self.saved, allow_nan=False)

    def emit_decision(self, value):
        json.dumps(value, allow_nan=False)
        key = value["decision_id"]
        if key in self.decisions and self.decisions[key] != value:
            raise AssertionError("Conflicting decision")
        self.decisions[key] = deepcopy(value)

    def evaluate(self, case, *, key, role="search", parent_id=None, metadata=None, subject=None):
        if key in self.rows:
            return deepcopy(self.rows[key])
        if self.interrupt_after is not None and len(self.rows) >= self.interrupt_after:
            raise InterruptedError("deliberate development interruption")
        is_mutant = isinstance(subject, dict) and bool(subject.get("scientific_identity", {}).get("operators"))
        seed = int(case["world_seed"])
        failed = is_mutant and seed % 4 < 2
        value = seed % 1000 / 100. - (5 if failed else 0)
        image = np.zeros((5, 8, 8, 3), dtype=np.uint8)
        image[:] = np.asarray([seed % 256, (seed // 256) % 256, (seed // 65536) % 256], np.uint8)
        trace = {"observations": image, "actions": np.ones(4, dtype=np.int32),
                 "proposed_actions": np.ones(4, dtype=np.int32),
                 "rewards": np.full(4, value / 4), "terminated": np.asarray([False, False, False, True]),
                 **initial_trace_fields(capture_initial_episode_status(9, 0, 10000)),
                 "health": np.asarray([9,9,9,9,4 if failed else 9]),
                 "action_probabilities": np.full((4, 17), 1 / 17)}
        eid = digest([key, case])
        self.traces[eid] = trace
        result = {"episode_id": eid, "case_id": digest(case), "case": deepcopy(case),
                  "oracle_eligible": True, "valid": True, "process_error": None,
                  "return": float(value), "failure": bool(failed), "length": 4,
                  "failure_types": ["death"] if failed else [],
                  "achievements": {"collect_wood": 0 if failed else 1},
                  "development_fixture": True}
        self.rows[key] = deepcopy(result)
        return result

    def load_trace(self, row):
        return deepcopy(self.traces[row["episode_id"]])

    def reference_dataset(self, split, condition_specific=True):
        rows = [self.evaluate({"world_seed": i * 991 + 1, "agent_seed": i, "max_steps": 4,
                               "action_prefix": []}, key=f"reference/{split}/{i}") for i in range(24)]
        return {"dataset_id": split, "rows": rows}


class StatisticalTests(unittest.TestCase):
    def test_learning_epoch_identity_and_corruption_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trace = root / "epoch.npz"
            np.savez_compressed(trace, states=np.asarray([[0.], [1.]]), actions=np.asarray([1, 2]))
            policy = {"kind": "development_integrity_fixture", "policy_id": "fixture_policy"}
            manifest = {"training_instance_id": "fixture_learning_instance", "reward_policy": policy,
                "epochs": [{"path": trace.name, "complete": True, "size_bytes": trace.stat().st_size,
                            "sha256": hashlib.sha256(trace.read_bytes()).hexdigest()}]}
            path = root / "learning_trace_manifest.json"
            path.write_text(json.dumps(manifest))
            receipt = {"training_instance_id": "fixture_learning_instance",
                "artifact_directory": str(root), "learning_trace_manifest": path.name,
                "learning_trace_manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "scientific_identity": {"reward_policy": policy}}
            self.assertEqual(native._learning_epochs(receipt)[0]["actions"], [1, 2])
            np.savez_compressed(trace, states=np.asarray([[0.], [1.]]), actions=np.asarray([2, 1]))
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                native._learning_epochs(receipt)
            manifest["training_instance_id"] = "different_fixture_instance"
            path.write_text(json.dumps(manifest))
            receipt["learning_trace_manifest_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, "different training instance"):
                native._learning_epochs(receipt)

    def test_actual_backend_fuzzy_rewards_and_features_match_analysis(self):
        from crafter_revision.native_backend import fuzzy_reward
        from crafter_revision.environment import image_block_features
        image = np.random.default_rng(2).integers(0, 256, (64, 64, 3), dtype=np.uint8)
        np.testing.assert_allclose(native.image_features(image)[0], image_block_features(image))
        policy = {"reference_states": [[0.], [2.]], "intended_actions": [1, 2],
                  "feature_scale": [1.], "minimum_reference_separation": 2.,
                  "reward_min": -1., "reward_max": 0.}
        for state, action in [([0.], 0), ([.5], 1), ([3.1], 2)]:
            mu = fuzzy_membership([state], [action], policy)[2][0]
            self.assertAlmostEqual(fuzzy_reward(policy, state, action), -1. + mu)

    def test_adastop_spending_and_state_replay(self):
        a = SequentialPermutation(3, 3, 199, .05, 9)
        result = a.add_block([[0, 0, 0], [0, 0, 0]])
        self.assertFalse(result["stages"][0]["rejected"])
        state = a.state_dict()
        b = SequentialPermutation(3, 3, 199, .05, 9)
        b.load_state(state)
        scores = [[1, 1, 1], [0, 0, 0]]
        self.assertEqual(a.add_block(scores), b.add_block(scores))
        paths = np.random.default_rng(9).normal(size=(1000, 5))
        self.assertLessEqual(conditional_boundaries(np.abs(paths), .05, 5)["total_spent"], .05 + 1e-15)

    def test_fuzzy_reference_support_and_algorithm2_filter(self):
        policy = {"reference_states": [[0.], [2.]], "intended_actions": [1, 2],
                  "feature_scale": [1.], "minimum_reference_separation": 2.}
        state_mu, action_mu, combined = fuzzy_membership([[0.], [.5], [3.1]], [0, 1, 2], policy)
        np.testing.assert_allclose(state_mu, [1, .5, 0])
        np.testing.assert_allclose(combined, [0, .5, 0])
        series, support = compliance_series([{"states": [[0.], [.5], [3.1]], "actions": [0, 1, 2]}], policy)
        self.assertEqual(series, [.25])
        self.assertEqual(support[0]["selected_steps"], 2)
        self.assertFalse(fuzzy_trend([1, .9, .8, .7, .6, .5], 2)["passes"])

    def test_source_and_paired_killing_separate(self):
        evidence = paired_binary_evidence([False] * 30, [True] * 15 + [False] * 15)
        self.assertTrue(evidence["source_fisher_killed"])
        self.assertTrue(evidence["paired_mcnemar_killed"])
        improved = paired_binary_evidence([True] * 30, [False] * 30)
        self.assertTrue(improved["original_weaker_excluded"])
        undefined = source_gaussian_glm([1, 1], [0, 0])
        self.assertIsNone(undefined["native_killed"])

    def test_cusum_support_failure_is_inconclusive(self):
        data = {"features": np.ones((40, 2)), "next_features": np.ones((40, 2)),
                "actions": np.zeros(40, int), "rewards": np.arange(40) % 2,
                "terminated": np.zeros(40, bool), "time_index": np.arange(40),
                "n_actions": 2, "evaluation_features": np.ones((5, 2)),
                "markov_state_verified": True}
        result = linear_cusum(data, {"split_fractions": [.5], "bootstrap_samples": 99}, 1)
        self.assertEqual(result["status"], "inconclusive")
        self.assertIsNone(result["p_value"])

    def test_cusum_identified_positive_control_and_bootstrap_resume(self):
        rng = np.random.default_rng(71)
        x = np.column_stack((np.ones(400), rng.normal(size=400)))
        actions = rng.integers(0, 2, 400)
        rewards = .2 + actions + .1 * x[:, 1] + rng.normal(0, .2, 400)
        rewards[200:] += 2.
        data = {"features": x, "next_features": x.copy(), "actions": actions,
                "rewards": rewards, "terminated": np.ones(400, bool),
                "time_index": np.arange(400), "n_actions": 2,
                "evaluation_features": np.column_stack((np.ones(5), np.linspace(-1, 1, 5))),
                "markov_state_verified": True}
        settings = {"split_fractions": [.25, .5, .75], "bootstrap_samples": 199}
        expected = linear_cusum(data, settings, 89)
        self.assertEqual(expected["status"], "completed")
        self.assertLess(expected["p_value"], .05)
        saved = {}
        def interrupt(checkpoint):
            saved.update(deepcopy(checkpoint))
            raise InterruptedError("development interruption after committed multiplier batch")
        with self.assertRaises(InterruptedError):
            linear_cusum(data, settings, 89, save_bootstrap=interrupt)
        resumed = linear_cusum(data, settings, 89, checkpoint=saved)
        self.assertEqual(expected, resumed)

    def test_predictor_actually_fits_and_one_class_is_not_fabricated(self):
        x = np.tile(np.asarray([[-2., -1], [2., 1.]]), (20, 1))
        y = np.tile([0, 1], 20)
        model = native.fit_failure_predictor(x, y, seed=1, epochs=100, learning_rate=.05)
        self.assertLess(model["cross_entropy_final"], model["cross_entropy_initial"])
        p = native.predict_failure(model, x[:2])
        self.assertLess(p[0], p[1])
        model = native.fit_failure_predictor(x, np.zeros(40), seed=1)
        self.assertEqual(model["status"], "inconclusive")


class NativePipelineTests(unittest.TestCase):
    @staticmethod
    def fixture_asset(manager, job):
        policy = job.get("reward_policy")
        receipt = {"status": "completed", "development_fixture": True,
                   "training_instance_id": job["training_instance_id"],
                   "scientific_identity": job["scientific_identity"],
                   "staged_manifest": {"development_fixture": True},
                   "origin_kind": job["origin_kind"], "exposure_window": job["exposure_window"],
                   "optimizer_updates": 10, "training_cases": [
                       {"world_seed": 10000 * job["independent_block"] + i, "agent_seed": i,
                        "max_steps": 4, "action_prefix": []} for i in range(40)]}
        if policy:
            receipt["learning_epochs"] = [
                {"states": policy["reference_states"], "actions": policy["intended_actions"]}
                for _ in range(8)]
        return receipt

    def test_adastop_interruption_does_not_repeat_committed_executions(self):
        with tempfile.TemporaryDirectory() as directory:
            baseline = FixtureContext(directory)
            baseline.config["frameworks"]["AdaStop"] = {"score_budget": 24, "scores_per_arm_per_look": 3, "permutations": 199}
            native.run_framework(baseline)
            resumed = FixtureContext(directory)
            resumed.config = deepcopy(baseline.config)
            resumed.interrupt_after = 8
            with self.assertRaises(InterruptedError):
                native.run_framework(resumed)
            resumed.interrupt_after = None
            native.run_framework(resumed, resumed.saved)
            self.assertEqual(baseline.rows, resumed.rows)
            self.assertEqual(baseline.decisions, resumed.decisions)
            self.assertEqual(len(resumed.rows), 24)

    def test_fs_real_trace_domain_properties_have_separate_verdicts(self):
        with tempfile.TemporaryDirectory() as directory:
            ctx = FixtureContext(directory, "FS")
            ctx.config["frameworks"]["FS"] = {"property_episodes": 3}
            state = native.run_framework(ctx)
            self.assertEqual(ctx.status, "completed")
            self.assertEqual(len(state["properties"]), 3)
            self.assertTrue(all(all(value is True for value in row["properties"].values())
                                for row in state["properties"]))

    def test_training_identity_reuse_and_no_hidden_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            ctx = FixtureContext(directory, "RLMutation")
            a = base_job(ctx.config, ctx.subject.identity, block=1, family="RLMutation")
            b = base_job(ctx.config, ctx.subject.identity, block=1, family="muPRL")
            self.assertEqual(a["training_instance_id"], b["training_instance_id"])
            c = base_job(ctx.config, ctx.subject.identity, block=2)
            self.assertNotEqual(a["training_instance_id"], c["training_instance_id"])
            with self.assertRaises(PendingNativeArtifact):
                NativeAssetManager(ctx).ensure(a)
            self.assertEqual(ctx.session_budget["new_learning_jobs"], 0)

    def test_native_training_missing_is_pending_not_inapplicable(self):
        with tempfile.TemporaryDirectory() as directory:
            ctx = FixtureContext(directory, "RLMutation")
            result = native.run_framework(ctx)
            self.assertEqual(result["status"], "pending_prerequisite")
            self.assertEqual(ctx.status, "pending_prerequisite")
            self.assertEqual(len(ctx.rows), 0)

    def test_foracle_full_native_trace_pipeline_on_explicit_fixture(self):
        with tempfile.TemporaryDirectory() as directory:
            ctx = FixtureContext(directory, "F-Oracle")
            ctx.config["frameworks"]["F-Oracle"] = {"intended_policies": 2, "evaluation_starts": 2,
                                                    "reference_states": 4, "window": 3}
            with patch.object(NativeAssetManager, "ensure", self.fixture_asset):
                state = native.run_framework(ctx)
            self.assertEqual(ctx.status, "completed")
            self.assertEqual(len(state["trials"]), 2)
            self.assertTrue(all(trial["trend"]["passes"] for trial in state["trials"]))

    def test_alphatest_continuation_frontier_pipeline_on_explicit_fixture(self):
        with tempfile.TemporaryDirectory() as directory:
            ctx = FixtureContext(directory, "AlphaTest")
            ctx.config["frameworks"]["AlphaTest"] = {"adaptation_restarts": 2, "evaluation_starts": 2,
                "multiplier_evaluation_starts": 2, "max_search_points": 4, "grid_size": 5}
            with patch.object(NativeAssetManager, "ensure", self.fixture_asset):
                state = native.run_framework(ctx)
            self.assertEqual(ctx.status, "completed")
            self.assertGreater(len(state["points"]), 1)
            self.assertGreater(sum(len(value["trials"]) for value in state["points"].values()), 0)

    def test_muprl_filter_predictor_and_both_generators_on_explicit_fixture(self):
        with tempfile.TemporaryDirectory() as directory:
            ctx = FixtureContext(directory, "μPRL")
            ctx.config["native_learning"] = {"training_blocks": 2, "blocks_this_invocation": [1, 2]}
            ctx.config["frameworks"]["μPRL"] = {"operators": [{"operator": "SEC", "value": 0.}],
                "training_replay_cases": 30, "candidate_configurations": 20,
                "test_suite_size": 10, "predictor_epochs": 10}
            with patch.object(NativeAssetManager, "ensure", self.fixture_asset):
                state = native.run_framework(ctx)
            self.assertEqual(ctx.status, "completed")
            self.assertIn("SEC", state["selected"])
            self.assertEqual(len(state["suite_results"]), 4)
            self.assertTrue(all(value["physical_candidate_probes_charged"] for value in state["suite_results"].values()))


if __name__ == "__main__":
    unittest.main()
