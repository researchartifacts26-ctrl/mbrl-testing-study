"""Evidence/recovery invariants, using explicit development fixtures only."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from crafter_revision.config import DEFAULT, scientific_config
from crafter_revision.util import EvidenceError, digest, write_json
from crafter_revision.persistence import Journal, ArtifactStore, export_completed_runs, import_completed_export
from crafter_revision.runtime import RuntimeContext
from crafter_revision.oracles import external_oracle, apfd, matched_fault_truth
from crafter_revision.staging import inventory, stage_inference
from crafter_revision.analysis import exact_independent_test, holm, summarize_run, review, inferential_analysis, completion_table


class FixtureSubject:
    model_id = "development_fixture_model"
    identity = {"model_id": model_id, "development_fixture": True}
    base_staged_manifest = {"development_fixture": True}
    staged_manifest = base_staged_manifest
    def synchronize(self): pass


def fixture_runner(subject, case, config, condition, trace_path, on_step):
    seed = case["world_seed"]
    actions = np.asarray([1, 2, 5], dtype=np.int32)
    np.savez_compressed(trace_path, actions=actions, rewards=np.asarray([0, 0, 1], float),
                        observations=np.zeros((4, 64, 64, 3), dtype=np.uint8),
                        state_fingerprints=np.asarray(["a", "b", "c", str(seed)]),
                        semantic_state_features=np.zeros((4, 8), dtype=float))
    on_step({"step": 3})
    success = seed % 2 == 0
    return {"valid": True, "oracle_eligible": True, "failure": not success,
            "failure_types": [] if success else ["no_achievement"], "return": float(success),
            "length": 3, "achievements": {"collect_wood": int(success)}, "truncated": True,
            "process_error": None, "activation": {}, "environment_id": "fixture_env",
            "cost": {"environment_steps": 3}, "action_sequence_hash": digest(actions.tolist())}


class RuntimeEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.cfg = deepcopy(DEFAULT)
        self.cfg.update(project_root=str(self.root / "results"), local_work_root=str(self.root / "local"),
                        development_fixture=True)
        self.identity = {"framework": "QD-Testing", "condition": "clean", "tester_rep": 1,
                         "model_id": FixtureSubject.model_id, "scientific_config_id": digest(scientific_config(self.cfg)),
                         "output_unit": "development_fixture"}
        self.job = {"framework": "QD-Testing", "condition": "clean", "tester_rep": 1,
                    "identity": self.identity, "job_id": digest(self.identity)}
    def tearDown(self): self.temp.cleanup()
    def context(self):
        return RuntimeContext(self.cfg, self.job, FixtureSubject(), lambda **kw: None,
                              episode_runner=fixture_runner)

    def test_completed_execution_reused_after_lost_algorithm_advance(self):
        first = self.context()
        first.checkpoint({"cursor": 0, "pending": {"world_seed": 42}})
        row = first.evaluate({"world_seed": 42}, key="candidate_0")
        resumed = self.context()
        same = resumed.evaluate({"world_seed": 42}, key="candidate_0")
        self.assertEqual(row, same)
        self.assertEqual(len(resumed.journal.attempts), 1)
        self.assertEqual(resumed.journal.state["cursor"], 0)
        resumed.checkpoint({"cursor": 1})
        resumed.set_status("completed"); resumed.close()

    def test_changed_case_under_same_key_is_rejected(self):
        ctx = self.context(); ctx.evaluate({"world_seed": 4}, key="one")
        with self.assertRaises(EvidenceError): ctx.evaluate({"world_seed": 5}, key="one")
        ctx.close()

    def test_interrupted_attempt_charged_and_not_agent_failure(self):
        first = self.context()
        first.journal.append("execution_started", {"attempt_id": "lost", "request_key": "pending", "physical_index": 1})
        write_json(first.directory / "active_attempt.json", {"attempt_id": "lost", "completed_steps": 14, "elapsed_seconds": 3.5})
        resumed = self.context()
        self.assertEqual(resumed.remaining, 499)
        self.assertTrue(resumed.journal.attempts["lost"]["interrupted"])
        self.assertFalse(resumed.journal.attempts["lost"]["recovery_evidence"]["agent_failure"])
        self.assertEqual(resumed.journal.attempts["lost"]["recovery_evidence"]["observed_steps_lower_bound"], 14)
        resumed.close()

    def test_competing_writer_rejected(self):
        a = Journal(self.root / "j", {"x": 1}); b = Journal(self.root / "j", {"x": 1})
        a.append("status", {"status": "running"})
        with self.assertRaises(EvidenceError): b.append("status", {"status": "completed"})

    def test_cost_and_censored_no_failure_and_read_only_review(self):
        ctx = self.context(); ctx.evaluate({"world_seed": 4}, key="one")
        ctx.checkpoint({"cursor": 1}); ctx.set_status("completed"); ctx.close()
        before = file_bytes = (ctx.directory / "HEAD.json").read_bytes()
        result = review(self.cfg, reps=[1])
        self.assertTrue(Path(result["diagnostic_zip"]).is_file())
        self.assertEqual(before, (ctx.directory / "HEAD.json").read_bytes())
        run = {"identity": self.identity, "journal": ctx.journal, "rows": [r["result"] for r in ctx.journal.requests.values()], "run_id": ctx.run_id}
        metrics = summarize_run(run, self.cfg)
        self.assertTrue(metrics["ttf_censored"])
        self.assertIsNone(metrics["first_failure_physical_execution"])
        self.assertIsNone(metrics["APFD"])
        self.assertTrue(metrics["timing_complete"])

    def test_case_identity_excludes_cache_location_and_reuse_timing(self):
        a = {"artifact_id": "fit1", "identity": {"seed": 4}, "path": "/first", "reused": False, "preparation_seconds": 7}
        b = {**a, "path": "/second", "reused": True, "preparation_seconds": 0}
        ctx = self.context(); one = ctx.evaluate({"world_seed": 2}, key="same", metadata={"fit": a})
        two = ctx.evaluate({"world_seed": 2}, key="same", metadata={"fit": b})
        self.assertEqual(one["episode_id"], two["episode_id"])
        ctx.close()

    def test_hardware_and_worker_do_not_change_scientific_settings(self):
        a = deepcopy(self.cfg); b = deepcopy(a)
        b["runtime_hardware"] = {"gpu": "different"}; b["execution"]["worker_id"] = "other"
        self.assertEqual(scientific_config(a), scientific_config(b))
        b["episode"]["max_steps"] = 300
        self.assertNotEqual(scientific_config(a), scientific_config(b))

    def test_valid_comparison_controls_are_not_invalid_executions(self):
        ctx = self.context()
        ctx.evaluate({"world_seed": 5}, key="control", subject="clean")
        ctx.evaluate({"world_seed": 4}, key="tested")
        ctx.set_status("completed"); ctx.close()
        run = {"identity": self.identity, "journal": ctx.journal,
               "rows": [r["result"] for r in ctx.journal.requests.values()], "run_id": ctx.run_id}
        summary = summarize_run(run, self.cfg)
        self.assertEqual(summary["comparison_control_episodes"], 1)
        self.assertEqual(summary["eligible_task_episodes"], 1)
        self.assertEqual(summary["failure_rate"], 0)
        self.assertEqual(summary["invalid_or_incomplete_episodes"], 0)
        self.assertEqual(summary["invalid_execution_rate"], 0)

    def test_completed_result_export_merge_is_verified_and_idempotent(self):
        ctx = self.context()
        ctx.evaluate({"world_seed": 4}, key="one")
        ctx.set_status("completed"); ctx.close()
        bundle = self.root / "completed_export"
        exported = export_completed_runs(self.cfg, bundle, reps=[1])
        destination = self.root / "other_account_task"
        first = import_completed_export(bundle, destination)
        second = import_completed_export(bundle, destination)
        self.assertEqual(first, second)
        self.assertEqual(first["imported_export_id"], exported["export_id"])
        head_path = next((destination / "runs/rep_01").glob("*/HEAD.json"))
        head = json.loads(head_path.read_text())
        imported = Journal(head_path.parent, head["identity"], read_only=True)
        self.assertEqual(imported.head_hash, ctx.journal.head_hash)
        # A corrupt bundle is rejected before any destination file is written.
        trace = next(bundle.rglob("*.npz"))
        trace.write_bytes(b"changed")
        clean_destination = self.root / "rejected_import"
        with self.assertRaises(EvidenceError):
            import_completed_export(bundle, clean_destination)
        self.assertFalse(clean_destination.exists())

    def test_prepared_artifact_same_size_corruption_is_rejected_after_recovery(self):
        store = ArtifactStore(self.root / "artifacts")
        def builder(path):
            (path / "model.bin").write_bytes(b"real")
            return {"development_fixture": True}
        artifact = store.prepare("fixture_fit", {"seed": 2}, builder)
        store.prepare("fixture_fit", {"seed": 2}, builder)
        (Path(artifact["path"]) / "model.bin").write_bytes(b"fake")
        from crafter_revision.persistence import _VERIFIED_ARTIFACT_FILES
        _VERIFIED_ARTIFACT_FILES.clear()
        with self.assertRaises(EvidenceError):
            ArtifactStore(self.root / "artifacts").prepare("fixture_fit", {"seed": 2}, builder)

    def test_compact_snapshot_reads_only_new_raw_commits_and_preserves_chain(self):
        journal = Journal(self.root / "snapshot_journal", {"development_fixture": True})
        journal.append("status", {"status": "running"})
        journal.checkpoint({"cursor": 1}, {"fixture_rng": 4})
        snapshot = journal.publish_snapshot()
        journal.checkpoint({"cursor": 2}, {"fixture_rng": 5})
        raw_reads = []
        original = Journal._read_commit
        def tracked(instance, index):
            raw_reads.append(index)
            return original(instance, index)
        with patch.object(Journal, "_read_commit", tracked):
            recovered = Journal(journal.directory, journal.identity, read_only=True)
        self.assertEqual(raw_reads, [snapshot["next_index"]])
        self.assertEqual(recovered.state, {"cursor": 2})
        self.assertEqual(recovered.head_hash, journal.head_hash)
        self.assertTrue(recovered.snapshot_recovery["used"])

    def test_snapshot_corruption_uses_previous_copy_and_raw_commits_remain(self):
        journal = Journal(self.root / "snapshot_fallback", {"development_fixture": True})
        for cursor in range(3):
            journal.checkpoint({"cursor": cursor}, {"fixture_rng": cursor})
            journal.publish_snapshot()
        current = json.loads((journal.directory / "SNAPSHOT.json").read_text())
        (journal.directory / current["path"]).write_bytes(b"damaged snapshot")
        recovered = Journal(journal.directory, journal.identity, read_only=True)
        self.assertEqual(recovered.head_hash, journal.head_hash)
        self.assertEqual(recovered.state, {"cursor": 2})
        self.assertTrue(recovered.snapshot_recovery["used"])
        self.assertTrue(recovered.snapshot_recovery["fallback_errors"])
        self.assertEqual(len(list((journal.directory / "snapshots").glob("*.json.gz"))), 2)
        self.assertEqual(len(list((journal.directory / "commits").rglob("*.json.gz"))), 3)

    def test_malformed_snapshot_pointer_does_not_block_recovered_publication(self):
        journal = Journal(self.root / "broken_pointer", {"development_fixture": True})
        for cursor in range(3):
            journal.checkpoint({"cursor": cursor}, {"fixture_rng": cursor})
            journal.publish_snapshot()
        (journal.directory / "SNAPSHOT.json").write_text('{invalid json')
        recovered = Journal(journal.directory, journal.identity)
        self.assertEqual(recovered.state, {"cursor": 2})
        recovered.checkpoint({"cursor": 3}, {"fixture_rng": 3})
        recovered.publish_snapshot()
        again = Journal(journal.directory, journal.identity, read_only=True)
        self.assertEqual(again.state, {"cursor": 3})
        self.assertEqual(again.head_hash, recovered.head_hash)


class OracleAndStatisticsTests(unittest.TestCase):
    def test_clean_positive_and_invalid_endpoint_truth(self):
        spec = DEFAULT["oracle"]
        base = {"valid": True, "endpoint_reached": True, "achievements": {"wood": 1},
                "health": 3, "length": 540, "last_new_achievement_step": 530, "return": 4}
        self.assertFalse(external_oracle(base, spec)["failure"])
        self.assertTrue(external_oracle({**base, "health": 0}, spec)["failure"])
        self.assertTrue(external_oracle({**base, "achievements": {"wood": 0}}, spec)["failure"])
        self.assertIsNone(external_oracle({**base, "process_error": {"message": "lost runtime"}}, spec)["failure"])
        self.assertIsNone(external_oracle({**base, "oracle_eligible": False}, spec)["failure"])

    def test_fault_truth_requires_effect_and_replay(self):
        clean = {"episode_id": "c", "oracle_eligible": True, "failure": False, "action_sequence_hash": "a"}
        fault = {"episode_id": "f", "oracle_eligible": True, "failure": True,
                 "activation": {"injection_applied": True, "numerically_effective": True}, "action_sequence_hash": "b"}
        self.assertIsNone(matched_fault_truth(clean, fault)["induced_failure"])
        self.assertTrue(matched_fault_truth(clean, fault, replay_verified=True)["induced_failure"])
        fault["activation"]["numerically_effective"] = False
        self.assertEqual(matched_fault_truth(clean, fault, replay_verified=True)["classification"], "numerically_ineffective")

    def test_apfd_fixed_catalogue_and_cost_units(self):
        m = [[1, 0, 0], [1, 1, 0]]
        self.assertAlmostEqual(apfd(m)["value"], (1.5 + .5) / 6)
        self.assertAlmostEqual(apfd(m, costs=[2, 8])["value"], apfd(m, costs=[2000, 8000])["value"])
        with self.assertRaises(EvidenceError): apfd(m, costs=[0, 2])

    def test_exact_test_and_full_multiplicity_family(self):
        self.assertEqual(exact_independent_test([1, 1], [1, 1])["p_value"], 1)
        self.assertAlmostEqual(exact_independent_test([0, 0], [1, 1])["p_value"], 2 / 6)
        self.assertEqual(holm([.01, None, .04]), [.03, None, .08])

    def test_final_groups_ignore_pending_history_but_reject_duplicate_completions(self):
        cfg = deepcopy(DEFAULT)
        cfg["statistics"]["primary_metrics"] = ["failure_rate"]
        metrics = [{"run_id": f"completed-{rep}", "framework": "QD-Testing", "condition": "clean",
                    "tester_rep": rep, "model_id": "fixed", "scientific_config_id": "fixed-config",
                    "common_comparison_eligible": True, "status": "completed", "failure_rate": rep / 20,
                    "marginal_testing_seconds": rep + 1., "semantic_failure_group_count": rep,
                    "committed_episodes": 10, "native_decisions": 0, "timing_complete": True}
                   for rep in cfg["repetitions"]]
        pending = {**metrics[0], "run_id": "old-missing-history", "status": "pending_prerequisite"}
        outcome = inferential_analysis(metrics + [pending], cfg, selected_reps=cfg["repetitions"])
        group = next(r for r in outcome["summaries"] if r["framework"] == "QD-Testing" and r["condition"] == "clean" and r["metric"] == "failure_rate")
        self.assertEqual(group["n"], 10)
        self.assertIsNotNone(group["mean"])
        second_complete = {**metrics[0], "run_id": "different-complete-identity"}
        outcome = inferential_analysis(metrics + [second_complete], cfg, selected_reps=cfg["repetitions"])
        group = next(r for r in outcome["summaries"] if r["framework"] == "QD-Testing" and r["condition"] == "clean" and r["metric"] == "failure_rate")
        self.assertIsNone(group["mean"])
        row = next(r for r in completion_table(cfg, metrics + [second_complete], [1]) if r["framework"] == "QD-Testing" and r["condition"] == "clean")
        self.assertEqual(row["status"], "ambiguous_multiple_completed_identities")


class StagingTests(unittest.TestCase):
    def test_only_checkpoint_config_and_small_metadata_staged(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root); source = root / "agents/dreamerv3/crafter"; source.mkdir(parents=True)
            archive = source / "crafter_full_complete.zip"
            with zipfile.ZipFile(archive, "w") as out:
                out.writestr("crafter_full/config.yaml", "seed: 1\n")
                out.writestr("crafter_full/ckpt/100/agent.pkl", b"fixture not a checkpoint")
                out.writestr("crafter_full/ckpt/100/done", b"")
                out.writestr("crafter_full/replay/large.bin", b"not needed")
                out.writestr("crafter_full/ckpt/100/replay.pkl", b"not needed")
            cfg = deepcopy(DEFAULT); cfg["source"]["agents_root"] = str(root / "agents")
            cfg["project_root"] = str(root / "results")
            inv = inventory(cfg, root / "metadata")
            manifest = stage_inference(inv, cfg, root / "local")
            names = {Path(f["path"]).name for f in manifest["files"]}
            self.assertEqual(names, {"config.yaml", "agent.pkl", "done"})
            self.assertEqual(manifest["selection"]["excluded_files"], 2)
            again = stage_inference(inv, cfg, root / "local")
            self.assertEqual(manifest, again)


if __name__ == "__main__": unittest.main(verbosity=2)
