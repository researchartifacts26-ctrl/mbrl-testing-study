"""Bounded real learner integration, with explicitly synthetic development weights.

The shared module fixture executes exactly fifteen full 200-step Pendulum
training episodes. Its tiny network and CEM configuration are a development
profile, never a replacement for the historical production controller. Every
transition, dynamics update, persistence operation and native callback is real.
"""
from __future__ import annotations
import copy
import json
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from pets_revision.config import StudyConfig
from pets_revision.context import MethodContext
from pets_revision.persistence import CommitStore
from pets_revision.subject import EnsembleDynamics, PETSConfig, PETSSubject, planning_reward
from pets_revision.training import TrainingManager
from pets_revision import training as training_module
from pets_revision._learning_common import base_training_request
from pets_revision._learning_stats import (fuzzy_reward, rlmutation_source_test, muprl_pair_test)
from pets_revision.methods_learning import run_foracle
from pets_revision.learning_analysis import native_analysis_tables
from pets_revision.util import EvidenceError, PrerequisiteBlocked


class StopAtDurableBoundary(RuntimeError):
    pass


class RecordingHeartbeat:
    def __init__(self, stop_after=None):
        self.rows, self.durable, self.stop_after = [], 0, stop_after

    def update(self, **row):
        self.rows.append(row)
        if row.get("phase") == "native_learning" and "last_durable_commit" in row:
            self.durable += 1
            if self.durable == self.stop_after:
                raise StopAtDurableBoundary("Deliberate interruption after committed learning epoch")


def _snapshot(manager, asset, epoch=None):
    manifest = asset["manifest"]
    pointer = manifest["final_checkpoint"] if epoch is None else manifest["checkpoints"][str(epoch)]
    return pickle.loads((manager.root / asset["training_instance_id"] / pointer["path"]).read_bytes())


def _weights(asset):
    return {key: value.detach().cpu().clone() for key, value in asset["subject"].model.state_dict().items()}


@pytest.fixture(scope="module")
def real_learning(tmp_path_factory):
    root = tmp_path_factory.mktemp("bounded_learning_integration")
    cfg = StudyConfig(project_root=str(root / "revision"), local_work_root=str(root / "local"),
                      mode="validate_first", development=True, device="cpu", require_profile_for_learning=False)
    cfg.training_defaults.update(episodes=2, warmup_episodes=1, episode_len=200,
                                 train_batches_per_ep=1, batch_size=16, learning_rate=0.001)
    cfg.method_settings["F-Oracle"] = {"intended_policies": 1, "training_epochs": 1,
                                       "learner": {"warmup_episodes": 0}}
    pcfg = PETSConfig(ensemble_size=2, hidden_dim=8, horizon=2, pop_size=8, num_iters=1, elite_frac=0.25)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(193)
        model = EnsembleDynamics(4, 3, pcfg.ensemble_size, pcfg.hidden_dim)
    threads = torch.get_num_threads(); torch.set_num_threads(1)
    baseline = PETSSubject(model, pcfg, checkpoint_hash="SYNTHETIC_DEVELOPMENT_CHECKPOINT_ONLY", device="cpu")
    baseline_weights = _weights({"subject": baseline})
    source_id = "bounded_real_training_integration_fixture_v1"
    request_ctx = SimpleNamespace(config={}, study_config=cfg, clean_subject=baseline, training_block=1)
    original_request = base_training_request(request_ctx)
    calls = []
    real_rollout = training_module.rollout

    def counted_rollout(subject, start, **kwargs):
        result = real_rollout(subject, start, **kwargs)
        assert result["steps"] == 200 and result["process_error"] is None
        calls.append({"start": copy.deepcopy(start), "training_id": kwargs["metadata"]["native_training"]})
        assert len(calls) <= 15, "Bounded development-training exposure exceeded"
        return result

    patch = pytest.MonkeyPatch(); patch.setattr(training_module, "rollout", counted_rollout)
    try:
        interrupted = TrainingManager(cfg, baseline, source_id, RecordingHeartbeat(stop_after=2))
        with pytest.raises(StopAtDurableBoundary):
            interrupted.prepare(original_request, consumer="RLMutation")
        assert len(calls) == 2
        hb = RecordingHeartbeat()
        manager = TrainingManager(cfg, baseline, source_id, hb)
        original = manager.prepare(original_request, consumer="RLMutation")
        assert len(calls) == 3
        original_again = manager.prepare(original_request, consumer="μPRL")
        assert original_again["training_instance_id"] == original["training_instance_id"] and len(calls) == 3
        prefix_request = copy.deepcopy(original_request)
        prefix_request.update(episodes=1, operators=[{"operator": "NEI", "value": 1}])
        with pytest.MonkeyPatch.context() as no_resume_pickle:
            def forbidden_pickle(*args, **kwargs):
                raise AssertionError("Inference-only prefix reuse must not deserialize resume state")
            no_resume_pickle.setattr(training_module.pickle, "loads", forbidden_pickle)
            prefix = manager.prepare(prefix_request, consumer="μPRL")
        assert len(calls) == 3

        assets = {}
        for operator in ("M", "Ra"):
            request = copy.deepcopy(original_request)
            request["operators"] = [{"operator": operator, "probability": 1.0}]
            assets[operator] = manager.prepare(request, consumer="RLMutation")
        assert len(calls) == 9
        request = copy.deepcopy(original_request)
        request.update(warmup_episodes=0, episodes=3, operators=[{"operator": "SLS", "value": 0}])
        assets["SLS"] = manager.prepare(request, consumer="μPRL")

        context = MethodContext(cfg, "F-Oracle", "clean", 1, baseline, baseline, root / "fuzzy_evidence",
            identity={"source_id": source_id, "framework": "F-Oracle", "condition": "clean", "tester_rep": None,
                      "training_block": 1, "development_fixture": True}, heartbeat=hb,
            training_manager=manager, training_block=1)
        fuzzy_result = run_foracle(context)
        context.finish(fuzzy_result, status=fuzzy_result["status"])
        assets["F"] = next(a for a in manager.assets() if a["request"].get("reward_policy"))

        request = copy.deepcopy(original_request)
        request.update(warmup_episodes=0, episodes=1, loss="l1", activation="tanh", optimizer="sgd",
                       operators=[{"operator": "ILF"}, {"operator": "PAC"}, {"operator": "POC"}])
        assets["ILF_PAC_POC"] = manager.prepare(request, consumer="RLMutation")
        request = copy.deepcopy(original_request)
        request.update(warmup_episodes=0, episodes=1,
                       operators=[{"operator": "R", "probability": 1.0}, {"operator": "MSU", "probability": 1.0}])
        assets["R_MSU"] = manager.prepare(request, consumer="RLMutation")
        assert len(calls) == 15
        yield SimpleNamespace(manager=manager, config=cfg, baseline=baseline, baseline_weights=baseline_weights,
                              original=original, prefix=prefix, assets=assets, calls=calls, context=context,
                              fuzzy_result=fuzzy_result, heartbeat=hb)
    finally:
        patch.undo(); torch.set_num_threads(threads)


def test_real_interrupted_original_and_prefix_reuse_without_new_physical_epochs(real_learning):
    run = real_learning
    assert len(run.calls) == 15
    assert [row["phase"] for row in run.original["training_trace"]] == ["warmup", "learning", "learning"]
    assert len({row["episode_id"] for row in run.original["training_trace"]}) == 3
    prefix, original = run.prefix["manifest"], run.original["manifest"]
    assert prefix["prefix_reuse"]["source_training_instance_id"] == run.original["training_instance_id"]
    assert prefix["prefix_reuse"]["new_physical_training"] is False
    assert prefix["prefix_reuse"]["resume_snapshot_deserialized"] is False
    assert prefix["final_checkpoint"]["sha256"] == original["checkpoints"]["1"]["sha256"]
    assert prefix["final_checkpoint"]["storage_training_instance_id"] == run.original["training_instance_id"]
    assert prefix["online_transition_count"] == 400 and original["online_transition_count"] == 600
    assert prefix["total_updates"] == 2 and original["total_updates"] == 4
    assert len(prefix["elapsed_segments"]) == 2 and len(original["elapsed_segments"]) == 3
    target = _snapshot(run.manager, run.original, epoch=1)
    actual = _snapshot(run.manager, run.prefix)
    for key in target["model_state"]:
        assert torch.equal(target["model_state"][key], actual["model_state"][key])
    for key, value in run.baseline.model.state_dict().items():
        assert torch.equal(value, run.baseline_weights[key])


def test_real_m_ra_active_projection_and_rng_isolation(real_learning):
    run = real_learning
    m, ra, original = (run.assets["M"], run.assets["Ra"], run.original)
    mw, rw, ow = _weights(m), _weights(ra), _weights(original)
    assert all(torch.equal(mw[key], rw[key]) for key in mw)
    assert any(not torch.equal(mw[key], ow[key]) for key in mw)
    assert _snapshot(run.manager, m)["rng_state"] == _snapshot(run.manager, ra)["rng_state"]
    assert _snapshot(run.manager, m)["rng_state"] == _snapshot(run.manager, original)["rng_state"]
    for left, right, base in zip(m["training_trace"], ra["training_trace"], original["training_trace"]):
        assert left["start"] == right["start"] == base["start"]
        np.testing.assert_array_equal(left["actions"], right["actions"])
        assert left["reward_consumption"] == "not_in_supervised_dynamics_loss"


def test_real_sls_fixed_total_exposure_and_active_network_sites(real_learning):
    run = real_learning
    sls = run.assets["SLS"]
    assert len(sls["training_trace"]) == len(run.original["training_trace"]) == 3
    assert all(row["phase"] == "learning" for row in sls["training_trace"])
    assert sls["manifest"]["total_updates"] == 6
    assert [r["start"] for r in sls["training_trace"]] == [r["start"] for r in run.original["training_trace"]]
    assert not np.array_equal(sls["training_trace"][0]["actions"], run.original["training_trace"][0]["actions"])
    model_asset = run.assets["ILF_PAC_POC"]
    assert isinstance(model_asset["subject"].model.models[0].net[1], torch.nn.Tanh)
    effective = model_asset["manifest"]["effective_request"]
    assert (effective["loss"], effective["optimizer"], effective["activation"]) == ("l1", "sgd", "tanh")
    assert all(not state["state"] for state in _snapshot(run.manager, model_asset)["optimizer_states"])
    stale = run.assets["R_MSU"]
    assert stale["training_trace"][0]["operator_activation"][0]["changed_inputs"] > 0
    replay = _snapshot(run.manager, stale)["replay"]
    assert np.unique(replay["observations"], axis=0).shape[0] == 1


def test_fuzzy_actual_reward_program_and_native_context_json(real_learning):
    run = real_learning
    asset = run.assets["F"]; recipe = asset["request"]["reward_policy"]
    trace = asset["training_trace"][0]
    expected = fuzzy_reward(trace["physical_states"][:-1], trace["actions"], recipe)
    np.testing.assert_allclose(trace["rewards"], expected, rtol=0, atol=3e-6)
    assert trace["reward_consumption"] == "planner_data_collection_objective"
    states = np.asarray([[np.cos(t), np.sin(t), w] for t, w in recipe["anchors"]], dtype=np.float32)
    actions = np.asarray(recipe["actions"], dtype=np.float32).reshape(-1, 1)
    torch_values = planning_reward(torch.from_numpy(states), torch.from_numpy(actions), recipe).numpy()
    np.testing.assert_allclose(torch_values, fuzzy_reward(recipe["anchors"], actions, recipe), rtol=0, atol=3e-6)
    json.dumps(run.fuzzy_result, allow_nan=False)
    # Real native decision writer also handles scientifically undefined tests;
    # null plus a reason survives the strict JSON commit path.
    undefined = rlmutation_source_test([1.0] * 10, [1.0] * 10)
    pair = muprl_pair_test([True] * 10, [True] * 10)
    run.context.decision({"claim": "development_null_serialization", "unit": "fixture_population", "verdict": "inconclusive",
                          "result": undefined, "paired_result": pair})
    records = run.context.store.records()
    json.dumps(records, allow_nan=False)
    tables = native_analysis_tables(records)
    assert len(tables["fuzzy_policy_trials"]) == 1
    assert len([r for r in tables["native_decisions"] if r["claim"] ==
                "learning_program_compliance_trend_under_reward_variants"]) == 1


def test_native_export_preserves_independent_ids_and_labels_population_updates():
    base = {"framework": "F-Oracle", "claim": "fixture", "unit": "population", "verdict": "pending",
            "population_verdict_id": "population_one"}
    first = {**base, "record_type": "native_decision", "decision_id": "decision1", "tester_rep": None, "training_block": 1}
    second = {**first, "decision_id": "decision2", "verdict": "complete"}
    tables = native_analysis_tables([first, {"summary": {"native_decisions": [base]}}, second])
    rows = tables["native_decisions"]
    assert len(rows) == 2
    assert [r["latest_population_update"] for r in rows] == [False, True]
    assert all(r["repeated_population_updates_are_independent"] is False for r in rows)
    one = {"record_type": "native_decision", "decision_id": "r1", "framework": "AdaStop", "tester_rep": 1,
           "claim": "equal_scalar_outcomes", "unit": "conditional_comparison", "verdict": False}
    two = {**one, "decision_id": "r2", "tester_rep": 2}
    assert len(native_analysis_tables([one, two])["native_decisions"]) == 2


def test_safe_inference_reload_and_consumer_scoped_lazy_training_evidence(real_learning, monkeypatch):
    run = real_learning
    cold = TrainingManager(run.config, run.baseline, run.manager.source_id, RecordingHeartbeat())
    def forbidden(*args, **kwargs):
        raise AssertionError("Inference reload touched full resume state or training evidence")
    with pytest.MonkeyPatch.context() as guard:
        guard.setattr(training_module.pickle, "loads", forbidden)
        guard.setattr(CommitStore, "records", forbidden)
        guard.setattr(CommitStore, "read_trace", forbidden)
        original = cold.prepare(run.original["request"], consumer="inference_development_check")
        prefix = cold.prepare(run.prefix["request"], consumer="inference_development_check")
        assert len(original["training_trace"]) == 3 and len(prefix["training_trace"]) == 2
        assert original["training_starts"] == run.original["training_starts"]
        assert original["subject"].model_id == run.original["subject"].model_id
        assert all(torch.equal(value, _weights(run.original)[key]) for key, value in _weights(original).items())
        missing = copy.deepcopy(original["manifest"])
        missing["final_checkpoint"].pop("inference_weights")
        with pytest.raises(PrerequisiteBlocked, match="safe inference export"):
            cold._load(original["training_instance_id"], missing)
    reads = []
    reader = CommitStore.read_trace
    def counted_read(store, record):
        reads.append(record["episode_id"])
        return reader(store, record)
    monkeypatch.setattr(CommitStore, "read_trace", counted_read)
    metadata = list(original["training_trace"])
    assert len(metadata) == 3 and not reads
    assert [r["start"] for r in metadata] == original["training_starts"]
    assert all(not any(key in dict.keys(row) for key in ("observations", "actions")) for row in metadata)
    assert metadata[0]["observations"].shape == (201, 3)
    assert metadata[0]["actions"].shape == (200, 1)
    assert len(reads) == 1  # One consumer-local episode read serves both arrays.
    next_consumer = list(original["training_trace"])
    assert all(row._arrays is None for row in next_consumer)
    assert not isinstance(original["training_trace"], list)
    export = original["manifest"]["final_checkpoint"]["inference_weights"]
    with np.load(cold.root / original["training_instance_id"] / export["path"], allow_pickle=False) as archive:
        assert set(archive.files) == set(original["subject"].model.state_dict()) | {"__metadata__"}
    corrupted = copy.deepcopy(original["manifest"])
    corrupted["final_checkpoint"]["inference_weights"]["sha256"] = "0" * 64
    with pytest.raises(EvidenceError, match="weights hash mismatch"):
        cold._load(original["training_instance_id"], corrupted)
    assert len(run.calls) == 15  # Reload, metadata access and prefix reuse add no episodes.
