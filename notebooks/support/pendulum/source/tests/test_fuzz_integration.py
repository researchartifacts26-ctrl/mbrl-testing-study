"""Bounded real-context tests, using explicitly synthetic development weights.

All episodes run Gymnasium Pendulum-v1 for its unchanged 200 steps.  The tiny
PETS model/planner and reduced tester fitting are developer-only fixtures; none
of these results validate the unavailable historical checkpoint or estimate
production method effectiveness.  An exception is injected only *after* a real
episode and its trace have committed.  No simulator, context, fitter, or evidence
store is mocked.
"""
from collections import Counter
import gzip
import json

import numpy as np
import pytest
import torch

from pets_revision.config import StudyConfig
from pets_revision.context import MethodContext
from pets_revision.methods_fuzz import DISPATCH, MR_NAMES
from pets_revision.persistence import CommitStore, Heartbeat, TRACE_ARRAYS
from pets_revision.subject import EnsembleDynamics, PETSConfig, PETSSubject
from pets_revision.util import digest, hash_file


DEVELOPMENT_CASES = [
    ("MDPFuzz", {"initial_seeds": 1, "gmm_components": 2}, 4),
    ("pi-Fuzz", {"pool_walks": 1, "walk_length": 2}, 4),
    ("GMBT", {"normal_pretrain_samples": 16, "training_epochs": 1,
              "training_batches_per_epoch": 2, "batch_size": 4,
              "diffusion_steps": 5, "hidden_widths": [8, 8],
              "normal_cases_per_cycle": 2, "generated_cases_per_cycle": 2}, 12),
    ("CureFuzz", {"initial_seeds": 1, "rnd_hidden": 8, "rnd_output": 4}, 4),
    ("FS", {}, 2),
    ("MDPMorph", {"calibration_total_inputs": 3, "calibration_fraction": .8,
                  "tail_steps": 3,
                  "calibration_mutants": [
                      {"kind": "model_weight_noise", "layer": "net.0.",
                       "magnitude": .01, "seed": 8201}],
                  "evaluation_mutants": [
                      {"kind": "model_weight_noise", "layer": "net.0.",
                       "magnitude": .01, "seed": 9201}]}, 5),
]


class InjectedCommittedEpisodeInterruption(RuntimeError):
    """Represents loss of the process before the method consumes its result."""


def _development_subject():
    cfg = PETSConfig(ensemble_size=3, hidden_dim=8, horizon=2, pop_size=8,
                     num_iters=1, elite_frac=.25)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19071)
        model = EnsembleDynamics(4, 3, cfg.ensemble_size, cfg.hidden_dim)
    torch.set_num_threads(1)
    return PETSSubject(model, cfg, device="cpu",
                       checkpoint_hash="SYNTHETIC_DEVELOPMENT_FIXTURE_NO_HISTORICAL_CHECKPOINT",
                       origin="synthetic_development_fixture_not_historical")


def _interrupt_here(framework, result):
    if result["budget_scope"] != "evaluation":
        return False
    position = result["scope_index"]
    if framework == "MDPFuzz":
        return result["role"] == "search"
    if framework == "pi-Fuzz":
        return result["role"] == "metamorphic_followup"
    if framework == "GMBT":
        return position == 3 and result["role"] == "search"
    if framework == "CureFuzz":
        return position == 3 and result["role"] == "robustness_probe"
    if framework == "FS":
        return position == 1
    if framework == "MDPMorph":
        return position == 4
    raise AssertionError(framework)


def _reject_nonfinite(value):
    raise AssertionError(f"Nonstandard nonfinite JSON token: {value}")


def _strict_public_json(root):
    for path in root.rglob("*.json"):
        json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
    for path in root.rglob("*.json.gz"):
        json.loads(gzip.decompress(path.read_bytes()), parse_constant=_reject_nonfinite)


@pytest.mark.parametrize("framework,settings,cap", DEVELOPMENT_CASES,
                         ids=[x[0] for x in DEVELOPMENT_CASES])
def test_real_full_horizon_fuzz_runner_recovers_committed_episode(tmp_path, framework, settings, cap):
    subject = _development_subject()
    settings = {**settings, "development_fixture": True}
    config = StudyConfig(
        study_id="development_fixture_no_historical_checkpoint",
        project_root=str(tmp_path / "project"), local_work_root=str(tmp_path / "local"),
        mode="validate_first", frameworks=(framework,), conditions=("clean",),
        evaluation_cap=cap, method_settings={framework: settings}, development=True,
        device="cpu", torch_threads=1,
    ).validate()
    identity = {"framework": framework, "condition": "clean", "tester_rep": 1,
                "training_block": None, "stage": "development_integration",
                "source_id": "development_test_source",
                "scientific_config_id": config.scientific_id,
                "subject_id": subject.subject_id,
                "historical_checkpoint_loaded": False,
                "development_fixture": True}
    job_root = config.result_root / "units" / digest(identity)
    heartbeat = Heartbeat(tmp_path / "heartbeat.json", identity, interval=30.)
    first = MethodContext(config, framework, "clean", 1, subject, subject, job_root,
                          identity=identity, heartbeat=heartbeat)
    real_execute = first.execute
    interrupted_ids = []

    def execute_then_interrupt(*args, **kwargs):
        result = real_execute(*args, **kwargs)
        if _interrupt_here(framework, result):
            interrupted_ids.append(result["request_id"])
            raise InjectedCommittedEpisodeInterruption(result["request_id"])
        return result

    # Injection is after real rollout/persistence, not an alternate implementation.
    first.execute = execute_then_interrupt
    with pytest.raises(InjectedCommittedEpisodeInterruption):
        DISPATCH[framework](first)
    assert len(interrupted_ids) == 1
    prefix_chunks = {x["path"]: x["sha256"] for x in first.store.index["chunks"]}
    prefix_traces = {r["request_id"]: r["trace"]["sha256"]
                     for r in first.store.records() if r.get("record_type") == "episode"}
    assert interrupted_ids[0] in prefix_traces

    # A new context reloads root's raw API, scope cursor, RNG, and method snapshot.
    resumed = MethodContext(config, framework, "clean", 1, subject, subject, job_root,
                            identity=identity, heartbeat=heartbeat)
    summary = DISPATCH[framework](resumed)
    assert summary["status"] == "completed"
    resumed.finish(summary)
    heartbeat.write(print_line=False)
    assert resumed.reused_executions >= 1
    assert resumed.previous_timing_gap is True
    assert resumed.store.index["complete"] is True

    # Read only via the public raw store. Check JSON, hashes, numeric arrays,
    # exact physical horizon, separate scopes, and absence of duplicate episodes.
    store = CommitStore(job_root, identity, read_only=True)
    assert store.verify()
    records = store.records()
    episodes = [r for r in records if r.get("record_type") == "episode"]
    assert len(episodes) == len({r["request_id"] for r in episodes})
    assert len(episodes) == first.new_executions + resumed.new_executions
    assert len(episodes) == sum(resumed.scope_counts.values())
    assert sum(r["budget_scope"] == "evaluation" for r in episodes) <= cap
    assert any(r["record_type"] == "method_summary" for r in records)
    for path, expected_hash in prefix_chunks.items():
        assert hash_file(job_root / path) == expected_hash
    for row in episodes:
        assert row["policy_origin"] == "synthetic_development_fixture_not_historical"
        assert row["process_error"] is None
        assert row["steps"] == 200 and row["elapsed_steps_after"] == 200
        assert row["truncated"] is True and row["terminated"] is False
        assert row["oracle_eligible"] is True
        arrays = store.read_trace(row)
        assert set(arrays) == set(TRACE_ARRAYS)
        assert arrays["observations"].shape == (201, 3)
        assert arrays["observed_observations"].shape == (200, 3)
        assert arrays["physical_states"].shape == (201, 2)
        assert arrays["actions"].shape == arrays["proposed_actions"].shape == (200, 1)
        assert arrays["rewards"].shape == arrays["base_rewards"].shape == (200,)
        assert all(np.isfinite(a).all() for a in arrays.values())
        assert np.max(np.abs(arrays["actions"])) <= 2
        assert row["return"] == pytest.approx(float(arrays["rewards"].sum()), abs=1e-9)
        assert row["failure"] is (row["task_return"] <= -300.)
        if row["request_id"] in prefix_traces:
            assert row["trace"]["sha256"] == prefix_traces[row["request_id"]]
    snapshot = store.load_snapshot()
    assert snapshot["scopes"] == resumed.scope_counts
    assert snapshot["state"].get("pending") is None
    _strict_public_json(tmp_path)

    if framework == "MDPFuzz":
        assert summary["guided_iterations"] >= 1
        assert snapshot["state"]["density"] is not None
        assert summary["native_crashes"] == 0
    elif framework == "pi-Fuzz":
        assert summary["oracle_pairs"] >= 1
        pool_episodes = [r for r in episodes if r["role"] == "pool_generation"]
        assert pool_episodes and all(not r["primary_endpoint_eligible"] for r in pool_episodes)
    elif framework == "GMBT":
        assert summary["joint_updates"] == 3
        assert summary["guided_executions"] == 2
        assert len(summary["novelty_gradient_norms"]) == 3
        assert all(np.isfinite(x) and x >= 0 for x in summary["novelty_gradient_norms"])
        assert summary["nonzero_novelty_updates"] >= 1
        assert sum(r["metadata"].get("nonzero_novelty_updates", 0) > 0
                   for r in episodes if r["role"] == "search") == 2
        fits = [r for r in records if r.get("mechanism") == "tester_fit_asset"]
        assert len(fits) == 1 and fits[0]["reused"] is False
        assert fits[0]["scientific_identity"]["scientific_key"]["subject"] is None
    elif framework == "CureFuzz":
        assert summary["guided_iterations"] == 1
        assert summary["rnd_updates"] == 2 * 201
        assert summary["native_crashes"] == 0
    elif framework == "FS":
        decisions = [r for r in records if r.get("record_type") == "native_decision"]
        assert summary["property_checks"] == len(decisions) == 10
        assert summary["property_violations"] == 0
        assert all(r["truth"] is None for r in decisions)
    elif framework == "MDPMorph":
        assert Counter(r["budget_scope"] for r in episodes) == {
            "calibration": 20, "validation": 10, "evaluation": 5}
        decisions = [r for r in records if r.get("record_type") == "native_decision"]
        assert len(decisions) == len(MR_NAMES) == 9
        assert all(r["truth"] is None and not r["native_theorem_applicable"] for r in decisions)
        fits = [r for r in records if r.get("mechanism") == "tester_fit_asset"]
        assert sum(not r["reused"] for r in fits) == 1
        assert sum(r["reused"] for r in fits) == 1
        assert fits[0]["fit_id"] == fits[1]["fit_id"]
        assert summary["metamorphic_input_groups"] == 1
