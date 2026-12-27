"""Bounded real-runtime integration; never loads the historical PETS checkpoint.

These tests use Gymnasium Pendulum-v1, the delivered MethodContext/CommitStore,
and an explicitly identified seeded 2-member, 16-unit development ensemble.
Only the model/planner and method budgets are reduced. Every physical episode,
including genuine miniature online training, retains the actual 200-step horizon.
Maximum physical work for this file is 69 episodes (13,800 environment steps).
The optional report is development verification evidence, not a campaign row.
"""
from __future__ import annotations

import copy
import importlib.metadata
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from pets_revision import methods_guided as guided
from pets_revision.config import StudyConfig
from pets_revision.context import MethodContext
from pets_revision.persistence import Heartbeat
from pets_revision.subject import EnsembleDynamics, PETSConfig, PETSSubject
from pets_revision.training import TrainingManager


DEVELOPMENT_ID = "guided_real_gym_small_pets_development_only_v1"
_REPORT = []


@pytest.fixture(scope="module", autouse=True)
def report_development_evidence():
    _REPORT.clear()
    yield
    target = os.environ.get("PETS_GUIDED_INTEGRATION_REPORT")
    if target:
        payload = {
            "verification_kind": "real_Gym_and_MethodContext_development_integration",
            "study_identity": DEVELOPMENT_ID,
            "historical_checkpoint_loaded": False,
            "production_experiments_executed": False,
            "episode_horizon": 200,
            "fixture": {"ensemble_size": 2, "hidden_dim": 16, "planning_horizon": 3,
                        "population": 24, "cem_iterations": 2, "elite_fraction": .25,
                        "origin": "seeded_untrained_development_weights"},
            "dependency_versions": {name: importlib.metadata.version(name)
                                    for name in ("aalpy", "gymnasium", "torch", "scikit-learn", "pytest")},
            "physical_episode_upper_bound": 69,
            "observed_unique_physical_episodes": sum(row["unique_physical_episodes"] for row in _REPORT),
            "methods": _REPORT,
        }
        destination = Path(target)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


@pytest.fixture
def development_subject():
    torch.set_num_threads(1)
    cfg = PETSConfig(ensemble_size=2, hidden_dim=16, horizon=3, pop_size=24,
                     num_iters=2, elite_frac=.25)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(720391)
        model = EnsembleDynamics(4, 3, cfg.ensemble_size, cfg.hidden_dim)
    return PETSSubject(model, cfg, checkpoint_hash=DEVELOPMENT_ID,
                       origin="development_seeded_weights_not_historical", device="cpu",
                       manifest={"development_only": True, "historical_checkpoint_loaded": False})


def _context(base, subject, framework, cap, settings, *, cls=MethodContext,
             training=False, storage_name="unit"):
    base = Path(base)
    config = StudyConfig(
        study_id=DEVELOPMENT_ID, project_root=str(base / "development_project"),
        local_work_root=str(base / "development_local"),
        original_agents_root=str(base / "NO_HISTORICAL_ARTIFACTS"),
        development=True, evaluation_cap=cap, mode="validate_first", seed=720392,
        frameworks=(framework,), conditions=("clean",), tester_repetitions=(1,),
        device="cpu", method_settings={framework: copy.deepcopy(settings)},
        require_profile_for_learning=False,
    ).validate()
    identity = {"study_id": DEVELOPMENT_ID, "source_id": DEVELOPMENT_ID,
                "framework": framework, "condition": "clean", "tester_rep": 1,
                "stage": "development_integration", "development_only": True,
                "model_id": subject.model_id, "controller_id": subject.controller_id}
    heartbeat = Heartbeat(base / storage_name / "development_heartbeat.json", identity)
    manager = TrainingManager(config, subject, DEVELOPMENT_ID, heartbeat) if training else None
    return cls(config, framework, "clean", 1, subject, subject, base / storage_name,
               identity=identity, heartbeat=heartbeat, training_manager=manager)


def _check_committed_physics(ctx, expected=None):
    records = [row for row in ctx.store.records() if row.get("record_type") == "episode"]
    assert len(records) == ctx.used
    if expected is not None:
        assert len(records) == expected
    assert len({row["episode_id"] for row in records}) == len(records)
    assert len({row["request_id"] for row in records}) == len(records)
    assert len({row["scope_index"] for row in records}) == len(records)
    for row in records:
        assert row["steps"] == row["elapsed_steps_after"] == 200
        assert row["truncated"] and not row["terminated"]
        assert row["process_error"] is None and row["oracle_eligible"]
        assert row["policy_origin"] == "development_seeded_weights_not_historical"
        trace = ctx.store.read_trace(row)
        assert trace["physical_states"].shape == (201, 2)
        assert trace["observations"].shape == (201, 3)
        assert trace["actions"].shape == (200, 1)
        assert trace["rewards"].shape == (200,)
        assert np.isfinite(trace["actions"]).all()
        assert np.max(np.abs(trace["actions"])) <= 2.000001
        np.testing.assert_allclose(np.sum(trace["observations"][:, :2] ** 2, axis=1), 1., atol=2e-7)
        assert row["return"] == pytest.approx(float(trace["rewards"].sum()), abs=1e-9)
        assert row["failure"] == (row["return"] <= -300.)
    assert sum(row["scope"] == "physical_evaluation" for row in ctx.cost.rows) == ctx.new_executions
    return records


def _finish(ctx, result, *, extra_physical=0, **details):
    ctx.finish(result, status=result["status"])
    ctx._hb.write(print_line=False)
    _REPORT.append({"framework": ctx.framework, "engine_status": result["status"],
                    "unique_physical_episodes": ctx.used + extra_physical,
                    "evaluation_executions": ctx.used, "extra_development_executions": extra_physical,
                    "method_cap": ctx.cap, "all_physical_episodes_full_horizon": True,
                    "framework_result_is_production_evidence": False, **details})


class DevelopmentInterruption(RuntimeError):
    pass


class InterruptAfterThirdCommit(MethodContext):
    """Fault injection only: real execute/commit finishes before process exit."""
    def execute(self, *args, **kwargs):
        result = super().execute(*args, **kwargs)
        if self.new_executions == 3:
            raise DevelopmentInterruption("Development crash after real physical commit, before method feedback snapshot")
        return result


def test_real_qd_checkpoint_and_dangling_commit_resume(tmp_path, development_subject):
    settings = {"initialization": 2, "bins": [4, 4]}
    direct = _context(tmp_path / "direct", development_subject, "QD-Testing", 6, settings)
    expected = guided.run_qd_testing(direct)
    _check_committed_physics(direct, 6)
    interrupted = _context(tmp_path / "resume", development_subject, "QD-Testing", 6,
                           settings, cls=InterruptAfterThirdCommit)
    with pytest.raises(DevelopmentInterruption):
        guided.run_qd_testing(interrupted)
    assert interrupted.new_executions == 3
    snapshot = interrupted.store.load_snapshot()
    assert snapshot["state"]["index"] == snapshot["scopes"]["evaluation"] == 2
    assert sum(row.get("record_type") == "episode" for row in interrupted.store.records()) == 3
    resumed = _context(tmp_path / "resume", development_subject, "QD-Testing", 6, settings)
    actual = guided.run_qd_testing(resumed)
    assert actual == expected
    _check_committed_physics(resumed, 6)
    assert resumed.new_executions == 3 and resumed.reused_executions == 1
    assert actual["guided_executions"] == 4
    direct.finish(expected)
    _finish(resumed, actual, extra_physical=6,
            recovery="after_physical_commit_before_method_checkpoint",
            resumed_committed_episode_reuses=1, duplicate_physical_executions=0,
            exact_archive_and_return_equivalence_to_uninterrupted=True)


def test_real_dlbt_aalpy_learning_and_steering(tmp_path, development_subject):
    assert importlib.metadata.version("aalpy") == "2.0.0"
    settings = {"learning_executions": 4, "setup_limit": 5,
                "targets": ["positive_mid_angle", "inverted"]}
    ctx = _context(tmp_path, development_subject, "DLBT", 8, settings)
    result = guided.run_dlbt(ctx)
    assert result["status"] == "complete" and result["learned_states"] > 0
    assert len(result["results"]) == 2
    records = _check_committed_physics(ctx, 8)
    learning = [row for row in records if row["role"] == "automata_learning"]
    guided_records = [row for row in records if row["role"] == "native_differential_safety"]
    assert len(learning) == len(guided_records) == 4
    assert all(row["primary_endpoint_eligible"] for row in learning)
    assert all(not row["primary_endpoint_eligible"] and row["hook_diagnostics"] for row in guided_records)
    assert all(row["truth"] is False for row in result["results"])
    fit_notes = [row for row in ctx.store.records() if row.get("mechanism") == "tester_fit_asset"]
    assert len(fit_notes) == 1 and fit_notes[0]["kind"] == "ioalergia"
    _finish(ctx, result, learned_automaton_states=result["learned_states"],
            differential_verdicts=[row["verdict"] for row in result["results"]],
            aalpy_version="2.0.0", actual_immutable_automaton_fit=True)


def test_real_starla_initialization_and_honest_native_preconditions(tmp_path, development_subject):
    settings = {"initial_population": 6, "population_size": 3, "generations": 1,
                "archive_replay_reserve": 2, "forest_trees": 5}
    ctx = _context(tmp_path, development_subject, "STARLA", 10, settings)
    result = guided.run_starla(ctx)
    records = _check_committed_physics(ctx)
    assert len(records) >= 6
    assert result["status"] in {"complete", "inconclusive_tester_fit"}
    if result["status"] == "inconclusive_tester_fit":
        assert result["generic_fallback_used"] is False
        assert any(fragment in result["reason"] for fragment in ("coverage is insufficient", "single-class"))
        assert ctx.used == 6
    else:
        assert result["native_Q_head_available"] is False
        assert result["certainty_objective"] is None
    assert all(row["planner_diagnostics"] for row in records)
    assert any(any(value is None for value in step["action_value_estimates"])
               for row in records for step in row["planner_diagnostics"])
    _finish(ctx, result, source_precondition_status=result.get("reason"),
            fabricated_Q_values_or_labels=False)


def test_real_indago_genuine_training_and_gradient_search(tmp_path, development_subject):
    request = {"origin": "reconstructed_from_start", "training_block": 1,
               "training_seed": 720393, "warmup_episodes": 1, "episodes": 7,
               "episode_len": 200, "train_batches_per_ep": 1, "batch_size": 16,
               "operators": [], "development_only": True,
               "training_stream_id": DEVELOPMENT_ID + "_online_training"}
    settings = {"provenance_mode": "genuine_training_transfer", "training_request": request,
                "epochs": 3, "fit_checkpoint_epochs": 1, "batch_size": 4,
                "hidden_units": 8, "search_iterations": 2, "neighborhood_size": 3}
    ctx = _context(tmp_path, development_subject, "Indago", 3, settings, training=True)
    result = guided.run_indago(ctx)
    assert result["status"] == "complete"
    assert result["provenance_mode"] == "genuine_training_transfer"
    assert result["fit"]["exact_checkpoint_history"] is False
    assert result["fit"]["configuration_disjoint"] is True
    assert result["fit"]["retained_records"] == 6
    assert result["fit"]["mode"] in {"classifier", "regressor"}
    records = _check_committed_physics(ctx, 3)
    assert all(row["metadata"]["guidance"]["saliency_active"] for row in records)
    assets = ctx.training_assets
    assert len(assets) == 1 and ctx.training_manager.new_jobs == 1
    asset = assets[0]
    assert asset["manifest"]["total_updates"] == 14
    assert asset["manifest"]["online_transition_count"] == 1600
    assert len(asset["training_trace"]) == 8
    assert all(row["steps"] == 200 and row["role"] == "training" for row in asset["training_trace"])
    assert sum(row["phase"] == "learning" for row in asset["training_trace"]) == 7
    assert {row["training_instance_id"] for row in asset["training_trace"]} == {asset["training_instance_id"]}
    # Genuine preparation is outside the tester's three charged evaluations.
    _finish(ctx, result, extra_physical=8, genuine_online_training_episodes=8,
            actual_dynamics_optimizer_updates=14, training_fit_split_is_configuration_disjoint=True,
            surrogate_mode=result["fit"]["mode"], saliency_active_on_all_searches=True)


def test_real_nr_all_channels_and_mas(tmp_path, development_subject):
    settings = {"strengths": [.1], "cases_per_profile": 1, "mas_iterations": 3}
    ctx = _context(tmp_path, development_subject, "NR-RL", 20, settings)
    result = guided.run_nr_rl(ctx)
    assert result["status"] == "complete" and len(result["profiles"]) == 19
    records = _check_committed_physics(ctx, 20)
    controls = [row for row in records if row["role"] == "robustness_control"]
    assert len(controls) == 1 and controls[0]["primary_endpoint_eligible"]
    assert all(not row["primary_endpoint_eligible"] for row in records if row["role"] != "robustness_control")
    assert any(row["changed_observation_steps"] > 0 for row in result["profiles"])
    assert any(row["changed_action_steps"] > 0 for row in result["profiles"])
    assert set(result["operator_ineligible"]) == {"FGSM_actor_loss", "PGD_actor_loss"}
    _finish(ctx, result, profiles_executed=19, shared_controls=1,
            physical_action_projection="continuous_clip_only", sensor_and_action_traces_preserved=True)


def test_real_sbf_dfs_fuzz_and_performance_paths(tmp_path, development_subject):
    settings = {"dfs_fraction": .25, "boundary_fraction": .125, "fuzz_fraction": .25,
                "fuzz_population": 2, "fuzz_generations": 1, "performance_prefixes": [0]}
    ctx = _context(tmp_path, development_subject, "SBF", 8, settings)
    result = guided.run_sbf(ctx)
    assert result["status"] == "complete"
    records = _check_committed_physics(ctx)
    assert result["reference_search_executions"] >= 1
    assert result["fuzz_executions"] == 2 and result["completed_fuzz_generations"] == 1
    assert result["performance_pairs"] == 1
    roles = {row["role"] for row in records}
    assert {"tester_controlled_reference_search", "tester_controlled_fuzz_trace",
            "native_fuzz_reference_evaluation", "native_policy_performance_evaluation"} <= roles
    reference = next(row for row in records if row["role"] == "tester_controlled_reference_search")
    assert not reference["activation"]["component_read"]
    assert all(not row["primary_endpoint_eligible"] for row in records
               if row["role"] in {"tester_controlled_reference_search", "tester_controlled_fuzz_trace"})
    _finish(ctx, result, reference_dfs_executions=result["reference_search_executions"],
            reference_seeded_fuzz_executions=2, actual_performance_pairs=1,
            tester_controlled_reference_avoids_unused_planning=True)
