"""Focused checks for request-faithful counterfactual task truth.

The real test uses two complete Gym episodes and explicit synthetic development
weights. Other cases are marked evidence fixtures that test rejection of an
unsupported truth label; their prescribed outcomes are not experimental data.
"""
import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from pets_revision import campaign
from pets_revision.config import StudyConfig
from pets_revision.context import MethodContext
from pets_revision.persistence import CommitStore, Heartbeat
from pets_revision.subject import EnsembleDynamics, PETSConfig, PETSSubject
from pets_revision.task import ORACLE, validate_start
from pets_revision.util import read_json


def test_real_counterfactual_replays_mirrored_draw_request_and_recovers(tmp_path):
    torch.set_num_threads(1)
    cfg = PETSConfig(ensemble_size=2, hidden_dim=8, horizon=2, pop_size=8,
                     num_iters=2, elite_frac=.25)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(311)
        model = EnsembleDynamics(4, 3, cfg.ensemble_size, cfg.hidden_dim)
    clean = PETSSubject(model, cfg, device="cpu",
                        checkpoint_hash="SYNTHETIC_COUNTERFACTUAL_DEVELOPMENT_FIXTURE",
                        origin="synthetic_development_fixture_not_historical")
    fault = clean.clone("dyn_delta_0p9")
    config = StudyConfig(project_root=str(tmp_path / "project"),
                         local_work_root=str(tmp_path / "local"),
                         development=True, evaluation_cap=1, counterfactual_per_unit=1)
    identity = {"source_id": "counterfactual_development_fixture", "stage": "testing",
                "tester_rep": 1, "historical_checkpoint_loaded": False}
    hb = Heartbeat(tmp_path / "heartbeat.json", identity)
    ctx = MethodContext(config, "FS", "dyn_delta_0p9", 1, fault, clean,
                         tmp_path / "unit", identity=identity, heartbeat=hb)
    original = ctx.execute({"theta": 3., "omega": .2, "env_seed": 87, "planner_seed": 91},
                           key="fixture/original", planner_options={"rng_mirror": True},
                           metadata={"development_fixture": True})
    assert original["steps"] == 200 and original["primary_endpoint_eligible"]
    rows = campaign._counterfactual_sample(config, ctx, clean, identity["source_id"], hb)
    assert len(rows) == 1
    row = rows[0]
    assert row["status"] == "matched" and row["matching_reasons"] == []
    assert row["primary_request_verified"] and row["request_replay_verified"]
    assert row["draw_consumption_verified_matched"]
    assert row["induced_failure"] == (row["fault_failure"] and not row["clean_failure"])
    assert row["inherited_failure"] == (row["fault_failure"] and row["clean_failure"])
    directory = ctx.root / "counterfactual_validation"
    manifest = read_json(directory / "commit_manifest.json")
    stored = CommitStore(directory, manifest["identity"], read_only=True)
    clean_rows = [r for r in stored.records() if r["record_type"] == "episode"]
    assert len(clean_rows) == 1
    assert clean_rows[0]["request"]["planner_options"] == {"rng_mirror": True}
    assert clean_rows[0]["request"]["metadata"]["development_fixture"] is True
    assert clean_rows[0]["steps"] == 200 and not clean_rows[0]["primary_endpoint_eligible"]
    assert stored.read_trace(clean_rows[0])["actions"].shape == (200, 1)
    repeated = campaign._counterfactual_sample(config, ctx, clean, identity["source_id"], hb)
    assert repeated == rows
    recovered = CommitStore(directory, manifest["identity"], read_only=True)
    assert len([r for r in recovered.records() if r["record_type"] == "episode"]) == 1


def _evidence_fixture(tmp_path, monkeypatch):
    """Synthetic records for control-flow rejection; no simulator claims."""
    cfg = PETSConfig(ensemble_size=2, hidden_dim=8, horizon=2, pop_size=8,
                     num_iters=1, elite_frac=.25)
    clean_subject = SimpleNamespace(subject_id="clean", cfg=cfg, condition={"kind": "clean"})
    fault_subject = SimpleNamespace(subject_id="fault", cfg=cfg)
    start = validate_start({"theta": .2, "omega": 0., "env_seed": 1, "planner_seed": 2})
    actions = np.zeros((200, 1), np.float32)
    physical = np.tile([.2, 0.], (201, 1))
    base = {"record_type": "episode", "episode_id": "fault_episode", "request_id": "fault_request",
            "subject_id": "fault", "input_id": "fixture_input", "start": start,
            "primary_endpoint_eligible": True, "oracle_eligible": True, "oracle_id": ORACLE["id"],
            "failure": True, "task_return": -500., "steps": 200, "process_error": None,
            "planner_rng_before": ["fixture", [1, 2], 0, 0, 0.],
            "planner_rng_after": ["fixture", [3, 4], 4, 0, 0.],
            "environment_rng_before": {"fixture_state": 1},
            "environment_rng_after": {"fixture_state": 1},
            "planner_diagnostics": [{"iterations": [{"iteration": 0, "sampled_member": 0,
                                                       "candidate_sha256": "a" * 64}]} for _ in range(200)]}
    base["request"] = {"key": "fixture", "subject_id": "fault", "start": copy.deepcopy(start),
                       "role": "search", "metadata": {"development_evidence_fixture": True},
                       "budget_scope": "evaluation", "scope_index": 0,
                       "action_prefix": None, "env_options": None, "state_overrides": None,
                       "planner_options": {"rng_mirror": True}, "hook_spec": None}
    clean = copy.deepcopy(base)
    clean.update(subject_id="clean", episode_id="clean_episode", failure=False, task_return=-100.,
                 actions=actions.copy(), physical_states=physical.copy(), primary_endpoint_eligible=False)
    store = SimpleNamespace(identity_hash="fixture_parent", records=lambda: [base],
                            read_trace=lambda row: {"actions": actions.copy(), "physical_states": physical.copy()})
    ctx = SimpleNamespace(condition="dyn_delta_0p9", identity={"stage": "testing"}, subject=fault_subject,
                          clean_subject=clean_subject, store=store, framework="FS", rep=1, root=tmp_path)
    calls = []

    class ValidationFixture:
        def __init__(self, *args, **kwargs):
            pass

        def execute(self, state, **kwargs):
            calls.append(copy.deepcopy(kwargs))
            result = copy.deepcopy(clean)
            result["request"] = {"start": copy.deepcopy(state),
                                 **{k: copy.deepcopy(kwargs[k]) for k in
                                    ("action_prefix", "env_options", "state_overrides", "planner_options", "hook_spec")}}
            return result

        def finish(self, summary):
            pass

    monkeypatch.setattr(campaign, "MethodContext", ValidationFixture)
    config = SimpleNamespace(counterfactual_per_unit=1)
    return config, ctx, clean_subject, base, clean, calls


@pytest.mark.parametrize("case,reason", [
    ("planner_after", "planner_rng_after_mismatch"),
    ("environment_before", "environment_rng_before_mismatch"),
    ("missing_rng", "missing_environment_rng_after"),
    ("candidate_draws", "corresponding_planner_draw_layout_mismatch"),
    ("sampled_member", "corresponding_planner_draw_layout_mismatch"),
    ("missing_layout", "missing_corresponding_planner_draw_layout"),
    ("incomplete_oracle", "clean_full_task_oracle_not_verified"),
])
def test_unverified_consumption_never_gets_task_truth(tmp_path, monkeypatch, case, reason):
    config, ctx, subject, fault, clean, calls = _evidence_fixture(tmp_path, monkeypatch)
    if case == "planner_after":
        clean["planner_rng_after"][2] += 1
    elif case == "environment_before":
        clean["environment_rng_before"]["fixture_state"] = 2
    elif case == "missing_rng":
        clean.pop("environment_rng_after")
    elif case == "candidate_draws":
        clean["planner_diagnostics"][1]["iterations"][0]["candidate_sha256"] = "b" * 64
    elif case == "sampled_member":
        clean["planner_diagnostics"][1]["iterations"][0]["sampled_member"] = 1
    elif case == "missing_layout":
        clean.pop("planner_diagnostics")
    elif case == "incomplete_oracle":
        clean["oracle_eligible"] = False
        clean["failure"] = None
    row = campaign._counterfactual_sample(config, ctx, subject, "fixture", None)[0]
    assert len(calls) == 1 and calls[0]["planner_options"] == {"rng_mirror": True}
    assert row["status"] == "unresolved_matching"
    assert reason in row["matching_reasons"]
    assert row["induced_failure"] is None and row["inherited_failure"] is None
    assert row["behaviour_changed"] is None


@pytest.mark.parametrize("field,value,reason", [
    ("action_prefix", [[0.]], "request_intervention_is_not_primary_actor"),
    ("env_options", {"g": 9.}, "request_intervention_is_not_primary_actor"),
    ("state_overrides", {0: [.1, .2]}, "request_intervention_is_not_primary_actor"),
    ("hook_spec", {}, "request_intervention_is_not_primary_actor"),
    ("planner_options", {"action_grid": [-2., 0., 2.]}, "planner_request_is_not_primary_controller"),
    ("metadata", {"primary_task_eligible": False}, "request_metadata_excludes_primary_endpoint"),
    ("subject_id", "another_subject", "fault_request_subject_or_start_mismatch"),
])
def test_primary_flag_does_not_override_intervened_request(tmp_path, monkeypatch, field, value, reason):
    config, ctx, subject, fault, clean, calls = _evidence_fixture(tmp_path, monkeypatch)
    fault["request"][field] = value
    row = campaign._counterfactual_sample(config, ctx, subject, "fixture", None)[0]
    assert calls == []
    assert not row["primary_request_verified"]
    assert reason in row["matching_reasons"]
    assert row["induced_failure"] is None and row["inherited_failure"] is None
