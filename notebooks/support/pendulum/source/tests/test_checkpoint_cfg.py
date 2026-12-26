"""Embedded-checkpoint configuration audit, using saved development fixtures.

These are independently constructed tiny ensembles, not the unavailable user
checkpoint. The reported extra `cfg` field must be audited without changing
external configuration authority, historical model actions, safe loading, or
the original source files.
"""
from __future__ import annotations

import copy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from pets_revision import subject as subject_module
from pets_revision.config import StudyConfig
from pets_revision.subject import EnsembleDynamics, PETSConfig, PETSSubject, load_subject
from pets_revision.task import physical_observation
from pets_revision.util import PrerequisiteBlocked, atomic_json, hash_file


ABSENT = object()
DEVELOPMENT_ID = "embedded_checkpoint_cfg_saved_development_fixture_only_v1"


def _source_hashes(path):
    return {str(p.relative_to(path)): hash_file(p) for p in sorted(Path(path).rglob("*")) if p.is_file()}


def _external_config(cfg):
    return {"name": DEVELOPMENT_ID, "env_id": "Pendulum-v1", "obs_dim": 3, "act_dim": 1,
            "action_low": -2.0, "action_high": 2.0, "pets_cfg": asdict(cfg),
            "training": {"warmup_episodes": 5, "episode_len": 200,
                         "total_episodes": 20, "train_batches_per_ep": 50}}


def _saved_fixture(tmp_path, embedded=ABSENT, *, extra=None, transform=None):
    cfg = PETSConfig(ensemble_size=2, hidden_dim=8, horizon=3, pop_size=16,
                     elite_frac=0.25, num_iters=2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(907531)
        model = EnsembleDynamics(4, 3, cfg.ensemble_size, cfg.hidden_dim)
    directory = tmp_path / "development_input_agents" / "pets/pendulum/pets_pendulum_base"
    checkpoint = directory / "checkpoint/ensemble.pt"
    checkpoint.parent.mkdir(parents=True)
    external = _external_config(cfg)
    value = {"in_dim": 4, "out_dim": 3, "ensemble_size": cfg.ensemble_size,
             "hidden_dim": cfg.hidden_dim,
             "state_dicts": [copy.deepcopy(member.state_dict()) for member in model.models],
             "metadata": {"development_only": True, "historical_checkpoint_loaded": False}}
    if embedded is not ABSENT:
        value["cfg"] = embedded(copy.deepcopy(external)) if callable(embedded) else copy.deepcopy(embedded)
    if extra:
        value.update(copy.deepcopy(extra))
    if transform:
        transform(value)
    torch.save(value, checkpoint)
    atomic_json(directory / "config.json", external)
    atomic_json(directory / "env_spec.json", {"env_id": "Pendulum-v1", "obs_space": [3],
                "action_space": {"type": "continuous", "shape": [1], "low": -2.0, "high": 2.0}})
    settings = StudyConfig(study_id=DEVELOPMENT_ID,
        original_agents_root=str(tmp_path / "development_input_agents"),
        project_root=str(tmp_path / "development_revision"), local_work_root=str(tmp_path / "development_staging"),
        expected_checkpoint_sha256=hash_file(checkpoint),
        expected_repository_commit="EXPLICIT_DEVELOPMENT_FIXTURE_NO_HISTORICAL_COMMIT",
        device="cpu", torch_threads=1, development=True)
    return settings, cfg, model, external


@pytest.mark.parametrize("layout", ["flat", "partial", "wrapped", "absent"])
def test_checkpoint_cfg_accepts_verified_layout_without_changing_external_authority(tmp_path, layout):
    embedded = {"flat": lambda external: external["pets_cfg"],
                "partial": lambda external: {"horizon": external["pets_cfg"]["horizon"], "elite_frac": 0.25},
                "wrapped": lambda external: external,
                "absent": ABSENT}[layout]
    config, cfg, _, external = _saved_fixture(tmp_path, embedded)
    original = _source_hashes(config.source_dir)
    subject, manifest = load_subject(config)
    assert asdict(subject.cfg) == external["pets_cfg"] == asdict(cfg)
    assert manifest["effective_planner"] == external["pets_cfg"]
    assert manifest["hashes"]["checkpoint/ensemble.pt"] == config.expected_checkpoint_sha256
    assert manifest["optimizer_loaded"] is False and manifest["replay_loaded"] is False
    assert "checkpoint_cfg_audit" in manifest
    audit = manifest["checkpoint_cfg_audit"]
    assert audit["present"] is (layout != "absent")
    assert audit["authority"] == "config.json:pets_cfg"
    assert audit["historical_checkpoint_cfg_consumed"] is False
    assert audit["effective_controller_overridden"] is False
    assert audit["status"] == ("not_present" if layout == "absent" else "consistent")
    if layout == "partial":
        assert audit["compared_fields"] == ["elite_frac", "horizon"]
        assert "pop_size" in audit["missing_fields"]
        assert "horizon" not in audit["missing_fields"]
    assert _source_hashes(config.source_dir) == original


def test_checkpoint_cfg_preserves_exact_weights_actions_draws_and_safe_load(tmp_path, monkeypatch):
    config, cfg, model, _ = _saved_fixture(tmp_path, lambda external: external["pets_cfg"])
    before = _source_hashes(config.source_dir)
    real_load, observed = torch.load, []
    def tracked_load(*args, **kwargs):
        observed.append(kwargs.copy())
        return real_load(*args, **kwargs)
    monkeypatch.setattr(torch, "load", tracked_load)
    subject, manifest = load_subject(config)
    reference = PETSSubject(model, cfg, checkpoint_hash=config.expected_checkpoint_sha256,
                            device="cpu", backend=config.controller_backend)
    for key, value in subject.model.state_dict().items():
        assert torch.equal(value, model.state_dict()[key])
    for theta, omega, seed in ((0.3, -0.1, 17), (-2.1, 0.8, 81), (np.pi - 0.01, -0.9, 731)):
        observation = physical_observation([theta, omega])
        actual, trace = subject.plan(observation, np.random.RandomState(seed), diagnostics=True)
        expected, reference_trace = reference.plan(observation, np.random.RandomState(seed), diagnostics=True)
        np.testing.assert_array_equal(actual, expected)
        assert trace["iterations"] == reference_trace["iterations"]
    cached, repeated = load_subject(config)
    assert repeated["import_reused"] is True
    assert cached.subject_id == subject.subject_id
    assert all(call["weights_only"] is True and call["map_location"] == "cpu" for call in observed)
    assert manifest["reward_timing"] == "next_predicted_state_historical"
    assert _source_hashes(config.source_dir) == before


@pytest.mark.parametrize("field,value", [("horizon", 4), ("pop_size", 32), ("elite_frac", 0.5),
                                         ("ensemble_size", 3), ("hidden_dim", 9),
                                         ("action_low", -1.0), ("num_iters", 3)])
def test_checkpoint_cfg_conflicting_active_values_are_blocked(tmp_path, field, value):
    config, _, _, _ = _saved_fixture(tmp_path, {field: value})
    before = _source_hashes(config.source_dir)
    with pytest.raises(PrerequisiteBlocked) as caught:
        load_subject(config)
    assert caught.value.category == "checkpoint_config_conflict"
    assert field in str(caught.value.details)
    assert _source_hashes(config.source_dir) == before


@pytest.mark.parametrize("field,value", [("env_id", "CartPole-v1"), ("obs_dim", 4),
                                         ("act_dim", 2), ("action_high", 1.0)])
def test_wrapped_checkpoint_cfg_crosschecks_known_environment_fields(tmp_path, field, value):
    def embedded(external):
        external[field] = value
        return external
    config, _, _, _ = _saved_fixture(tmp_path, embedded)
    with pytest.raises(PrerequisiteBlocked) as caught:
        load_subject(config)
    assert caught.value.category == "checkpoint_config_conflict"
    assert field in str(caught.value.details)


@pytest.mark.parametrize("embedded", [None, "not a configuration", [1, 2], 7,
    {"horizon": True}, {"horizon": "3"}, {"horizon": [3]}, {"horizon": None},
    {"horizon": {"value": 3}}, {"horizon": torch.tensor(3)}, {"horizon": 3.5},
    {"elite_frac": float("nan")}, {"elite_frac": float("inf")},
    {"pets_cfg": "invalid nested configuration"}, {"pets_cfg": []}])
def test_malformed_checkpoint_cfg_is_rejected_without_numeric_coercion(tmp_path, embedded):
    config, _, _, _ = _saved_fixture(tmp_path, embedded)
    with pytest.raises(PrerequisiteBlocked) as caught:
        load_subject(config)
    assert caught.value.category == "unsupported_checkpoint_config"


@pytest.mark.parametrize("field", ["planner", "controller", "normalization"])
def test_sensitive_nested_checkpoint_metadata_needs_explicit_audit(tmp_path, field):
    config, _, _, _ = _saved_fixture(tmp_path, {"horizon": 3, field: {"unreviewed_option": 1}})
    with pytest.raises(PrerequisiteBlocked) as caught:
        load_subject(config)
    assert caught.value.category == "unsupported_checkpoint_config"
    assert field in str(caught.value.details)


def test_noncontroller_metadata_is_preserved_and_partial_fields_are_reported(tmp_path):
    config, _, _, _ = _saved_fixture(tmp_path, {"horizon": 3, "seed": 37,
                                                "description": "development fixture", "batch_size": 64})
    _, manifest = load_subject(config)
    audit = manifest["checkpoint_cfg_audit"]
    # The helper contract exposes audit details; metadata never changes the
    # actual controller, architecture, optimizer or replay-consumer decisions.
    assert audit["present"] is True
    assert audit["compared_fields"] == ["horizon"]
    assert audit["matching_fields"] == ["horizon"]
    assert "pop_size" in audit["missing_fields"]
    assert audit["retained_noncontroller_metadata"] == {
        "seed": 37, "description": "development fixture", "batch_size": 64}
    assert audit["historical_checkpoint_cfg_consumed"] is False
    assert audit["metadata_consumed_by_inference"] is False


def test_numeric_equivalence_and_metadata_only_status_are_explicit():
    cfg = PETSConfig(ensemble_size=2, hidden_dim=8, horizon=3, pop_size=16, elite_frac=0.25, num_iters=2)
    external = _external_config(cfg)
    report = subject_module.audit_checkpoint_cfg({"cfg": {"horizon": 3.0, "pop_size": 16.0}}, external)
    assert report["status"] == "consistent"
    assert report["compared_fields"] == ["horizon", "pop_size"]
    assert external["pets_cfg"]["horizon"] == 3 and type(external["pets_cfg"]["horizon"]) is int
    metadata = subject_module.audit_checkpoint_cfg({"cfg": {"note": "development fixture only"}}, external)
    assert metadata["status"] == "noncontroller_metadata_only"
    assert metadata["compared_fields"] == []
    assert set(metadata["missing_fields"]) == set(asdict(cfg))


def test_unknown_outer_checkpoint_field_remains_blocked_with_valid_cfg(tmp_path):
    config, _, _, _ = _saved_fixture(tmp_path, lambda external: external["pets_cfg"],
                                    extra={"unreviewed_transition_head": torch.zeros(3)})
    with pytest.raises(PrerequisiteBlocked) as caught:
        load_subject(config)
    assert caught.value.category == "unsupported_checkpoint_fields"
    assert "unreviewed_transition_head" in caught.value.details["unknown_keys"]


def test_cfg_acceptance_does_not_bypass_checkpoint_hash_or_parameter_shapes(tmp_path):
    config, _, _, _ = _saved_fixture(tmp_path / "hash", lambda external: external["pets_cfg"])
    config.expected_checkpoint_sha256 = "0" * 64
    with pytest.raises(PrerequisiteBlocked) as caught:
        load_subject(config)
    assert caught.value.category == "identity_conflict"
    def malformed_shape(checkpoint):
        checkpoint["state_dicts"][0]["net.0.weight"] = checkpoint["state_dicts"][0]["net.0.weight"][:-1]
    broken, _, _, _ = _saved_fixture(tmp_path / "shape", lambda external: external["pets_cfg"],
                                    transform=malformed_shape)
    with pytest.raises(RuntimeError, match="size mismatch"):
        load_subject(broken)
