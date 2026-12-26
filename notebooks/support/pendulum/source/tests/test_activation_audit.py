"""Independent regression of intervention auditing and unchanged policy behavior.

All weights and checkpoints here are development fixtures. A deliberately
shape-sensitive forward pass exposes the previous batch-one audit bug on CPU;
it does not claim to reproduce the user's unavailable GPU residual magnitudes.
Full-episode checks retain 200 simulator steps and compare against a separate
transcription of the pre-fix numerical planner and scalar diagnostic probe.
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from types import MethodType

import numpy as np
import pytest
import torch

from pets_revision import campaign
from pets_revision.config import StudyConfig
from pets_revision.subject import EnsembleDynamics, PETSConfig, PETSSubject, planning_reward
from pets_revision.task import physical_observation, rollout
from pets_revision.util import PrerequisiteBlocked, atomic_json, hash_file, read_json


DEVELOPMENT_ID = "activation_audit_shape_sensitive_development_fixture_only_v1"
NORMALIZATION = {"kind": "standard", "input_mean": [0.1, -0.2, 0.3, 0.05],
                 "input_std": [1.2, 0.9, 2.0, 0.5],
                 "target_mean": [0.01, -0.02, 0.03], "target_std": [0.6, 1.1, 0.7]}


class ShapeSensitiveEnsemble(EnsembleDynamics):
    """Intentional numerical-probe fixture; full-population behavior is normal."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.observed_batch_sizes = []

    def predict_delta(self, x, model_idx):
        self.observed_batch_sizes.append(int(x.shape[0]))
        value = super().predict_delta(x, model_idx)
        if x.shape[0] == 1:
            # Much larger than the existing audit tolerance: a deterministic
            # shape-sensitive witness, not an estimate of actual GPU rounding.
            value = value + torch.as_tensor([0.001, -0.002, 0.003], dtype=x.dtype, device=x.device)
        return value


@pytest.fixture(autouse=True)
def one_thread_development():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _subject(backend="batched_semantic", *, shape_sensitive=True, normalized=True):
    cfg = PETSConfig(ensemble_size=2, hidden_dim=8, horizon=3, pop_size=12,
                     elite_frac=0.25, num_iters=2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(73021)
        cls = ShapeSensitiveEnsemble if shape_sensitive else EnsembleDynamics
        model = cls(4, 3, cfg.ensemble_size, cfg.hidden_dim)
    return PETSSubject(model, cfg, checkpoint_hash=DEVELOPMENT_ID, device="cpu", backend=backend,
        normalization=copy.deepcopy(NORMALIZATION) if normalized else {"kind": "identity"},
        origin="explicit_development_fixture", manifest={"historical_checkpoint_loaded": False})


def _hash_array(value):
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def _old_clean_delta(subject, x, index, reference=False):
    norm = subject.normalization
    if norm.get("kind") == "standard":
        x = (x - torch.as_tensor(norm["input_mean"], dtype=x.dtype, device=x.device)) / torch.as_tensor(
            norm["input_std"], dtype=x.dtype, device=x.device)
    model = subject.reference_model if reference and subject.reference_model is not None else subject.model
    result = model.predict_delta(x, index)
    if norm.get("kind") == "standard":
        result = result * torch.as_tensor(norm["target_std"], dtype=x.dtype, device=x.device) + torch.as_tensor(
            norm["target_mean"], dtype=x.dtype, device=x.device)
    return result


def _old_delta(subject, x, index):
    result = _old_clean_delta(subject, x, index)
    kind = subject.condition.get("kind", "clean")
    if kind in {"delta_scale", "model_delta_scale"}:
        return result * float(subject.condition.get("scale", 0.9))
    if kind == "delta_bias":
        return result + torch.as_tensor(subject.condition.get("bias", [0.0, 0.0, 0.05]),
                                        dtype=x.dtype, device=x.device)
    return result


def _old_plan(subject, observation, rng, *, options=None, diagnostics=False):
    """Pre-fix policy calculation plus its defective scalar audit probe.

    This does not call the changed _delta/_evaluate/plan implementation. Its
    reference/batched accumulations and CEM draw/feedback order are preserved.
    """
    options = options or {}
    cfg = subject.cfg
    mean = np.zeros((cfg.horizon, 1), dtype=np.float32)
    std = np.ones((cfg.horizon, 1), dtype=np.float32) * cfg.init_std
    obs = torch.as_tensor(np.asarray(observation), dtype=subject.dtype, device=subject.device)
    elite_count, records = int(cfg.pop_size * cfg.elite_frac), []
    with torch.no_grad():
        for iteration in range(cfg.num_iters):
            actions = rng.normal(mean, std, size=(cfg.pop_size, cfg.horizon, 1))
            if options.get("rng_mirror"):
                actions = 2.0 * mean - actions
            actions = np.clip(actions, cfg.action_low, cfg.action_high)
            requested = int(rng.randint(subject.model.ensemble_size))
            member = int(subject.condition.get("member", 0)) if subject.condition.get("kind") == "member_lock" else requested
            states = obs.unsqueeze(0).repeat(cfg.pop_size, 1)
            current = subject.condition.get("kind") == "reward_current" or (options.get("reward_policy") or {}).get("kind") == "fuzzy_intended"
            reference = subject.backend == "reference"
            returns = np.zeros(cfg.pop_size, np.float32) if reference else torch.zeros(
                cfg.pop_size, dtype=torch.float32, device=subject.device)
            acts = None if reference else torch.as_tensor(actions, dtype=subject.dtype, device=subject.device)
            for t in range(cfg.horizon):
                action = (torch.from_numpy(actions[:, t]).to(subject.device, dtype=subject.dtype)
                          if reference else acts[:, t])
                inputs = torch.cat([states, action], -1)
                delta = _old_delta(subject, inputs, member)
                if t == 0:
                    first_input = inputs[0].detach().cpu().tolist()
                    first_active = delta[0].detach().cpu().tolist()
                if current:
                    reward = planning_reward(states, action, options.get("reward_policy"))
                states = states + delta
                if not current:
                    reward = planning_reward(states, action, options.get("reward_policy"))
                if reference:
                    returns += reward.detach().cpu().numpy().astype(np.float32, copy=False)
                else:
                    returns += reward.float()
            if not reference:
                returns = returns.cpu().numpy()
            order = np.argsort(returns)
            chosen = order[:elite_count] if subject.condition.get("kind") == "reverse_elites" else order[-elite_count:]
            elite = actions[chosen]
            mean = elite.mean(axis=0)
            std = elite.std(axis=0) + 1e-6
            if diagnostics:
                # This is intentionally the old, incorrect shape-one probe.
                raw = _old_clean_delta(subject, torch.as_tensor([first_input], dtype=subject.dtype,
                                        device=subject.device), member, reference=True)[0].cpu().tolist()
                records.append({"iteration": iteration, "sampled_member": requested, "used_member": member,
                    "candidate_sha256": _hash_array(actions), "elite_indices_sha256": _hash_array(chosen),
                    "first_read_input": first_input, "active_delta": first_active, "raw_delta": raw,
                    "return_min": float(returns.min()), "return_max": float(returns.max()),
                    "elite_first_action_mean": float(mean[0, 0]), "elite_first_action_std": float(std[0, 0])})
    action = np.clip(mean[0], cfg.action_low, cfg.action_high).astype(np.float32)
    return action, {"iterations": records, "component_read": subject.condition.get("kind", "clean") != "clean",
                    "target_read_count": cfg.num_iters * cfg.horizon, "fault_kind": subject.condition.get("kind", "clean")}


def _old_subject(subject):
    reference = copy.copy(subject)
    reference.plan = MethodType(_old_plan, reference)
    return reference


def _compare_planning(actual, previous):
    np.testing.assert_array_equal(actual[0], previous[0])
    assert len(actual[1]["iterations"]) == len(previous[1]["iterations"])
    for a, b in zip(actual[1]["iterations"], previous[1]["iterations"]):
        for key in ("iteration", "sampled_member", "used_member", "candidate_sha256", "elite_indices_sha256",
                    "first_read_input", "active_delta", "return_min", "return_max",
                    "elite_first_action_mean", "elite_first_action_std"):
            assert a[key] == b[key]


@pytest.mark.parametrize("backend", ["batched_semantic", "reference"])
@pytest.mark.parametrize("kind", ["clean", "sham"])
def test_shape_sensitive_forward_exposes_old_scalar_probe_but_controls_remain_exact(backend, kind):
    subject = _subject(backend).clone({"kind": kind})
    observation = physical_observation([0.7, 0.2])
    current_rng, previous_rng = np.random.RandomState(17), np.random.RandomState(17)
    subject.model.observed_batch_sizes.clear()
    actual = subject.plan(observation, current_rng, diagnostics=True)
    assert subject.model.observed_batch_sizes and set(subject.model.observed_batch_sizes) == {subject.cfg.pop_size}
    previous = _old_plan(subject, observation, previous_rng, diagnostics=True)
    assert 1 in subject.model.observed_batch_sizes
    assert any(not np.allclose(r["raw_delta"], r["active_delta"], atol=1e-7, rtol=1e-6)
               for r in previous[1]["iterations"])
    for row in actual[1]["iterations"]:
        np.testing.assert_array_equal(row["raw_delta"], row["active_delta"])
        assert row["delta_audit_scope"] == "same_input_batch_dtype_device_member"
        assert row["delta_audit_batch_size"] == subject.cfg.pop_size
        assert row["delta_audit_dtype"] == "torch.float32"
        assert row["delta_audit_device"] == "cpu"
    _compare_planning(actual, previous)
    assert current_rng.get_state()[2:] == previous_rng.get_state()[2:]
    np.testing.assert_array_equal(current_rng.get_state()[1], previous_rng.get_state()[1])


@pytest.mark.parametrize("backend", ["batched_semantic", "reference"])
@pytest.mark.parametrize("kind", ["clean", "sham"])
def test_ordinary_float32_model_normalization_has_exact_control_audit(backend, kind):
    subject = _subject(backend, shape_sensitive=False).clone({"kind": kind})
    assert subject.dtype == torch.float32
    assert type(subject.model) is EnsembleDynamics
    assert subject.normalization == NORMALIZATION
    observation = physical_observation([0.7, 0.2])
    current_rng, previous_rng = np.random.RandomState(17), np.random.RandomState(17)
    actual = subject.plan(observation, current_rng, diagnostics=True)
    previous = _old_plan(subject, observation, previous_rng, diagnostics=True)
    for row in actual[1]["iterations"]:
        np.testing.assert_array_equal(row["raw_delta"], row["active_delta"])
        assert row["delta_audit_dtype"] == "torch.float32"
        assert row["delta_audit_batch_size"] == subject.cfg.pop_size
    _compare_planning(actual, previous)
    assert current_rng.get_state()[2:] == previous_rng.get_state()[2:]
    np.testing.assert_array_equal(current_rng.get_state()[1], previous_rng.get_state()[1])


ACTIVE = [
    {"kind": "delta_scale", "scale": 0.9},
    {"kind": "delta_bias", "bias": [0.0, 0.0, 0.05]},
    {"kind": "member_lock", "member": 0},
    {"kind": "model_weight_noise", "layer": "all", "magnitude": 0.05, "seed": 991},
]


@pytest.mark.parametrize("backend", ["batched_semantic", "reference"])
@pytest.mark.parametrize("condition", ACTIVE, ids=[row["kind"] for row in ACTIVE])
def test_active_faults_still_have_real_witnesses_and_identical_policy_outputs(backend, condition):
    subject = _subject(backend).clone(condition)
    obs = physical_observation([0.7, 0.2])
    first, second = np.random.RandomState(17), np.random.RandomState(17)
    actual = subject.plan(obs, first, diagnostics=True)
    previous = _old_plan(subject, obs, second, diagnostics=True)
    _compare_planning(actual, previous)
    np.testing.assert_array_equal(first.get_state()[1], second.get_state()[1])
    assert first.get_state()[2:] == second.get_state()[2:]
    row = rollout(subject, {"theta": 0.7, "omega": 0.2, "env_seed": 92, "planner_seed": 17,
                            "elapsed_steps": 199}, metadata={"development_fixture": True, "primary_task_eligible": False})
    assert row["steps"] == 1 and row["process_error"] is None
    assert row["activation"]["component_read"] is True
    assert row["activation"]["changed_internal"] is True


@pytest.mark.parametrize("backend", ["batched_semantic", "reference"])
@pytest.mark.parametrize("condition", [
    {"kind": "delta_scale", "scale": 1.0}, {"kind": "delta_bias", "bias": [0.0, 0.0, 0.0]},
    {"kind": "model_weight_noise", "layer": "all", "magnitude": 0.0, "seed": 991}],
    ids=["identity_scale", "zero_bias", "zero_weight_noise"])
def test_noop_faults_are_not_falsely_activated_by_shape_sensitive_reference(backend, condition):
    subject = _subject(backend).clone(condition)
    result = rollout(subject, {"theta": 0.7, "omega": 0.2, "env_seed": 92, "planner_seed": 17,
                              "elapsed_steps": 199}, metadata={"development_fixture": True, "primary_task_eligible": False})
    assert result["process_error"] is None
    assert result["activation"]["component_read"] is True
    assert result["activation"]["changed_internal"] is False


@pytest.mark.parametrize("backend", ["batched_semantic", "reference"])
def test_full_200_step_control_rollouts_preserve_actions_returns_and_rng(backend):
    subject = _subject(backend)
    start = {"theta": 0.7, "omega": 0.2, "env_seed": 92, "planner_seed": 17, "elapsed_steps": 0}
    metadata = {"development_fixture": True, "primary_task_eligible": False}
    actual = rollout(subject, start, metadata=metadata)
    previous = rollout(_old_subject(subject), start, metadata=metadata)
    sham = rollout(subject.clone({"kind": "sham"}), start, metadata=metadata)
    assert actual["activation"]["changed_internal"] is False
    assert sham["activation"]["changed_internal"] is False
    assert previous["activation"]["changed_internal"] is True
    for other in (previous, sham):
        assert actual["steps"] == other["steps"] == 200
        assert actual["process_error"] is other["process_error"] is None
        for key in ("physical_states", "observations", "actions", "rewards"):
            np.testing.assert_array_equal(actual[key], other[key])
        for key in ("return", "task_return", "failure", "planner_rng_before", "planner_rng_after",
                    "environment_rng_before", "environment_rng_after"):
            assert actual[key] == other[key]
        for left, right in zip(actual["planner_diagnostics"], other["planner_diagnostics"]):
            _compare_planning((np.array([0.0]), left), (np.array([0.0]), right))


def _control_catalogue():
    result = {}
    for condition in ("clean", "sham"):
        rows = []
        for i, value in enumerate((-100.0, -500.0)):
            failure = value <= -300.0
            rows.append({"input_id": f"fixture_input_{i}", "clean_episode_id": f"clean_{i}",
                "fault_episode_id": f"{condition}_{i}", "clean_return": value, "fault_return": value,
                "clean_failure": failure, "fault_failure": failure, "induced_failure": False,
                "inherited_failure": failure, "behaviour_changed": False, "internal_changed": False,
                "draw_consumption_verified_matched": True,
                "status": "inactive" if condition == "clean" else "numerically_ineffective_or_noop"})
        result[condition] = {"cases": rows, "behavioural_cases": 0, "induced_failures": 0, "inherited_failures": 1}
    return result


def test_control_catalogue_accepts_genuine_inherited_baseline_failure():
    catalogue = _control_catalogue()
    assert catalogue["clean"]["cases"][1]["inherited_failure"] is True
    assert campaign.assert_control_catalogue(catalogue) is None


@pytest.mark.parametrize("problem", ["clean_internal", "sham_behavior", "sham_return", "unmatched_draws", "mixed_input_ids"])
def test_control_catalogue_rejects_audit_or_comparison_contradictions(problem):
    catalogue = _control_catalogue()
    if problem == "clean_internal":
        row = catalogue["clean"]["cases"][0]
        assert row["clean_episode_id"] == row["fault_episode_id"]
        row.update(internal_changed=True, status="masked")
    elif problem == "sham_behavior":
        catalogue["sham"]["cases"][0]["behaviour_changed"] = True
    elif problem == "sham_return":
        catalogue["sham"]["cases"][0]["fault_return"] -= 1.0
    elif problem == "unmatched_draws":
        catalogue["sham"]["cases"][0]["draw_consumption_verified_matched"] = False
    else:
        catalogue["sham"]["cases"][0]["input_id"] = "unmatched_fixture_input"
    with pytest.raises(PrerequisiteBlocked) as caught:
        campaign.assert_control_catalogue(catalogue)
    assert caught.value.category == "control_validation_mismatch"
    assert caught.value.details["violations"]


class _Heartbeat:
    def update(self, **counters):
        pass


def _tree_hashes(root):
    return {str(path.relative_to(root)): hash_file(path) for path in sorted(Path(root).rglob("*")) if path.is_file()}


def test_saved_control_panel_and_cached_recheck_with_full_development_episodes(tmp_path, monkeypatch):
    subject = _subject()
    config = StudyConfig(study_id=DEVELOPMENT_ID, development=True, device="cpu", validation_starts=2,
        conditions=("clean", "sham"), frameworks=("QD-Testing",), stages=("validation",),
        project_root=str(tmp_path / "revision"), local_work_root=str(tmp_path / "local"))
    source_id = DEVELOPMENT_ID
    catalogue = campaign.validate_fault_panel(config, subject, source_id, _Heartbeat())
    assert campaign.assert_control_catalogue(catalogue) is None
    for condition in ("clean", "sham"):
        assert len(catalogue[condition]["cases"]) == 2
        assert all(not row["internal_changed"] and not row["behaviour_changed"]
                   for row in catalogue[condition]["cases"])
    directory = config.result_root / "independent_validation"
    saved = directory / "fault_catalogue.json"
    assert read_json(saved) == catalogue
    before = _tree_hashes(directory)
    def no_new_execution(*args, **kwargs):
        raise AssertionError("Cached panel unexpectedly launched another environment context")
    monkeypatch.setattr(campaign, "MethodContext", no_new_execution)
    assert campaign.validate_fault_panel(config, subject, source_id, _Heartbeat()) == catalogue
    assert _tree_hashes(directory) == before
    bad = copy.deepcopy(catalogue)
    bad["clean"]["cases"][0].update(internal_changed=True, status="masked")
    atomic_json(saved, bad)
    metadata = directory / "catalogue_manifest.json"
    manifest = read_json(metadata); manifest["sha256"] = hash_file(saved); atomic_json(metadata, manifest)
    with pytest.raises(PrerequisiteBlocked) as caught:
        campaign.validate_fault_panel(config, subject, source_id, _Heartbeat())
    assert caught.value.category == "control_validation_mismatch"
