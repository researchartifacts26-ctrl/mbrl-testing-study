"""Bounded algorithm fixtures; NOT a validation of the user's ensemble checkpoint.

Tests exercise feedback, native fits, action channel semantics, monitor logic,
physical trace replay and interrupted/resumed method boundaries. A small analytic
Pendulum fixture avoids launching scientific production or subject learning.
"""
import contextlib
import copy
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from pets_revision import methods_guided as m


class Interrupted(RuntimeError):
    pass


class FixtureContext:
    def __init__(self, framework, cap=20, config=None, seed=123, backing=None, fail_after=None):
        self.framework, self.condition, self.rep = framework, "fixture_clean", 1
        self.identity = {"study": "development_fixture_not_production", "tester_rep": 1, "framework": framework}
        self.config = config or {}
        self.rng = np.random.default_rng(seed)
        self.cap, self.used = cap, 0
        self.subject = self.clean_subject = SimpleNamespace(model_id="fixture_model", controller_id="fixture_controller")
        self.backing = backing if backing is not None else {"episodes": {}, "fits": {}, "blobs": {}, "decisions": [], "notes": []}
        self.checkpoints = 0
        self.fail_after = fail_after
        self.training_assets = []

    @property
    def remaining(self):
        return self.cap - self.used

    def sample_start(self):
        near = self.rng.random() < .5
        return {"theta": float(self.rng.uniform(-.15, .15) if near else self.rng.uniform(1.8, 2.8)),
                "omega": float(self.rng.uniform(-.1, .1)), "env_seed": int(self.rng.integers(100000)),
                "planner_seed": int(self.rng.integers(100000)), "hook_seed": int(self.rng.integers(100000)),
                "elapsed_steps": 0}

    def execute(self, start, *, key, role="search", action_prefix=None, state_overrides=None, hook_spec=None, hook=None, **kwargs):
        request = m._digest([start, action_prefix, state_overrides, hook_spec, role])
        if key in self.backing["episodes"]:
            old_request, record = self.backing["episodes"][key]
            assert request == old_request, "Resume request changed"
            self.used += 1
            return copy.deepcopy(record)
        assert self.used < self.cap
        physical = np.asarray([start["theta"], start["omega"]], float)
        states, observations = [physical.tolist()], [[math.cos(physical[0]), math.sin(physical[0]), physical[1]]]
        actions, rewards, diagnostics, proposed, sent = [], [], [], [], []
        hook = hook if hook is not None else m.build_episode_hook(hook_spec) if hook_spec else None
        rng = np.random.default_rng(start.get("hook_seed", 0))
        overrides = {int(k): v for k, v in (state_overrides or {}).items()}
        prefix = [] if action_prefix is None else np.asarray(action_prefix).reshape(-1).tolist()
        for step in range(200):
            if step in overrides:
                physical = np.asarray(overrides[step], float)
                states[-1] = physical.tolist()
                observations[-1] = [math.cos(physical[0]), math.sin(physical[0]), physical[1]]
            obs = np.asarray(observations[-1], np.float32)
            observed = hook.observe(obs, physical, step, rng) if hook else obs
            perceived_theta = math.atan2(observed[1], observed[0])
            action = prefix[step] if step < len(prefix) else float(np.clip(-6 * perceived_theta - 2 * observed[2], -2, 2))
            proposed.append([action])
            sent.append(observed.tolist())
            if hook:
                action = float(hook.act(np.array([action], np.float32), observed, physical, step, rng)[0])
            action = float(np.clip(action, -2, 2))
            theta, omega = physical
            wrapped = m._wrap(theta)
            reward = -(wrapped ** 2 + .1 * omega ** 2 + .001 * action ** 2)
            next_omega = np.clip(omega + (.75 * 20 * math.sin(theta) + 3 * action) * .05, -8, 8)
            next_theta = theta + next_omega * .05
            grid = np.linspace(-2, 2, 9)
            q = -(wrapped ** 2 * 20 + omega ** 2 + .01 * grid ** 2)
            diagnostics.append({"action_value_grid": grid.tolist(), "action_value_estimates": q.tolist(),
                                "action_value_counts": [20] * 9, "action_value_projection_max_error": .1})
            physical = np.asarray([next_theta, next_omega])
            states.append(physical.tolist())
            observations.append([math.cos(next_theta), math.sin(next_theta), next_omega])
            actions.append([action]); rewards.append(float(reward))
        record = {"episode_id": key, "trace_id": key, "input_id": m._digest(start), "start": copy.deepcopy(start),
            "return": float(sum(rewards)), "failure": sum(rewards) <= -300, "steps": 200,
            "physical_states": states, "observations": observations, "observed_observations": sent,
            "actions": actions, "proposed_actions": proposed, "rewards": rewards,
            "planner_diagnostics": diagnostics, "hook_diagnostics": [] if hook is None else hook.diagnostics, "role": role}
        self.backing["episodes"][key] = (request, copy.deepcopy(record))
        self.used += 1
        return record

    def checkpoint(self, state):
        json.dumps(m._plain(state), allow_nan=False)
        self.backing["snapshot"] = copy.deepcopy((state, self.used, self.rng.bit_generator.state))
        self.checkpoints += 1
        if self.fail_after and self.checkpoints == self.fail_after:
            raise Interrupted("development-only forced interruption after durable method checkpoint")

    def load_state(self):
        if "snapshot" not in self.backing:
            return None
        state, self.used, rng = copy.deepcopy(self.backing["snapshot"])
        self.rng.bit_generator.state = rng
        return state

    def heartbeat(self, **kwargs):
        pass

    def decision(self, value):
        json.dumps(m._plain(value), allow_nan=False)
        self.backing["decisions"].append(value)

    def note(self, value):
        self.backing["notes"].append(value)

    def cost_scope(self, *args):
        return contextlib.nullcontext()

    def cached_fit(self, kind, key, fit_fn):
        identifier = m._digest([kind, key])
        if identifier not in self.backing["fits"]:
            self.backing["fits"][identifier] = fit_fn()
        return self.backing["fits"][identifier]

    def save_blob(self, key, value):
        pointer = m._digest(value)
        self.backing["blobs"][pointer] = copy.deepcopy(value)
        return pointer

    def load_blob(self, pointer):
        return copy.deepcopy(self.backing["blobs"][pointer])


def test_qd_guidance_and_resume_are_equivalent():
    cfg = {"initialization": 5, "bins": [5, 5]}
    direct = FixtureContext("QD-Testing", cap=18, config=cfg)
    expected = m.run_qd_testing(direct)
    first = FixtureContext("QD-Testing", cap=18, config=cfg, fail_after=8)
    with pytest.raises(Interrupted):
        m.run_qd_testing(first)
    resumed = FixtureContext("QD-Testing", cap=18, config=cfg, backing=first.backing)
    actual = m.run_qd_testing(resumed)
    assert actual == expected
    assert len(resumed.backing["episodes"]) == 18
    assert actual["guided_executions"] == 13
    assert len(actual["archive"]) > 1
    assert {r[1]["start"]["planner_seed"] for r in resumed.backing["episodes"].values()} == {actual["fixed_draws"]["planner_seed"]}


def test_numeric_channels_and_mas_do_not_discretize_actions():
    rng = np.random.default_rng(6)
    attack = {"kind": "nr_rl", "channel": "action", "magnitude": "space", "direction": "same", "strength": .1}
    hook = m.build_episode_hook(attack)
    assert np.allclose(hook.act(np.array([.1234]), np.zeros(3), [0., 0.], 0, rng), [.5234])
    assert np.array_equal(m.perturb_numeric(np.zeros(3), {**attack, "magnitude": "value"}, rng, [2, 2, 16]), np.zeros(3))
    observed_hook = m.build_episode_hook({**attack, "channel": "observation"})
    observed = observed_hook.observe(np.array([.6, .8, .4]), [math.atan2(.8, .6), .4], 0, rng)
    assert not np.isclose(observed[0] ** 2 + observed[1] ** 2, 1)
    mas = m.build_episode_hook({"kind": "nr_mas", "channel": "action", "strength": .1, "iterations": 25, "step_fraction": .1})
    altered = float(mas.act(np.array([.2]), np.zeros(3), [0, 0], 0, rng)[0])
    assert .2 < altered <= .600001
    assert -.001 * altered ** 2 < -.001 * .2 ** 2


def test_nr_grid_keeps_shared_controls_and_independent_attack_streams():
    ctx = FixtureContext("NR-RL", cap=22, config={"strengths": [.1], "cases_per_profile": 1})
    result = m.run_nr_rl(ctx)
    assert result["physical_executions"] == 20  #18 black-box +1MAS +1control
    assert len(result["profiles"]) == 19
    assert all(p["controls_shared_across_profiles"] for p in result["profiles"])
    assert set(result["operator_ineligible"]) == {"FGSM_actor_loss", "PGD_actor_loss"}


def test_dlbt_real_ioalergia_and_feedback_pipeline():
    ctx = FixtureContext("DLBT", cap=16, config={"learning_executions": 4,
        "targets": ["positive_mid_angle", "inverted"], "setup_limit": 5})
    result = m.run_dlbt(ctx)
    assert result["learned_states"] > 0
    assert len(result["results"]) == 2
    assert result["continuous_action_abstraction"]["physical_actions_changed_during_learning"] is False
    assert all(r["truth"] is False for r in result["results"])
    assert ctx.used <= 16
    assert all(len(r[1]["actions"]) == 200 for r in ctx.backing["episodes"].values())


def test_dlbt_failed_setup_cannot_become_late_success():
    model = {"initial": "root", "states": [
        {"id": "root", "output": "initial", "transitions": {"reset": [{"target": "s", "probability": 1.}]}},
        {"id": "s", "output": "state:6:4:0:0", "transitions": {"4": [{"target": "s", "probability": 1.}]}}]}
    spec = {"kind": "dlbt", "model": model, "policy": {"s": {"1": 4}}, "target": "inverted",
            "angle_bins": 12, "velocity_bins": 8, "setup_limit": 1, "action_grid": np.linspace(-2, 2, 9).tolist()}
    hook = m.build_episode_hook(spec)
    rng = np.random.default_rng(3)
    hook.act(np.array([0.]), np.array([1., 0., 0.]), [0., 0.], 0, rng)
    hook.act(np.array([0.]), np.array([1., 0., 0.]), [0., 0.], 1, rng)
    hook.act(np.array([0.]), np.array([-1., 0., 0.]), [math.pi, 0.], 2, rng)
    assert hook.target_step is None
    assert hook.setup_failed
    # A new unsafe observation absent from the fitted model is inconclusive,
    # never a fabricated simulator process error or successful target handoff.
    hook = m.build_episode_hook(spec)
    hook.cumulative_cost = 301.
    hook.act(np.array([0.]), np.array([1., 0., 0.]), [0., 0.], 0, rng)
    assert hook.setup_failed and hook.target_step is None


def _training_asset(ctx):
    data_ctx = FixtureContext("Indago", cap=40, seed=5)
    records = []
    for index in range(30):
        record = data_ctx.execute(data_ctx.sample_start(), key=f"fixture_training/{index}", role="training")
        record.update(phase="learning", training_epoch=index)
        records.append(record)
    return {"training_instance_id": "fixture_training_identity", "training_trace": records,
            "subject": ctx.subject, "manifest": {"development_fixture_only": True},
            "request": {"operators": [], "training_block": 1}}


def test_indago_real_saliency_fit_and_epoch_resume():
    cfg = {"epochs": 5, "search_iterations": 3, "neighborhood_size": 3, "filter_fraction": 0., "fit_checkpoint_epochs": 1}
    direct = FixtureContext("Indago", cap=4, config=cfg)
    asset = _training_asset(direct)
    direct.training_assets = [asset]
    expected = m.run_indago(direct)
    assert expected["status"] == "complete"
    assert expected["fit"]["configuration_disjoint"]
    assert expected["saliency_inactive_searches"] < 4
    first = FixtureContext("Indago", cap=4, config=cfg, fail_after=3)
    first.training_assets = [asset]
    with pytest.raises(Interrupted):
        m.run_indago(first)
    resumed = FixtureContext("Indago", cap=4, config=cfg, backing=first.backing)
    resumed.training_assets = [asset]
    actual = m.run_indago(resumed)
    assert actual == expected
    for key in direct.backing["episodes"]:
        assert direct.backing["episodes"][key] == resumed.backing["episodes"][key]


def test_mosa_keeps_preference_objective_extrema():
    order = m.mosa_order([[0, 5], [5, 0], [2, 2], [3, 3]])
    assert set(order[:2]) == {0, 1}
    assert order.index(2) < order.index(3)


def test_starla_rf_mosa_mutation_and_archive_replay():
    ctx = FixtureContext("STARLA", cap=42, seed=17, config={"initial_population": 20,
        "population_size": 6, "generations": 3, "archive_replay_reserve": 5,
        "forest_trees": 10, "abstraction_level": 100.})
    result = m.run_starla(ctx)
    assert result["status"] == "complete", result
    assert result["mutation_executions"] > 0
    assert result["replayed_candidates"] > 0
    assert result["certainty_objective"] is None
    assert result["native_Q_head_available"] is False
    assert result["classifier_diagnostics"]["nonconstant_trees"] > 0
    assert any(d["physical_replay_valid"] for d in result["replay_results"])


def test_starla_rejects_missing_candidate_bin_evidence():
    ctx = FixtureContext("STARLA", cap=1)
    row = ctx.execute(ctx.sample_start(), key="one")
    row["planner_diagnostics"][0]["action_value_estimates"][0] = None
    with pytest.raises(ValueError, match="coverage"):
        m.starla_abstract_states(row, 25.)


def test_sbf_dfs_reference_and_fuzz_feedback_pipeline():
    ctx = FixtureContext("SBF", cap=40, config={"fuzz_population": 4, "fuzz_generations": 4})
    result = m.run_sbf(ctx)
    assert result["status"] == "complete", result
    assert result["reference_search_executions"] >= 1
    assert result["fuzz_executions"] == 14
    assert result["performance_pairs"] == 3
    assert result["fuzz_state_coverage_cells"] > 1
    assert ctx.used <= 40
    assert all(len(r[1]["actions"]) == 200 for r in ctx.backing["episodes"].values())


def test_sbf_backtracking_is_feedback_not_random_resampling():
    ctx = FixtureContext("SBF", cap=1)
    start = ctx.sample_start(); start.update(theta=2.6, omega=0.)
    row = ctx.execute(start, key="failed", action_prefix=[0.] * 200)
    visited, branches = {}, []
    prefix, diagnostic = m.sbf_next_dfs_prefix(row, visited, branches, m.DEFAULTS["SBF"])
    assert diagnostic["first_unsafe_step"] is not None
    assert prefix is not None and len(prefix) <= diagnostic["first_unsafe_step"]
    assert branches and visited
    assert any(b["direct_irreversible_monitor_violation"] for b in branches)
