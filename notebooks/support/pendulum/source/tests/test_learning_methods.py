"""Bounded development verification; no user's checkpoint or production claim.

Statistical tests use analytically specified synthetic distributions. Pipeline
fixtures deliberately replace physical execution/training and only verify
dispatch, native prerequisites, population units and episode-boundary recovery.
The root integration suite separately exercises real task/trainer fixtures.
"""
from __future__ import annotations
import copy
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace
import numpy as np
import pytest
from scipy import stats

from pets_revision._learning_stats import (
    SequentialPermutation, conditional_boundaries, fuzzy_membership, fuzzy_compliance,
    fuzzy_trend, cusum_l1_test, rlmutation_source_test, muprl_pair_test, muprl_population,
    seed_for, stable_id,
)
from pets_revision._learning_common import base_training_request, deterministic_starts
from pets_revision._learning_population import (rlmutation_configurations, muprl_configurations,
    fit_failure_predictor, predictor_scores, _population_records)
from pets_revision.methods_learning import (run_adastop, run_foracle, run_cusum,
    run_alphatest, run_rlmutation, run_muprl, planned_training_requests, prerequisite_plan)


@dataclass
class FixtureConfig:
    ensemble_size: int = 5
    hidden_dim: int = 128
    horizon: int = 20
    pop_size: int = 400
    elite_frac: float = 0.2
    num_iters: int = 4
    action_low: float = -2.0
    action_high: float = 2.0
    init_std: float = 1.0


def fixture_subject(request=None, sid="development_fixture_baseline"):
    return SimpleNamespace(cfg=FixtureConfig(), model_id=sid, subject_id=sid,
                           controller_id="development_fixture_controller", request=request or {})


class FixtureContext:
    """Persistent scope-index protocol model, with explicitly synthetic scores."""
    def __init__(self, framework, config=None, *, block=1, shared=None, ledger=None, first=False, finalize=False):
        self.framework, self.condition, self.rep = framework, "clean", block
        self.config = copy.deepcopy(config or {})
        self.training_block, self.native_finalize, self.is_first_validation = block, finalize, first
        self.identity = {"fixture": True, "framework": framework, "training_block": block}
        self.clean_subject = fixture_subject(); self.subject = self.clean_subject
        self.cap = 500; self.scope_counts = {"evaluation": 0, "native_evaluation": 0, "native_population_evaluation": 0}
        self.rng = np.random.default_rng(10)
        self.shared = shared if shared is not None else {"assets": {}, "new_requests": []}
        self.ledger = ledger if ledger is not None else {"state": None, "rows": {}, "positions": {}, "notes": [], "decisions": []}
        self.population_records = []; self.prior_native_results = self.population_records
        self.fail_after = None; self.calls = 0

    @property
    def training_assets(self): return list(self.shared["assets"].values())
    @property
    def used(self): return self.scope_counts["evaluation"]
    @property
    def remaining(self): return self.cap - self.used
    def heartbeat(self, **kwargs): pass
    def cost_scope(self, name): return nullcontext()
    def note(self, row): self.ledger["notes"].append(copy.deepcopy(row))
    def decision(self, row): self.ledger["decisions"].append(copy.deepcopy(row))
    def cached_fit(self, kind, scientific_key, fit_fn):
        fits = self.shared.setdefault("fits", {})
        key = stable_id([kind, scientific_key])
        if key not in fits: fits[key] = fit_fn()
        return fits[key]
    def checkpoint(self, state):
        self.ledger["state"] = {"method": copy.deepcopy(state), "counts": copy.deepcopy(self.scope_counts)}
    def load_state(self):
        if self.ledger["state"] is None: return None
        self.scope_counts = copy.deepcopy(self.ledger["state"]["counts"])
        return copy.deepcopy(self.ledger["state"]["method"])
    def prepare(self, request):
        tid = stable_id(request, "fixture_training")
        if tid in self.shared["assets"]: return self.shared["assets"][tid]
        self.shared["new_requests"].append(copy.deepcopy(request))
        total = int(request["episodes"]) + int(request["warmup_episodes"])
        starts = deterministic_starts(request["training_seed"], total)
        traces = []
        recipe = request.get("reward_policy")
        for i, start in enumerate(starts):
            theta, omega = (recipe["anchors"][0] if recipe else [start["theta"], start["omega"]])
            action = recipe["actions"][0] if recipe else 0.0
            obs = [[np.cos(theta), np.sin(theta), omega], [np.cos(theta), np.sin(theta), omega]]
            traces.append({"development_fixture": True, "start": start,
                           "physical_states": [[theta, omega], [theta, omega]], "observations": obs,
                           "actions": [[action]], "rewards": [-1.0], "return": -1.0,
                           "phase": "warmup" if i < request["warmup_episodes"] else "learning",
                           "training_epoch": i - request["warmup_episodes"] + 1,
                           "trace_id": f"{tid}_{i}", "episode_id": f"{tid}_{i}"})
        asset = {"training_instance_id": tid, "subject": fixture_subject(request, tid), "request": copy.deepcopy(request),
                 "manifest": {"request": copy.deepcopy(request), "training_starts": starts},
                 "training_trace": traces, "checkpoints": {}}
        self.shared["assets"][tid] = asset
        return asset
    def execute(self, start, **kwargs):
        scope = kwargs.get("budget_scope", "evaluation")
        position = self.scope_counts[scope]
        subject = kwargs.get("subject") or self.subject
        request = {"start": start, "key": kwargs.get("key"), "scope": scope, "position": position,
                   "subject": subject.subject_id, "env": kwargs.get("env_options") or {},
                   "planner": kwargs.get("planner_options") or {}}
        rid = stable_id(request, "fixture_execution")
        prior = self.ledger["positions"].get((scope, position))
        if prior is not None: assert prior == rid, "Incompatible resumed request order"
        if rid not in self.ledger["rows"]:
            env = kwargs.get("env_options") or {}
            config = subject.request
            block = int(config.get("training_block", 1))
            value = -100.0 + block * 0.25 + (int(start["planner_seed"]) % 7) * 0.01
            # Alpha continuation fixture: changed mass eventually defeats
            # adaptation, while actual baseline remains capable.
            if self.framework == "AlphaTest":
                value -= max(0, float(env.get("m", 1)) - 1) * 200
            elif self.framework == "RLMutation":
                active = []
                for op in config.get("operators", []):
                    name = op["operator"]
                    active.append((name == "M" and env.get("m", 1) > 1.2) or
                                  (name == "Ra" and env.get("l", 1) > 1.2) or
                                  (name == "R" and env.get("m", 1) < 0.8) or name == "ILF")
                if active and (all(active) if len(active) > 1 else active[0]): value -= 150
            elif self.framework == "μPRL":
                ops = config.get("operators", [])
                if ops and abs(float(start["theta"])) < 2.1: value -= 300
            T = 20
            theta, omega = float(start["theta"]), float(start["omega"])
            obs = np.tile([np.cos(theta), np.sin(theta), omega], (T + 1, 1))
            rows = {"development_fixture": True, "return": value, "failure": value <= -300,
                    "steps": T, "observations": obs, "physical_states": np.tile([theta, omega], (T + 1, 1)),
                    "actions": np.zeros((T, 1)), "rewards": np.repeat(value / T, T),
                    "episode_id": rid, "trace_id": rid, "input_id": stable_id(start, "fixture_input"),
                    "start": copy.deepcopy(start), "planner_diagnostics": [{"projection_error": 0.1}]}
            self.ledger["rows"][rid] = rows; self.ledger["positions"][(scope, position)] = rid
        self.scope_counts[scope] += 1; self.calls += 1
        if self.fail_after is not None and self.calls == self.fail_after:
            raise RuntimeError("development_fixture_interrupt")
        return copy.deepcopy(self.ledger["rows"][rid])


def test_adastop_identity_sequential_resume_and_equal_null():
    cfg = {"scores_per_arm_per_look": 3, "permutations": 1000}
    full = FixtureContext("AdaStop", cfg); full.cap = 24
    expected = run_adastop(full)
    interrupted = FixtureContext("AdaStop", cfg); interrupted.cap = 24; interrupted.fail_after = 9
    with pytest.raises(RuntimeError, match="fixture_interrupt"): run_adastop(interrupted)
    resumed = FixtureContext("AdaStop", cfg, ledger=interrupted.ledger); resumed.cap = 24
    actual = run_adastop(resumed)
    assert actual == expected
    assert len(resumed.ledger["rows"]) == len(full.ledger["rows"]) == 24
    assert actual["native_decisions"][0]["training_population_inference"] is False
    seq = SequentialPermutation(2, 3, 1000, 0.05, 100, arms=3)
    for _ in range(3): out = seq.add_block(np.zeros((3, 2)))
    assert out["decisions"] == ["no_difference_detected"] * 3


def test_survivor_probability_denominator_and_alpha_spending():
    matrix = np.array([[0, 0], [1, 1], [2, 1], [3, 10], [4, 2], [5, 3], [6, 4], [7, 5], [8, 6], [9, 7]], float)
    result = conditional_boundaries(matrix, 0.2, 2)
    assert result["total_spent"] <= 0.2
    assert sum(result["alpha_expenditure"]) == result["total_spent"]


def test_fuzzy_source_support_state_filter_and_trend():
    recipe = {"anchors": [[0, 0], [np.pi / 2, 0]], "actions": [2, -2],
              "state_radius": 0.25, "action_scale": 4}
    ms, ma, product_value = fuzzy_membership([[0, 0], [-np.pi, 0]], [[-2], [0]], recipe)
    assert ms.tolist() == [1.0, 0.0]
    assert product_value.tolist() == [0.0, 0.0]
    compliant = fuzzy_compliance([{"physical_states": [[0, 0]], "actions": [[-2]]}], recipe)
    assert compliant["eligible_step_counts"] == [1]  # State filtering, not action/product filtering.
    assert compliant["series"] == [0.0]
    assert fuzzy_trend([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], 2)["native_pass"] is True
    assert fuzzy_trend([0.6, 0.5, 0.4, 0.3, 0.2, 0.1], 2)["native_pass"] is False


def make_statistical_mdp(change=False):
    rng = np.random.default_rng(501)
    rows = []
    for _ in range(30):
        T = 30
        theta = rng.uniform(-np.pi, np.pi, T + 1); velocity = rng.uniform(-4, 4, T + 1)
        actions = rng.choice([-1, 1], T)
        rewards = 2 * actions + 0.4 * velocity[:-1] + rng.normal(0, 0.4, T)
        if change: rewards[T // 2:] += 12
        rows.append({"observations": np.c_[np.cos(theta), np.sin(theta), velocity],
                     "actions": actions[:, None], "rewards": rewards})
    return rows


def test_cusum_native_fqi_bootstrap_positive_negative_and_projection_gate():
    kw = dict(seed=333, splits=[0.4, 0.5, 0.6], gamma=0.3, angular_order=0, velocity_order=1,
              bootstrap_samples=399, bootstrap_batch=32, max_iterations=300)
    null = cusum_l1_test(make_statistical_mdp(False), [-1, 1], **kw)
    alternative = cusum_l1_test(make_statistical_mdp(True), [-1, 1], **kw)
    assert null["status"] == "conditional_asymptotic_decision"
    assert null["p_value"] > 0.05
    assert alternative["p_value"] < 0.05
    broken = make_statistical_mdp(False); broken[0]["actions"][0] = 0
    assert cusum_l1_test(broken, [-1, 1], **kw)["reason"] == "dataset_actions_not_on_declared_grid"


def test_cusum_does_not_repeat_completed_fits(monkeypatch):
    import pets_revision.methods_learning as module
    calls = []
    def fit(*args, **kwargs):
        calls.append(1); return {"status": "fixture", "p_value": 0.5, "statistic": 0.0}
    monkeypatch.setattr(module, "cusum_l1_test", fit)
    interrupted = FixtureContext("CUSUM-RL", {"episodes_per_control": 2})
    interrupted.fail_after = 3
    with pytest.raises(RuntimeError): run_cusum(interrupted)
    assert len(calls) == 1
    resumed = FixtureContext("CUSUM-RL", {"episodes_per_control": 2}, ledger=interrupted.ledger)
    result = run_cusum(resumed)
    assert len(calls) == 2
    assert len(result["native_decisions"]) == 2
    assert len(resumed.ledger["rows"]) == 4


def test_native_statistics_undefined_values_and_pair_units():
    constant = rlmutation_source_test([-10] * 10, [-20] * 10)
    assert constant["p_value"] is None and constant["native_killed"] is None
    x, y = np.arange(10.0) - 100, np.arange(10.0) - 120
    result = rlmutation_source_test(x, y)
    assert result["native_killed"] is True
    assert result["ratio_rule_proportion"] is None
    variance = np.var(x, ddof=1)
    expected = 2 * stats.norm.sf(20 / np.sqrt(variance * 0.2))
    assert result["p_value"] == pytest.approx(expected)
    pair = muprl_pair_test([False] * 20, [True] * 12 + [False] * 8)
    assert pair["native_killed"] is True
    assert pair["mutant_failure_given_original_success"] == 0.6
    assert muprl_population([pair] * 9)["status"] == "pending_population"
    assert muprl_population([pair] * 10)["trivial"] is False
    weaker = muprl_pair_test([True] * 20, [False] * 20)
    assert weaker["native_killed"] is False and weaker["original_weaker"]
    assert muprl_population([weaker] * 10)["kill_rate"] is None


def test_training_identity_shared_original_and_nei_sls_phase_semantics():
    a = FixtureContext("RLMutation", block=1)
    b = FixtureContext("μPRL", block=1)
    assert base_training_request(a) == base_training_request(b)
    a.rep = 9
    assert base_training_request(a) == base_training_request(b)
    configs = muprl_configurations()
    assert len(configs) == 10 and len({c["id"] for c in configs}) == 10
    for config in configs:
        if config["operator"] == "SLS":
            assert config["updates"]["episodes"] + config["updates"]["warmup_episodes"] == 25
        else:
            assert config["value"] < 20
    plan = prerequisite_plan()
    assert plan["static_unique_training_jobs"] == 220
    assert plan["exact_prefix_reuse_candidates"] == 50
    assert plan["static_new_full_learning_jobs_if_all_compatible_NEI_prefixes_available"] == 170
    assert planned_training_requests(a, "RLMutation")[0] == planned_training_requests(b, "μPRL")[0]
    changed = prerequisite_plan({"method_settings": {"μPRL": {"learner": {"learning_rate": 0.002}}}})
    assert changed["static_unique_training_jobs"] == 230
    assert changed["first_validation_unique_training_jobs_upper_bound"] == 35
    assert changed["plans"][0]["shared_original_profiles_compatible"] is False


def test_f_oracle_actual_learning_trace_pipeline_and_reuse():
    first = FixtureContext("F-Oracle", {"intended_policies": 2, "training_epochs": 8, "window": 3})
    result = run_foracle(first)
    assert result["status"] == "complete"
    assert len(first.shared["new_requests"]) == 2
    changed = FixtureContext("F-Oracle", {**first.config, "program_operators": [
        {"operator": "ILF", "value": "l1"}, {"operator": "PAC", "value": "tanh"},
        {"operator": "POC", "value": "sgd"}]})
    declared = planned_training_requests(changed, "F-Oracle")
    run_foracle(changed)
    assert declared == changed.shared["new_requests"]
    assert all((r["loss"], r["activation"], r["optimizer"]) == ("l1", "tanh", "sgd") for r in declared)
    assert all(r["reward_policy"]["kind"] == "fuzzy_intended" for r in first.shared["new_requests"])
    other = FixtureContext("F-Oracle", first.config, shared=first.shared)
    other.rep = 10
    again = run_foracle(other)
    assert again["population_verdict_id"] == result["population_verdict_id"]
    assert len(first.shared["new_requests"]) == 2


def test_alpha_real_preparation_first_point_and_resume():
    cfg = {"parameters": {"m": [1.0, 2.0], "l": [1.0, 2.0]}, "baseline_episodes": 2,
           "multiplier_episodes": 2, "adaptation_restarts": 3, "evaluation_episodes": 2,
           "max_search_points": 30, "max_binary_iterations": 4, "grid_size": 7}
    first = FixtureContext("AlphaTest", cfg, first=True)
    partial = run_alphatest(first)
    assert partial["status"] == "pending_frontier"
    assert len(first.shared["new_requests"]) == 3
    assert all(r["origin"] == "recovered_continuation" for r in first.shared["new_requests"])
    continued = FixtureContext("AlphaTest", cfg, shared=first.shared, ledger=first.ledger)
    final = run_alphatest(continued)
    assert final["status"] == "complete"
    assert final["native_decisions"][0]["complete_frontier"] is True
    assert final["native_decisions"][0]["dominance_skips"] == 0


def test_population_blocks_pending_then_real_rl_boundary_and_hom_paths():
    cfg = {"training_blocks": 2, "probabilities": [1.0], "evaluation_episodes": 2,
           "boundary_depth": 0, "include_higher_order": True, "max_higher_order_combinations": 10}
    shared = {"assets": {}, "new_requests": []}; records = []
    for block in (1, 2):
        ctx = FixtureContext("RLMutation", cfg, block=block, shared=shared)
        ctx.population_records = copy.deepcopy(records)
        result = run_rlmutation(ctx)
        assert result["status"] in {"pending_population", "pending_native_finalization"}
        records.append(result["block_evidence"])
    count_before = len(shared["new_requests"])
    final_ctx = FixtureContext("RLMutation", cfg, shared=shared, finalize=True)
    final_ctx.population_records = records
    final = run_rlmutation(final_ctx)
    assert final["status"] == "complete"
    decision = final["native_decisions"][0]
    assert len(decision["boundary_environments"]) == 5
    assert decision["higher_order_results"]  # Actual additional combined-operator prepare calls.
    assert len(shared["new_requests"]) > count_before
    assert all(r["property_decisions_complete"] for r in decision["higher_order_results"])


def test_mu_population_preparation_replay_and_generator_paths():
    cfg = {"training_blocks": 2, "configurations_per_operator": 2, "weak_candidates": 12,
           "suite_size": 5, "strong_suite_size": 5, "strong_candidate_pool": 10,
           "predictor_epochs": 3, "predictor_hidden": 4}
    shared = {"assets": {}, "new_requests": []}; records = []
    for block in (1, 2):
        ctx = FixtureContext("μPRL", cfg, block=block, shared=shared)
        ctx.population_records = copy.deepcopy(records)
        result = run_muprl(ctx)
        records.append(result["block_evidence"])
        assert all(m["training_prefix_verified"] for m in result["block_evidence"]["mutants"])
    final_ctx = FixtureContext("μPRL", cfg, shared=shared, finalize=True)
    final_ctx.population_records = records
    result = run_muprl(final_ctx)
    assert result["status"] == "complete"
    output = result["native_decisions"][0]
    assert len(output["selected_configurations"]) == 2
    assert len(output["generator_evidence"]) == 4
    assert all(p["status"] == "fitted" for p in output["predictors"].values())


def test_predictor_one_class_remains_explicitly_inconclusive():
    starts = deterministic_starts(4, 12)
    result = fit_failure_predictor(starts, [False] * len(starts), 3, epochs=1)
    assert result["status"] == "inconclusive_one_class_training_data"
    with pytest.raises(ValueError): predictor_scores(result, starts)
