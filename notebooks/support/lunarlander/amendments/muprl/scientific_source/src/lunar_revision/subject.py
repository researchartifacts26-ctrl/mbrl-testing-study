"""Resident MuZero subject, source-preserving MCTS and episode evidence.

The upstream network and MCTS classes are loaded from pinned, hashed files.
Selecting only inference AST definitions removes Ray actor/learner imports but
does not rewrite their algorithm. An isolated NumPy facade supplies precisely
the RandomState choice/dirichlet operations used by the original search.
"""
from __future__ import annotations

import ast
import copy
import importlib.util
import math
import sys
import time
import types
from pathlib import Path

import numpy as np

from .environment import GameEpisode, physical_snapshot, terminal_outcome, validate_case
from .provenance import (ProvenanceError, canonical_id, check_source_tree, json_write,
                         recover_manifest, resolve_subject_directory, safe_torch_load,
                         select_checkpoint, stage_checkpoint)


FAULT_RECIPES = {
    "clean": {"target": None, "operator": "none", "magnitude": 0,
              "fault_specificity": "clean_control", "mbrl_specific": False},
    "sham": {"target": "recurrent_hidden_state", "operator": "add_zero", "magnitude": 0,
             "fault_specificity": "sham_control_at_recurrent_model_site", "mbrl_specific": False},
    "dynamics_latent_scale": {"target": "recurrent_hidden_state_out", "operator": "multiply", "magnitude": 0.5,
                              "fault_specificity": "learned_recurrent_dynamics_model", "mbrl_specific": True},
    "dynamics_action_alias": {"target": "recurrent_action_input", "operator": "replace_with_action_zero", "magnitude": 0,
                              "fault_specificity": "learned_recurrent_dynamics_action_conditioning", "mbrl_specific": True},
    "reward_sign": {"target": "recurrent_reward_logits", "operator": "reverse_symmetric_support", "magnitude": -1,
                    "fault_specificity": "learned_reward_model_used_in_planning", "mbrl_specific": True},
    "value_sign": {"target": "initial_and_recurrent_value_logits", "operator": "reverse_symmetric_support", "magnitude": -1,
                   "fault_specificity": "planning_used_value_component_shared_with_model_free_RL", "mbrl_specific": False},
    "planner_discount_zero": {"target": "search_backup_and_ucb_discount", "operator": "set_discount", "magnitude": 0,
                              "fault_specificity": "model_based_search_backup_and_selection", "mbrl_specific": True},
}


class _NumpyFacade:
    def __init__(self, rng):
        self.random = rng

    def __getattr__(self, key):
        return getattr(np, key)


def _load_module(name, path, package=False):
    spec = importlib.util.spec_from_file_location(name, str(path),
            submodule_search_locations=[str(Path(path).parent)] if package else None)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_upstream(source_root):
    """Load exact source implementations without starting Ray or training workers."""
    import torch
    source_root = Path(source_root)
    identity = check_source_tree(source_root)
    namespace = "_lunar_upstream_" + identity["source_id"][:14]
    pkg = types.ModuleType(namespace)
    pkg.__path__ = [str(source_root)]
    sys.modules[namespace] = pkg
    games = types.ModuleType(namespace + ".games")
    games.__path__ = [str(source_root / "games")]
    sys.modules[namespace + ".games"] = games
    models = _load_module(namespace + ".models", source_root / "models.py")
    game = _load_module(namespace + ".games.lunarlander", source_root / "games/lunarlander.py")
    game._revision_source_sha256 = identity["files"]["games/lunarlander.py"]
    tree = ast.parse((source_root / "self_play.py").read_text())
    selected = [node for node in tree.body if isinstance(node, ast.ClassDef) and
                node.name in {"MCTS", "Node", "MinMaxStats"}]
    select_action = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "SelfPlay":
            select_action = next((copy.deepcopy(f) for f in node.body if
                                  isinstance(f, ast.FunctionDef) and f.name == "select_action"), None)
    if {n.name for n in selected} != {"MCTS", "Node", "MinMaxStats"} or select_action is None:
        raise ProvenanceError("Pinned source does not expose audited MCTS/Node/MinMaxStats/SelfPlay.select_action.")
    select_action.decorator_list = []
    extracted = ast.Module(body=selected + [select_action], type_ignores=[])
    ast.fix_missing_locations(extracted)
    scope = {"math": math, "numpy": _NumpyFacade(np.random.RandomState(0)),
             "torch": torch, "models": models, "__name__": namespace + ".inference"}
    exec(compile(extracted, str(source_root / "self_play.py"), "exec"), scope)
    return models, game, scope, identity


def _serial_config(config):
    out = {}
    for key, value in vars(config).items():
        if isinstance(value, Path):
            value = str(value)
        if isinstance(value, tuple):
            value = list(value)
        if isinstance(value, (str, int, float, bool, list, dict)) or value is None:
            out[key] = value
    # Results path is generated at import time; do not let it create a new
    # scientific identity on every runtime restart.
    out.pop("results_path", None)
    return out


def place_network(network, device):
    """Place one worker's network without stale DataParallel device routing.

    The pinned source wraps individual subnetworks in DataParallel. Moving
    their parameters with ``.to('cpu')`` does not update the wrapper's CUDA
    device_ids, so a CPU probe cloned from a CUDA model can fail in forward().
    This harness assigns one device per worker. Retain every wrapper/module
    and its checkpoint keys, but use DataParallel's existing direct-forward
    path on that device; no scatter, replication or numerical rewrite occurs.
    """
    import torch
    target = torch.device(device)
    if target.type == "cuda" and target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())
    network.to(target)
    for module in network.modules():
        if isinstance(module, torch.nn.DataParallel):
            # DataParallel.forward calls module directly for an empty list.
            # Keeping the wrapper preserves every '.module.' state-dict key.
            module.device_ids = []
            module.src_device_obj = target
            module.output_device = target.index if target.type == "cuda" else None
    return network


def _finite_logits(value):
    import torch
    # A categorical zero probability legitimately has logit -inf, including
    # MuZero's initial reward. Reject NaN/+inf/all--inf, not supported zeros.
    return not bool(torch.isnan(value).any() or torch.isposinf(value).any()) and bool(torch.isfinite(value).any(dim=-1).all())


class FaultView:
    """Inference-boundary fault recipe over a shared immutable network."""
    def __init__(self, network, condition, config, models):
        import torch
        if condition not in FAULT_RECIPES:
            raise ValueError(f"Unknown fault condition {condition!r}")
        self.base, self.condition, self.config, self.models = network, condition, config, models
        self.initial_queries, self.recurrent_queries = 0, 0
        self.component_reads = 0
        device = next(network.parameters()).device
        self.changed_queries = torch.zeros((), dtype=torch.int64, device=device)
        self.max_abs_change = torch.zeros((), device=device)
        self.invalid_output = torch.zeros((), dtype=torch.bool, device=device)
        self.samples = []
        self._altered_hidden_storage = set()
        self.altered_hidden_consumptions = 0

    def parameters(self, *args, **kwargs):
        return self.base.parameters(*args, **kwargs)

    def _observe_change(self, before, after, phase):
        import torch
        self.component_reads += 1
        changed = torch.ne(before, after).any()
        self.changed_queries += changed.to(torch.int64)
        difference = torch.where(torch.isfinite(before) & torch.isfinite(after),
                                 (before-after).abs(), torch.zeros_like(before))
        self.max_abs_change = torch.maximum(self.max_abs_change, difference.max().float())
        if len(self.samples) < 4:
            self.samples.append({"phase": phase,
                "before": before.detach().flatten()[:24].cpu().tolist(),
                "after": after.detach().flatten()[:24].cpu().tolist()})

    def _check(self, outputs):
        import torch
        value, reward, policy, hidden = outputs
        # Accumulate on device and synchronize once per decision. Per-query
        # .item() validity checks would add many unnecessary GPU synchronizations.
        for x in (value, reward, policy):
            self.invalid_output.logical_or_(torch.isnan(x).any() | torch.isposinf(x).any() |
                                            (~torch.isfinite(x).any(dim=-1)).any())
        self.invalid_output.logical_or_((~torch.isfinite(hidden)).any())
        return outputs

    def check_integrity(self):
        if bool(self.invalid_output.cpu()):
            raise FloatingPointError("Nonfinite MuZero model output; no silent random/action fallback.")

    def initial_inference(self, observation):
        self.initial_queries += 1
        value, reward, policy, hidden = self._check(self.base.initial_inference(observation))
        if self.condition == "value_sign":
            altered = value.flip(-1)
            self._observe_change(value, altered, "initial_value")
            value = altered
        return value, reward, policy, hidden

    def recurrent_inference(self, encoded_state, action):
        import torch
        self.recurrent_queries += 1
        if encoded_state.data_ptr() in self._altered_hidden_storage:
            self.altered_hidden_consumptions += 1
        if self.condition == "dynamics_action_alias":
            changed_action = torch.zeros_like(action)
            self._observe_change(action, changed_action, "recurrent_action_input")
            action = changed_action
        value, reward, policy, hidden = self._check(self.base.recurrent_inference(encoded_state, action))
        if self.condition in {"dynamics_latent_scale", "sham"}:
            altered = hidden * 0.5 if self.condition == "dynamics_latent_scale" else hidden + 0.0
            self._observe_change(hidden, altered, "recurrent_hidden_state_out")
            hidden = altered
            self._altered_hidden_storage.add(hidden.data_ptr())
        elif self.condition == "reward_sign":
            altered = reward.flip(-1)
            self._observe_change(reward, altered, "recurrent_reward_logits")
            reward = altered
        elif self.condition == "value_sign":
            altered = value.flip(-1)
            self._observe_change(value, altered, "recurrent_value_logits")
            value = altered
        return value, reward, policy, hidden

    def evidence(self):
        changed = int(self.changed_queries.cpu())
        if self.condition == "planner_discount_zero":
            self.component_reads = self.initial_queries
            changed = self.initial_queries if self.config.discount != 0 else 0
        def finite_sample(values):
            return [v if math.isfinite(v) else None for v in values]
        return {"fault_id": canonical_id(FAULT_RECIPES[self.condition]), "condition": self.condition,
                "recipe": FAULT_RECIPES[self.condition], "initial_queries": self.initial_queries,
                "recurrent_queries": self.recurrent_queries,
                "model_queries": self.initial_queries + self.recurrent_queries,
                "component_reads": self.component_reads, "changed_queries": changed,
                "altered_hidden_consumptions_by_subsequent_model_queries": self.altered_hidden_consumptions,
                "nonfinite_model_output": bool(self.invalid_output.cpu()),
                "max_finite_abs_change": float(self.max_abs_change.cpu()),
                "status": "clean_control" if self.condition == "clean" else
                          ("sham_control" if self.condition == "sham" else
                           ("activated_internal_change" if changed else "no_internal_change_observed_in_this_execution")),
                "behavioural_consequence": "requires_matched_independent_validation",
                "samples": [{**s, "before": finite_sample(s["before"]), "after": finite_sample(s["after"])}
                            for s in self.samples], "nonfinite_sample_representation": "null"}


class MuZeroSubject:
    def __init__(self, models, game_module, search_scope, config, network, manifest,
                 device="cpu", profile=None):
        self.models, self.game_module, self.search_scope = models, game_module, search_scope
        self.config, self.network, self.device = config, network, device
        self.subject_manifest = manifest
        self.subject_id = manifest["subject_id"]
        self.training_reward_scale = manifest.get("identity", {}).get("environment", {}).get("reward_scale")
        self.profile = dict(profile or {})
        self._episode_active = False
        self.last_action_details = None

    def clone_network(self, device=None):
        return place_network(copy.deepcopy(self.network), self.device if device is None else device)

    def export_checkpoint(self, path, network=None, metadata=None):
        """Export an identified inference asset; this never claims learner continuation."""
        import torch
        network = self.network if network is None else network
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"weights": {k: v.detach().cpu() for k, v in network.state_dict().items()},
                   "subject_id": self.subject_id, "effective_config": _serial_config(self.config),
                   "asset_kind": "inference_only", "metadata": dict(metadata or {})}
        torch.save(payload, path)
        return {"path": str(path), "asset_kind": "inference_only", "exact_training_continuation": False}

    def verify_environment(self, seed=972001):
        """A saved, bounded preflight reset/one-step check, never a test repetition."""
        episode = GameEpisode(self.game_module, {"seed": int(seed), "parameters": {}},
                              self.profile.get("environment_manifest"))
        try:
            obs = episode.reset()
            if tuple(obs.shape) != tuple(self.config.observation_shape):
                raise ProvenanceError("Recovered Game observation shape differs from effective model config.")
            following, reward, done, info = episode.step(0)
            scale = episode.environment_manifest.get("reward_scale")
            if scale is None:
                raise ProvenanceError("Reward-wrapper expression is not an audited explicit constant scale; inspect its source.")
            if not math.isclose(reward, info["raw_reward"] * scale, rel_tol=1e-12, abs_tol=1e-12):
                raise ProvenanceError("Observed raw/wrapped reward disagrees with recovered source scaling.")
            return {"status": "verified_reset_and_one_step", "production_repetition": False,
                    "development_physical_steps": 1, "case_seed": seed,
                    "environment_manifest": episode.environment_manifest,
                    "reset_evidence": episode.reset_evidence,
                    "probe": {"action": 0, "observation": following.tolist(), "wrapped_reward": reward,
                              "raw_reward": info["raw_reward"], "done": done,
                              "physical": info["physical"]},
                    "semantic_limit": "runtime identity and reset/step API, not a reconstruction of missing historical version evidence"}
        finally:
            episode.close()

    def verify_components(self, conditions=None, *, seed=918273, policy_seed=564738, progress=None):
        """Six bounded preflight interfaces, outside every production ledger.

        Each condition gets the same legitimate reset and one external action.
        All configured MCTS simulations are retained. The returned full traces
        are property windows: neither their returns nor their terminal labels
        become task-failure truth. A failed gate raises ``ProvenanceError`` with
        the partial/full report attached as ``component_report`` for persistence.
        """
        import torch
        conditions = list(conditions if conditions is not None else (
            "clean", "sham", "dynamics_latent_scale", "reward_sign", "value_sign", "planner_discount_zero"))
        simulations = int(self.config.num_simulations)
        started = time.perf_counter()
        report = {"schema":"preflight_components_v1", "status":"running",
            "subject_id":self.subject_id, "development_only":True, "production_repetition":False,
            "production_physical_executions":0, "conditions":conditions,
            "predeclared_budget":{"maximum_physical_attempts":6, "maximum_external_steps_per_attempt":1,
                "maximum_external_steps":6, "mcts_simulations_per_decision":simulations,
                "selection_temperature":0.0, "root_exploration_noise":False},
            "case_seed":int(seed), "policy_seed":int(policy_seed), "physical_attempts":0,
            "attempts":[], "episodes":[], "checks":[], "component_observations":[], "acceptance_errors":[],
            "interpretation":["Single-decision interface acceptance, not production failure rates or fault-detection effectiveness",
                "No observed action difference at this start is inconclusive, not evidence that a fault is ineffective",
                "A read boundary with zero observed numerical delta remains inconclusive",
                "Model/planning component activation and downstream behavioral consequences are separate claims"]}
        def reject(message):
            raise ProvenanceError(message)
        if self._episode_active:
            error = ProvenanceError("Component preflight cannot run during a resident episode.")
            report["status"] = "failed"
            report["acceptance_errors"].append(str(error))
            report["cost"] = {"wall_seconds":time.perf_counter()-started, "completed_external_steps":0,
                              "model_queries":0, "scope":"preflight_development_only"}
            error.component_report = report
            raise error
        previous_numpy = self.search_scope.get("numpy")
        previous_details = self.last_action_details
        previous_training = self.network.training
        previous_config = _serial_config(self.config)
        previous_weights = {k:v.detach().cpu().clone() for k,v in self.network.state_dict().items()}
        caught = None
        try:
            if len(conditions) != 6 or len(set(conditions)) != 6 or not {"clean","sham"} <= set(conditions):
                reject("Component preflight requires six distinct conditions: clean, sham, and four active recipes.")
            if set(conditions)-set(FAULT_RECIPES):
                reject("Component preflight contains an unknown recipe.")
            if simulations < 1:
                reject("Component preflight requires the original positive MCTS simulation count.")
            # Controls first make a changed/no-op wrapper visible before further probes.
            conditions = ["clean","sham",*[c for c in conditions if c not in {"clean","sham"}]]
            report["conditions"] = conditions
            case = validate_case({"seed":int(seed), "parameters":{}, "intervention":{"native_window_steps":1}})
            if not 0 <= int(policy_seed) < 2**32:
                reject("Component preflight policy_seed must fit the explicit MT19937 seed range.")
            clean = None
            for condition in conditions:
                attempt = {"condition":condition, "index":len(report["attempts"])+1, "status":"started"}
                report["attempts"].append(attempt)
                report["physical_attempts"] += 1
                if progress:
                    progress({"phase":"preflight_component_probe", "condition":condition,
                              "preflight_attempt":report["physical_attempts"], "preflight_attempt_cap":6})
                result = self.run_episode(case, condition=condition, policy_seed=int(policy_seed),
                    training=False, temperature=0.0, add_exploration_noise=False, progress=progress)
                result["development_only"] = True
                result["data_role"] = "preflight_component_interface_probe"
                report["episodes"].append(result)
                attempt.update(status="returned", completed_external_steps=result.get("steps",0),
                               process_error=result.get("process_error"))
                evidence = result.get("component_evidence", {})
                trace = result.get("trace", {})
                reset = result.get("reset_evidence", {})
                visits = result.get("policy_features", {}).get("visit_counts", [])
                reset_observation = np.asarray(reset.get("observation", []), dtype=float)
                valid_reset = bool(reset and reset.get("case") == case and reset.get("physical",{}).get("lander")
                    and reset.get("rng_before") and reset.get("rng_after")
                    and tuple(reset_observation.shape) == tuple(self.config.observation_shape)
                    and np.isfinite(reset_observation).all())
                expected_controller = canonical_id({"baseline":self.subject_manifest["controller_id"],
                    "condition":condition, "declared":{}, "training":False})
                checks = {"condition":condition,
                    "process_succeeded":result.get("process_error") is None,
                    "finite_model_outputs":not evidence.get("nonfinite_model_output",True),
                    "legitimate_recorded_reset":valid_reset,
                    "same_reset_as_clean":clean is None or reset == clean["reset_evidence"],
                    "one_external_step":result.get("steps") == 1 and len(trace.get("actions",[])) == 1,
                    "original_controller_semantics":result.get("controller_id") == expected_controller
                        and trace.get("action_actor") == ["agent_mcts"]
                        and trace.get("actions") == trace.get("proposed_actions"),
                    "original_mcts_count":evidence.get("initial_queries") == 1
                        and evidence.get("recurrent_queries") == simulations
                        and len(visits) == 1 and sum(visits[0]) == simulations,
                    "property_outcome_ineligible":result.get("native_property_window") is True
                        and result.get("oracle_eligible") is False and result.get("failure") is None,
                    "component_boundary_read":condition == "clean" or evidence.get("component_reads",0) > 0}
                report["checks"].append(checks)
                failed = [name for name,value in checks.items() if name != "condition" and not value]
                if failed:
                    reject(f"{condition} component preflight failed acceptance checks: {failed}")
                if condition == "clean":
                    clean = result
                elif condition == "sham":
                    agreement = {name:result[name] == clean[name] for name in
                                 ("reset_evidence","trace","policy_features","outcome","rng")}
                    agreement["no_numerical_change"] = evidence.get("changed_queries") == 0
                    report["clean_sham_consistency"] = {"verified":all(agreement.values()), **agreement}
                    if not all(agreement.values()):
                        reject("Clean/sham component preflight differs under matched reset and search seeds.")
                else:
                    delta = evidence.get("changed_queries",0) > 0
                    action_changed = trace["actions"] != clean["trace"]["actions"]
                    report["component_observations"].append({"condition":condition,
                        "component_reads":evidence["component_reads"],
                        "internal_change_observed":delta,
                        "internal_change_interpretation":"observed_at_this_start" if delta else "no_delta_observed_inconclusive",
                        "single_decision_action_changed":action_changed,
                        "behavior_interpretation":"action_difference_observed_at_this_start" if action_changed else "no_action_difference_observed_inconclusive",
                        "subsequent_hidden_state_consumptions":evidence.get("altered_hidden_consumptions_by_subsequent_model_queries",0)})
                attempt["status"] = "accepted"
        except BaseException as exc:
            caught = exc
            report["acceptance_errors"].append(f"{type(exc).__name__}: {exc}")
            if report["attempts"] and report["attempts"][-1]["status"] != "accepted":
                report["attempts"][-1]["status"] = "interrupted" if isinstance(exc,(KeyboardInterrupt,SystemExit)) else "failed"
        finally:
            self.search_scope["numpy"] = previous_numpy
            self.last_action_details = previous_details
            self.network.train(previous_training)
            current_weights = self.network.state_dict()
            unchanged = set(current_weights) == set(previous_weights) and all(
                torch.equal(current_weights[k].detach().cpu(),v) for k,v in previous_weights.items())
            report["base_weights_unchanged"] = unchanged
            report["effective_config_unchanged"] = _serial_config(self.config) == previous_config
            if not unchanged or not report["effective_config_unchanged"]:
                report["acceptance_errors"].append("Component preflight changed base weights or effective configuration.")
                caught = caught or ProvenanceError(report["acceptance_errors"][-1])
            report["cost"] = {"wall_seconds":time.perf_counter()-started,
                "completed_external_steps":sum(r.get("steps",0) for r in report["episodes"]),
                "model_queries":sum(r.get("component_evidence",{}).get("model_queries",0) for r in report["episodes"]),
                "agent_inference_planning_seconds":sum(r.get("cost",{}).get("agent_inference_planning_seconds",0) for r in report["episodes"]),
                "environment_interaction_seconds":sum(r.get("cost",{}).get("environment_interaction_seconds",0) for r in report["episodes"]),
                "scope":"preflight_development_only"}
        if caught is not None:
            report["status"] = "interrupted" if isinstance(caught,(KeyboardInterrupt,SystemExit)) else "failed"
            if isinstance(caught,(KeyboardInterrupt,SystemExit)):
                caught.component_report = report
                raise caught
            error = ProvenanceError("Component preflight acceptance failed: " + "; ".join(report["acceptance_errors"]))
            error.component_report = report
            raise error from caught
        report["status"] = "verified_bounded_component_interfaces"
        return report

    def preprocess_observation(self, observation):
        value = np.asarray(observation, dtype=np.float32)
        if value.size != int(np.prod(self.config.observation_shape)) or not np.isfinite(value).all():
            raise ValueError("Invalid finite observation for recovered MuZero shape.")
        return value.reshape(self.config.observation_shape)

    def _synchronize(self):
        import torch
        if str(self.device).startswith("cuda"):
            torch.cuda.synchronize(self.device)

    def _decide(self, observation, view, search_config, rng, temperature=0.0, add_exploration_noise=False):
        import torch
        # Upstream tree tie choices share a private episode RandomState, not the
        # tester generator or any other repetition/worker.
        self.search_scope["numpy"] = _NumpyFacade(rng)
        # A tree owns these tensors only for this decision; remove old addresses
        # so allocator reuse cannot be mistaken for consuming an altered state.
        view._altered_hidden_storage.clear()
        base_mcts = self.search_scope["MCTS"]
        declared_discount = float(self.config.discount)
        audit = {"node_updates": 0, "visit_increment_errors": 0,
                 "max_effective_backup_residual": 0.0, "max_declared_clean_backup_residual": 0.0,
                 "samples": []}
        class AuditedMCTS(base_mcts):
            def backpropagate(inner, search_path, value, to_play, min_max_stats):
                before = [(node.value_sum, node.visit_count) for node in search_path]
                super().backpropagate(search_path, value, to_play, min_max_stats)
                actual_value = declared_value = float(value)
                for node, (old_sum, old_visits) in zip(reversed(search_path), reversed(before)):
                    delta = float(node.value_sum-old_sum)
                    audit["node_updates"] += 1
                    audit["visit_increment_errors"] += int(node.visit_count-old_visits != 1)
                    audit["max_effective_backup_residual"] = max(audit["max_effective_backup_residual"], abs(delta-actual_value))
                    audit["max_declared_clean_backup_residual"] = max(audit["max_declared_clean_backup_residual"], abs(delta-declared_value))
                    if len(audit["samples"]) < 2:
                        audit["samples"].append({"value_sum_before": float(old_sum), "value_sum_after": float(node.value_sum),
                            "visits_before": int(old_visits), "visits_after": int(node.visit_count),
                            "incoming_value": actual_value, "node_reward": float(node.reward),
                            "effective_discount": float(search_config.discount), "declared_clean_discount": declared_discount})
                    actual_value = float(node.reward)+float(search_config.discount)*actual_value
                    declared_value = float(node.reward)+declared_discount*declared_value
        mcts = AuditedMCTS(search_config)
        with torch.inference_mode():
            root, info = mcts.run(view, self.preprocess_observation(observation),
                list(search_config.action_space), search_config.players[0],
                add_exploration_noise=bool(add_exploration_noise))
            action = int(self.search_scope["select_action"](root, float(temperature)))
        view.check_integrity()
        actions = list(search_config.action_space)
        visits = [int(root.children[a].visit_count) if a in root.children else 0 for a in actions]
        total = sum(visits)
        if total != int(search_config.num_simulations):
            raise ProvenanceError(f"MCTS visit sum {total} differs from configured simulations {search_config.num_simulations}.")
        q_values = [float(root.children[a].reward + search_config.discount * root.children[a].value())
                    if a in root.children and root.children[a].visit_count > 0 else None for a in actions]
        details = {"visit_counts": visits, "visit_distribution": [v / total for v in visits],
                   "q_values": q_values, "q_valid": [v is not None for v in q_values],
                   "priors": [float(root.children[a].prior) if a in root.children else None for a in actions],
                   "root_value": float(root.value()), "root_predicted_value": info.get("root_predicted_value"),
                   "max_tree_depth": int(info["max_tree_depth"]),
                   "action_probability_interpretation": "visit_distribution_is_search_target_not_temperature_zero_action_probability",
                   "temperature": float(temperature), "root_noise": bool(add_exploration_noise)}
        details["backup_audit"] = audit
        return action, details

    def act(self, observation, condition="clean", policy_seed=0, return_details=False):
        view = FaultView(self.network, condition, self.config, self.models)
        cfg = copy.copy(self.config)
        if condition == "planner_discount_zero":
            cfg.discount = 0.0
        action, details = self._decide(observation, view, cfg, np.random.RandomState(int(policy_seed)))
        self.last_action_details = details
        return (action, details) if return_details else action

    def profile_devices(self, case=None, policy_seed=971001, max_actions=8, devices=None):
        """Disposable matched-observation CPU/GPU timing; no production evidence.

        Same restored weights, observations, search draws and simulations are
        compared. The faster device is reported, never silently selected. A
        disagreement disqualifies a claim of transparent device equivalence.
        """
        import torch
        case = case or {"seed": 971001, "parameters": {}}
        max_actions = int(max_actions)
        if not 1 <= max_actions <= 32:
            raise ValueError("Declare a development comparison budget of 1..32 decisions per device.")
        if self._episode_active:
            raise RuntimeError("Device profiling cannot share an active episode's search state.")
        devices = list(devices or (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]))
        episode = GameEpisode(self.game_module, case, self.profile.get("environment_manifest"))
        try:
            obs = episode.reset()
            # A fixed legal action prefix creates genuine physically observed
            # states for timing only; these cases never enter tester datasets.
            observations = []
            for _ in range(max_actions):
                observations.append(obs.copy())
                obs, _, done, _ = episode.step(0)
                if done:
                    break
        finally:
            episode.close()
        results = []
        previous_numpy = self.search_scope.get("numpy")
        previous_details = self.last_action_details
        try:
            for device in devices:
                if str(device).startswith("cuda") and not torch.cuda.is_available():
                    results.append({"device": device, "status": "unavailable"}); continue
                before = time.perf_counter()
                clone = self.clone_network(device=device).eval()
                if str(device).startswith("cuda"):
                    torch.cuda.synchronize(device)
                copy_seconds = time.perf_counter()-before
                view = FaultView(clone, "clean", self.config, self.models)
                action_list, roots, counts = [], [], []
                rng = np.random.RandomState(int(policy_seed))
                before = time.perf_counter()
                for observation in observations:
                    action, detail = self._decide(observation, view, self.config, rng)
                    action_list.append(action); roots.append(detail["root_value"]); counts.append(detail["visit_counts"])
                if str(device).startswith("cuda"):
                    torch.cuda.synchronize(device)
                duration = time.perf_counter()-before
                results.append({"device": device, "status": "measured", "copy_seconds": copy_seconds,
                    "decisions": len(observations), "seconds": duration, "seconds_per_decision": duration/len(observations),
                    "actions": action_list, "root_values": roots, "visit_counts": counts,
                    "model_queries": view.initial_queries+view.recurrent_queries})
                del clone
        finally:
            # _decide installs each probe's private NumPy facade. Restore the
            # resident subject even if copying, inference or synchronization fails.
            self.search_scope["numpy"] = previous_numpy
            self.last_action_details = previous_details
        measured = [r for r in results if r["status"] == "measured"]
        reference = measured[0] if measured else None
        for row in measured:
            row["same_actions_as_reference"] = row["actions"] == reference["actions"]
            row["same_visits_as_reference"] = row["visit_counts"] == reference["visit_counts"]
            row["root_value_max_absolute_difference"] = float(np.max(np.abs(np.array(row["root_values"])-reference["root_values"])))
        matching = [r for r in measured if r["same_actions_as_reference"]
                    and r["same_visits_as_reference"] and math.isfinite(r["root_value_max_absolute_difference"])]
        return {"phase": "disposable_development_device_probe", "production_repetition": False,
                "source_subject_id": self.subject_id, "case": case, "policy_seed": policy_seed,
                "unchanged_simulations": int(self.config.num_simulations), "results": results,
                "status": "measured" if measured else "no_available_device",
                "reference_device": reference["device"] if reference else None,
                "fastest_measured_device": min(measured, key=lambda r: r["seconds"])["device"] if measured else None,
                "fastest_matching_reference_device": min(matching, key=lambda r: r["seconds"])["device"] if matching else None,
                "matching_rule": "same observed actions and visit counts with finite recorded root-value differences; no numerical equivalence tolerance or global equivalence claim",
                "scope_limit": "few reference observations; this is not a full campaign or batching equivalence proof"}

    def new_episode(self, case, condition="clean", policy_seed=0):
        return {"case": validate_case(case), "condition": condition, "policy_seed": int(policy_seed)}

    def run_episode(self, case, condition="clean", policy_seed=0, progress=None,
                    controller=None, network=None, training=False, temperature=0.0,
                    add_exploration_noise=False, observation_transform=None, reward_transform=None,
                    intervention=None):
        """Execute one fresh episode; all returned arrays are JSON-compatible.

        ``controller`` may identify a learned network or a clean reference.
        Native property windows and tester action prefixes are visibly labelled.
        Full Box2D restoration is not supported: an interrupted episode repeats
        from its input/seed, while already committed episodes never repeat.
        """
        import torch
        if self._episode_active:
            raise RuntimeError("One resident subject cannot run simultaneous mutable episodes; use disjoint workers.")
        case = copy.deepcopy(case)
        if intervention is not None:
            previous = case.get("intervention", {})
            if previous and previous != intervention:
                raise ValueError("Conflicting case.intervention and intervention argument.")
            case["intervention"] = intervention
        case = validate_case(case)
        controller = dict(controller or {})
        condition = controller.get("condition_override", controller.get("condition", condition))
        network = controller.get("network", network if network is not None else self.network)
        temperature = float(controller.get("temperature", temperature))
        add_exploration_noise = bool(controller.get("add_exploration_noise", add_exploration_noise))
        if not training and (temperature != 0.0 or add_exploration_noise):
            raise ValueError("Testing controller requires temperature=0 and no root noise; mark genuine native training explicitly.")
        intervention = case["intervention"]
        rng = np.random.RandomState(int(policy_seed))
        input_rng = np.random.RandomState((int(policy_seed) ^ 0x5A174B21) % 2**32)
        cfg = copy.copy(self.config)
        if condition == "planner_discount_zero":
            cfg.discount = 0.0
        view = FaultView(network, condition, self.config, self.models)
        prefix = intervention.get("action_prefix", [])
        horizon = int(self.profile.get("horizon", 1000))
        if horizon != 1000 and self.profile.get("subject_identity_mode") == "historical_verified":
            raise ProvenanceError("Historical notebook harness horizon is 1000; changed horizon needs a separate profile.")
        property_window = "native_window_steps" in intervention
        max_steps = min(horizon, int(intervention.get("native_window_steps", horizon)))
        epsilon = float(controller.get("behavior_epsilon", intervention.get("behavior_epsilon", 0.0)))
        if not 0 <= epsilon <= 1:
            raise ValueError("behavior_epsilon must be in [0,1].")
        setup = None
        setup_state = None
        setup_end_step = None
        if "dlbt_setup_policy" in intervention:
            from .search_support import DLBTSetupPolicy
            setup = DLBTSetupPolicy(intervention["dlbt_setup_policy"])
            setup_state = setup
        self._episode_active = True
        was_training = network.training
        network.eval()
        episode = None
        trace = {k: [] for k in ("observations", "physical_observations", "actions", "proposed_actions",
            "action_actor", "rewards", "base_rewards", "raw_rewards", "visit_distributions", "root_values",
            "physical_states", "termination", "nr_action_vectors")}
        features = {k: [] for k in ("q_values", "q_valid", "visit_counts", "priors", "max_tree_depth", "backup_audit")}
        t0 = time.perf_counter(); inference_seconds = environment_seconds = 0.0
        process_error = None; terminated = truncated = done = False
        total = raw_total = 0.0; steps = setup_steps = 0; observation = np.zeros(self.config.observation_shape, dtype=np.float32)
        physical = {}; reset_evidence = {}; env_manifest = {}
        def sensed(obs, step):
            out = np.asarray(obs, dtype=np.float32).reshape(-1).copy()
            if "sensor_bias" in intervention:
                out += np.asarray(intervention["sensor_bias"], dtype=np.float32).reshape(8)
            noise = float(intervention.get("sensor_noise_std", 0.0))
            if noise:
                out[:6] += input_rng.normal(0, noise, 6)
            for key, absolute in (("sensor_script", False), ("sensor_absolute_script", True)):
                script = intervention.get(key, {})
                entry = script.get(str(step), script.get(step)) if isinstance(script, dict) else (script[step] if step < len(script) else None)
                if entry is not None:
                    if absolute:
                        out = np.asarray(entry, dtype=np.float32).reshape(8).copy()
                    else:
                        out += np.asarray(entry, dtype=np.float32).reshape(8)
            attack = intervention.get("nr_attack")
            if attack and attack.get("channel") == "observation":
                from .search_support import apply_nr_attack
                out[:6] = apply_nr_attack(out[:6], attack, input_rng,
                                          np.array([3., 3., 10., 10., 2*np.pi, 10.]))
            out = out.reshape(self.config.observation_shape)
            if observation_transform is not None:
                out = np.asarray(observation_transform(out.copy(), step), dtype=np.float32).reshape(self.config.observation_shape)
            if not np.isfinite(out).all():
                raise FloatingPointError("Nonfinite sensed observation.")
            return out
        try:
            before_env = time.perf_counter()
            episode = GameEpisode(self.game_module, case, self.profile.get("environment_manifest"))
            observation = episode.reset()
            environment_seconds += time.perf_counter() - before_env
            reset_evidence = episode.reset_evidence
            env_manifest = episode.environment_manifest
            physical = reset_evidence["physical"]
            observed = sensed(observation, 0)
            trace["physical_observations"].append(observation.tolist())
            trace["observations"].append(observed.tolist())
            trace["physical_states"].append(physical)
            for step in range(max_steps):
                details = None; actor = "agent_mcts"; nr_vector = None
                setup_action = setup.act(np.asarray(observation).reshape(-1)) if setup is not None else None
                if setup is not None and setup_action is None:
                    setup = None
                    setup_end_step = step
                if setup_action is not None:
                    action = int(setup_action); actor = "tester_reachability_setup"; setup_steps += 1
                elif step < len(prefix):
                    action = int(prefix[step]); actor = "tester_action_prefix"
                elif epsilon and input_rng.rand() < epsilon:
                    action = int(input_rng.randint(4)); actor = "auxiliary_uniform_behavior"
                else:
                    self._synchronize(); before_policy = time.perf_counter()
                    action, details = self._decide(observed, view, cfg, rng, temperature, add_exploration_noise)
                    self._synchronize(); inference_seconds += time.perf_counter() - before_policy
                proposed = action
                attack = intervention.get("nr_attack")
                if attack and attack.get("channel") == "action":
                    from .search_support import apply_nr_attack
                    mapping = np.array([[0., 0.], [-1., 0.], [0., 1.], [1., 0.]])
                    perturbed = np.asarray(apply_nr_attack(mapping[action].copy(), attack, input_rng, np.array([2., 1.])))
                    distance = ((mapping - perturbed)**2).sum(axis=1)
                    nearest = np.flatnonzero(np.isclose(distance, distance.min(), rtol=0, atol=1e-12))
                    action = int(proposed if proposed in nearest else nearest[0])
                    nr_vector = {"proposed": mapping[proposed].tolist(), "perturbed": perturbed.tolist(),
                                 "projected": mapping[action].tolist(), "tie_count": len(nearest)}
                    actor += "+nr_action_projection"
                if input_rng.rand() < float(intervention.get("action_noise_probability", 0.0)):
                    action = int(input_rng.randint(4)); actor += "+action_noise"
                before_env = time.perf_counter()
                next_observation, reward, done, info = episode.step(action)
                environment_seconds += time.perf_counter() - before_env
                raw_reward = info["raw_reward"]
                transformed_reward = reward if reward_transform is None else float(reward_transform(
                    observation.copy(), action, next_observation.copy(), raw_reward))
                if not math.isfinite(transformed_reward):
                    raise FloatingPointError("Nonfinite transformed training reward.")
                total += reward; raw_total += raw_reward
                steps = step + 1; physical = info["physical"]
                terminated, truncated = info["terminated"], info["truncated"]
                next_observed = sensed(next_observation, steps)
                for key, value in (("actions", action), ("proposed_actions", proposed), ("action_actor", actor),
                                   ("rewards", transformed_reward), ("base_rewards", reward), ("raw_rewards", raw_reward),
                                   ("nr_action_vectors", nr_vector),
                                   ("visit_distributions", details["visit_distribution"] if details else None),
                                   ("root_values", details["root_value"] if details else None),
                                   ("termination", {"terminated": terminated, "truncated": truncated})):
                    trace[key].append(value)
                for key in features:
                    features[key].append(details[key] if details else ([None]*4 if key in {"q_values","q_valid","visit_counts","priors"} else None))
                trace["physical_observations"].append(next_observation.tolist())
                trace["observations"].append(next_observed.tolist())
                trace["physical_states"].append(physical)
                observation, observed = next_observation, next_observed
                if progress and (steps == 1 or steps % 20 == 0 or done):
                    progress({"phase": "episode", "step": steps, "model_queries": view.initial_queries+view.recurrent_queries,
                              "elapsed_seconds": time.perf_counter()-t0})
                if done:
                    break
                if setup_end_step is not None and "dlbt_suffix_steps" in intervention and \
                        steps >= setup_end_step + int(intervention["dlbt_suffix_steps"]):
                    break
            if not done:
                truncated = True
                if trace["termination"]:
                    trace["termination"][-1]["harness_truncated"] = True
        except (KeyboardInterrupt, SystemExit):
            # Process interruption is recovered by rerunning this uncommitted episode.
            raise
        except Exception as exc:
            process_error = {"type": type(exc).__name__, "message": str(exc)}
        finally:
            if episode is not None:
                episode.close()
            network.train(was_training)
            self._episode_active = False
        elapsed = time.perf_counter() - t0
        outcome = terminal_outcome(total, raw_total, steps, terminated, truncated, observation, physical,
            self.profile.get("primary_oracle", "historical_return50"),
            self.profile.get("performance_threshold", 50.0), process_error, property_window)
        outcome["historical_failure_return50"] = outcome.get("historical_return50_failure")
        evidence = view.evidence()
        if condition == "planner_discount_zero":
            evidence["configured_clean_discount"] = float(self.config.discount)
            evidence["effective_faulty_discount"] = 0.0
        controller_record = {k: v for k, v in controller.items() if k != "network"}
        return {"subject_id": self.subject_id, "controller_id": canonical_id({
                    "baseline": self.subject_manifest["controller_id"], "condition": condition,
                    "declared": controller_record, "training": bool(training)}),
                "case": case, "input_id": canonical_id(case), "condition": condition,
                "policy_seed": int(policy_seed), "controller": controller_record,
                "return": float(total), "raw_return": float(raw_total), "steps": steps,
                "failure": outcome["failure"], "oracle_eligible": outcome["oracle_eligible"],
                "outcome": outcome, "failure_types": outcome["labels"], "trace": trace,
                "policy_features": features, "component_evidence": evidence,
                "reset_evidence": reset_evidence, "environment_manifest": env_manifest,
                "common_randomness_basis": {
                    "reset": "exact_seed_and_reset_recipe_with_recorded_actual_force_draws",
                    "policy": "private_MT19937_stream; matched seeds do not guarantee identical draws_after_tree_divergence",
                    "physics": "deterministic_given_reset_and_action_sequence_for_candidate_source; source-specific",
                    "arbitrary_physics_restore": False},
                "process_error": process_error, "native_property_window": property_window,
                "setup_steps": setup_steps, "dlbt_setup_evidence": copy.deepcopy(setup_state.evidence) if setup_state else None,
                "cost": {"wall_seconds": elapsed,
                    "agent_inference_planning_seconds": inference_seconds,
                    "environment_interaction_seconds": environment_seconds,
                    "other_harness_seconds": max(0.0, elapsed-inference_seconds-environment_seconds),
                    "timing_complete": True, "scope": "episode_execution", "model_queries": evidence["model_queries"]},
                "rng": {"policy_final": _rng_json(rng), "intervention_final": _rng_json(input_rng)},
                "resumption_boundary": "complete_episode"}


def _rng_json(rng):
    s = rng.get_state()
    return {"kind": s[0], "keys": s[1].tolist(), "position": int(s[2]),
            "has_gaussian": int(s[3]), "cached_gaussian": float(s[4])}


def recover_subject(original_agents_root=None, local_root=None, profile=None, device="auto",
                    progress=None, purpose="production"):
    import torch
    profile = dict(profile or {})
    source_directory = resolve_subject_directory(original_agents_root)
    effective, blockers = recover_manifest(source_directory, profile)
    package = Path(__file__).resolve().parents[2]
    source_root = Path(effective.get("source_root") or package / "vendor/muzero_general_0825bd")
    if effective.get("source_root") and not source_root.is_absolute():
        source_root = source_directory / source_root
    source_receipt = check_source_tree(source_root, effective.get("source_commit"))
    if blockers:
        raise ProvenanceError("Historical subject is not yet verified. " + " ".join(blockers) +
            " A bundled 2022 source is only a reconstruction candidate, not proof of the old experiment.")
    if purpose not in {"preflight", "profile", "production"}:
        raise ValueError("purpose must be preflight, profile or production.")
    local_root = Path(local_root or "/content/mbrl_testing_revision/muzero_lunarlander")
    path = select_checkpoint(source_directory, effective.get("checkpoint_path"))
    checkpoint_path, import_receipt = stage_checkpoint(path, local_root / "artifacts", effective.get("checkpoint_sha256"),
                                                       effective.get("archive_member"))
    if progress:
        progress({"phase": "artifact_verified", "reused": import_receipt["reused"]})
    t0 = time.perf_counter()
    checkpoint = safe_torch_load(checkpoint_path, effective.get("trust_checkpoint_pickle", False))
    models, game_module, scope, _ = load_upstream(source_root)
    cfg = game_module.MuZeroConfig()
    restored_config = effective.get("effective_config", {})
    if effective.get("subject_identity_mode", "historical_verified") == "historical_verified":
        needed = {"network", "observation_shape", "stacked_observations", "action_space", "players",
                  "num_simulations", "discount", "pb_c_base", "pb_c_init", "support_size"}
        if restored_config.get("network") == "fullyconnected":
            needed |= {"encoding_size", "fc_reward_layers", "fc_value_layers", "fc_policy_layers",
                       "fc_representation_layers", "fc_dynamics_layers"}
        elif restored_config.get("network") == "resnet":
            needed |= {"blocks", "channels", "reduced_channels_reward", "reduced_channels_value",
                       "reduced_channels_policy", "resnet_fc_reward_layers", "resnet_fc_value_layers",
                       "resnet_fc_policy_layers", "downsample"}
        if not needed <= set(restored_config):
            raise ProvenanceError(f"Effective configuration misses historical controls {needed-set(restored_config)}")
    for key, value in restored_config.items():
        if not hasattr(cfg, key):
            raise ProvenanceError(f"Unknown recovered config field {key}; do not silently ignore it.")
        setattr(cfg, key, tuple(value) if key == "observation_shape" else value)
    if list(cfg.action_space) != list(range(4)) or list(cfg.players) != [0] or cfg.stacked_observations != 0:
        raise ProvenanceError("Recovered controller differs from four-action, one-player, unstacked historical notebook.")
    if int(cfg.num_simulations) < 1:
        raise ProvenanceError("MCTS needs a positive explicitly recorded simulation count.")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise ProvenanceError("CUDA was requested but is not available; select cpu explicitly or change the Colab accelerator.")
    seed = int(effective.get("initialization_seed", 2025))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        network = models.MuZeroNetwork(cfg)
        # Strict complete restoration: incompatible architecture is never guessed.
        network.load_state_dict(checkpoint["weights"], strict=True)
    place_network(network, device).eval()
    # Release optimizer/replay payload references after inference restoration.
    checkpoint_keys = sorted(checkpoint)
    trained_steps = checkpoint.get("training_step")
    if isinstance(trained_steps, (int, float, np.integer, np.floating)):
        trained_steps = int(trained_steps)
    else:
        trained_steps = None
    del checkpoint
    config_record = _serial_config(cfg)
    inference_keys = {"network", "observation_shape", "stacked_observations", "action_space", "players",
        "num_simulations", "discount", "pb_c_base", "pb_c_init", "support_size",
        "encoding_size", "fc_reward_layers", "fc_value_layers", "fc_policy_layers",
        "fc_representation_layers", "fc_dynamics_layers", "blocks", "channels",
        "reduced_channels_reward", "reduced_channels_value", "reduced_channels_policy",
        "resnet_fc_reward_layers", "resnet_fc_value_layers", "resnet_fc_policy_layers", "downsample",
        "root_dirichlet_alpha", "root_exploration_fraction"}
    inference_record = {key: value for key, value in config_record.items() if key in inference_keys}
    controller_record = {"source_id": source_receipt["source_id"], "config": inference_record,
                         "selection_temperature": 0.0, "root_exploration_noise": False,
                         "harness_horizon": int(effective.get("horizon", 1000)),
                         "policy_rng": "isolated_MT19937_explicit_episode_seed"}
    subject_record = {"checkpoint_sha256": import_receipt["staged_sha256"],
                      "source_id": source_receipt["source_id"], "config": inference_record,
                      "environment": effective.get("environment_manifest", {}),
                      "identity_mode": effective.get("subject_identity_mode", "historical_verified")}
    manifest = {"subject_id": "muzero_lunarlander_" + canonical_id(subject_record)[:20],
                "identity": subject_record, "controller_id": canonical_id(controller_record),
                "full_effective_config": config_record,
                "controller": controller_record, "source": source_receipt,
                "checkpoint": import_receipt, "checkpoint_keys": checkpoint_keys,
                "training_step_if_saved": trained_steps,
                "historical_verified": subject_record["identity_mode"] == "historical_verified",
                "reconstruction_rationale": effective.get("reconstruction_rationale"),
                "inference_only_load": True, "optimizer_or_replay_required_for_inference": False,
                "cold_load_seconds": time.perf_counter()-t0, "device": str(device),
                "device_placement": {"policy": "single_device_direct_dataparallel",
                    "retained_wrapper_count": sum(isinstance(m, torch.nn.DataParallel) for m in network.modules()),
                    "checkpoint_keys_preserved": True,
                    "scope": "Engineering execution metadata, not recovered historical training configuration"},
                "torch_version": torch.__version__, "precision": "float32",
                "weights_strictly_loaded": True, "actual_environment_validation": "pending_first_reset"}
    subject = MuZeroSubject(models, game_module, scope, cfg, network, manifest, device, effective)
    # Read-only restored probe checks shape/output availability without simulating
    # a production trajectory or pretending this zero vector is a simulator state.
    with torch.inference_mode():
        shape_probe = torch.zeros((1, *cfg.observation_shape), device=device)
        out = network.initial_inference(shape_probe)
        shape_view = FaultView(network, "clean", cfg, models)
        shape_view._check(out)
        shape_view.check_integrity()
    environment_check = subject.verify_environment()
    manifest["actual_environment_validation"] = environment_check["status"]
    manifest["environment_preflight"] = environment_check
    manifest["identity"]["environment"] = environment_check["environment_manifest"]
    manifest["subject_id"] = "muzero_lunarlander_" + canonical_id(manifest["identity"])[:20]
    subject.subject_id = manifest["subject_id"]
    subject.training_reward_scale = environment_check["environment_manifest"]["reward_scale"]
    json_write(local_root / "subject_manifest.json", manifest)
    if progress:
        progress({"phase": "model_restored", "reused": import_receipt["reused"], "device": str(device)})
    return subject
