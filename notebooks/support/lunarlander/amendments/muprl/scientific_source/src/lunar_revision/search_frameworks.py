"""Twelve source-oriented testers and their LunarLander condition dispatch.

Every real reset/execution goes through ExperimentContext.execute and is charged.
No task outcome is synthesized from a classifier, a copied trace, or an injected
fault label. Native decisions and task outcomes deliberately use different units.
See docs/framework_search_evidence.md for the source/variant/limitation ledger.
"""
from __future__ import annotations

from copy import deepcopy
from itertools import product
from pathlib import Path
import json
import math
import time

import numpy as np

from .search_support import (ResetDomain, OBS_SCALE, data_json, digest, observations,
    trace_field, value_return, functional_failure, summarize, state_cell,
    behaviour_descriptor, softmax_logweights, FailurePredictor, fit_forest,
    forest_predict, OnlineGaussianMixture, trajectory_log_density, RND, GuidedDiffusion)

SEARCH_FRAMEWORKS = ("DLBT", "QD-Testing", "STARLA", "Indago", "NR-RL", "SBF",
                     "MDPFuzz", "pi-Fuzz", "GMBT", "CureFuzz", "FS", "MDPMorph")
REFERENCE_CONTROLLER = {"controller_id": "historical_clean", "policy_origin": "clean_reference",
                        "condition": "clean"}


def settings_for(name):
    shared = {"initial_executions": 60, "mutation_sigma": .05}
    methods = {
        "QD-Testing": {"descriptor_bins": 20},
        "MDPFuzz": {"initial_executions": 60, "mixture_components": 8,
                    "online_em_rate": .01, "density_threshold": .01, "covariance_floor": 1e-4},
        "CureFuzz": {"initial_executions": 60, "curiosity_threshold": 1.,
                     "reward_energy_scale": .01, "curiosity_energy_scale": 1., "robustness_scale": 1.},
        "GMBT": {"initial_executions": 50, "diffusion_steps": 50, "pretrain_updates": 500,
                 "pretrain_configurations": 1024, "normal_batch": 25, "generated_batch": 25,
                 "novelty_bins": 10, "novelty_weight": 1., "invalid_attempt_limit": 100},
        "MDPMorph": {"relations": ["MR4", "MR5"], "state_tolerance": 1e-7,
                     "reward_tolerance": 1e-7, "pair_policy_seed": 173},
        "NR-RL": {"strengths": [.05, .10, .15, .20, .25, .50, 1., 2.], "starts": 3},
        "Indago": {"training_dataset_path": None, "fit_updates": 500, "hill_steps": 25,
                   "neighbors": 10, "training_fraction": .8, "allow_transfer_guidance": False},
        "STARLA": {"initial_executions": 80, "population": 30, "q_abstraction_width": .1,
                   "classifier_trees": 64, "crossover_probability": .8, "sensor_sigma": .01,
                   "max_generations": 1000, "archive_fraction": .15,
                   "training_dataset_path": None},
        "DLBT": {"learning_per_arm": 60, "alergia_epsilon": .05, "setup_horizon": 60,
                 "safety_suffix_steps": 20, "learning_steps": 200, "alpha": .05,
                 "learning_action_noise": .2, "target_names": ["low_descent", "left_edge", "right_edge", "leg_contact"]},
        "SBF": {"dfs_fraction": .30, "safety_fraction": .20, "fuzz_fraction": .35,
                "dfs_depth": 1000, "action_coverage_k": 1, "boundary_interval": 1,
                "fuzz_population": 20, "fuzz_generations": 10, "crossover_probability": .25, "performance_prefix_step": 20,
                "max_mutation_operations": 20, "mutation_stop_probability": .2},
        "pi-Fuzz": {"relaxation_contract_path": None, "pool_walks": 60, "walk_steps": 20,
                    "distance_threshold": .25, "relation": "Basic"},
        "FS": {"native_specification_path": None, "property_cases": 100,
               "run_study_muzero_properties": True},
    }
    return {**shared, **methods[name]}


def _state(ctx, supplied, name):
    state = deepcopy(supplied if supplied is not None else getattr(ctx, "state", None))
    if state is None:
        state = {"version": 1, "framework": name, "executions": 0, "phase": "initialization"}
    if state.get("framework") != name or state.get("version") != 1:
        raise ValueError("Framework state is incompatible with this implementation")
    return state


def _cfg(ctx, name):
    return {**settings_for(name), **getattr(ctx, "framework_config", {})}


def _domain(cfg):
    return ResetDomain(sigma=float(cfg["mutation_sigma"]))


def _commit(ctx, state):
    ctx.checkpoint(data_json(state))


def _execute(ctx, state, case, role, intervention=None, controller=None, policy_seed=None):
    kwargs = {} if policy_seed is None else {"policy_seed": int(policy_seed)}
    record = ctx.execute(case, role=role, intervention=intervention, controller=controller, **kwargs)
    if record.get("process_error") or not len(record.get("observations", [])):
        # The broker already preserved the attempt. Do not turn numerical,
        # library, or interruption errors into an agent failure/search reward.
        raise RuntimeError(f"{role} produced no valid trajectory: {record.get('process_error')}")
    state["executions"] += 1
    return record


def _finish(ctx, state, status="complete", reason="declared_physical_budget_reached", **extra):
    state["phase"] = "finished"
    state["summary"] = {"status": status, "complete": status == "complete", "framework": state["framework"],
                        "physical_executions": state["executions"], "reason": reason,
                        "common_budget": ctx.budget, **extra}
    _commit(ctx, state)
    return state["summary"]


def _pending(ctx, state, reason, category="missing_artifact", **details):
    # Pending outputs are not marked completed: adding an external artifact can
    # continue the existing state, provided the scientific identity is unchanged.
    state["status_detail"] = {"status": category, "complete": False, "reason": reason, **details}
    _commit(ctx, state)
    return {"framework": state["framework"], "status": category, "complete": False, "reason": reason,
            "physical_executions": state["executions"], **details}


def run_qd(ctx, supplied=None):
    name = "QD-Testing"
    cfg, state = _cfg(ctx, name), _state(ctx, supplied, name)
    if "summary" in state:
        return state["summary"]
    domain = _domain(cfg)
    state.setdefault("archive", {})
    state.setdefault("initial", 0)
    if int(cfg["initial_executions"]) >= ctx.budget:
        raise ValueError("QD initialization must leave a meaningful guided search phase")
    while ctx.remaining:
        if state["initial"] < int(cfg["initial_executions"]):
            case, role = domain.sample(ctx.rng), "native_initialization"
            state["initial"] += 1
        else:
            if not state["archive"]:
                return _pending(ctx, state, "No valid QD elite exists", "inconclusive")
            keys = sorted(state["archive"])
            parent = state["archive"][keys[int(ctx.rng.integers(len(keys)))]]
            case, role = domain.mutate(parent["input"], ctx.rng), "guided_mutation"
        record = _execute(ctx, state, case, role)
        cell = behaviour_descriptor(record, cfg["descriptor_bins"])
        old = state["archive"].get(cell)
        if old is None or value_return(record) < old["return"]:
            state["archive"][cell] = summarize(record, case)
        state["phase"] = "map_elites"
        _commit(ctx, state)
    for cell, elite in sorted(state["archive"].items()):
        ctx.decision({"claim": "physical_failure_of_QD_final_archive_elite", "unit": "final_archive_elite",
                      "niche": cell, "native_alarm": elite["functional_failure"],
                      "evidence_episode_ids": [elite["episode_id"]], "truth": None,
                      "truth_reason": "Requires independent validation of the saved physical trajectory"})
    return _finish(ctx, state, archive_cells=len(state["archive"]),
                   variant="MAP_Elites_reset_force_terminal_x_velocity_descriptor",
                   descriptor="terminal horizontal position and vertical velocity; overflow cells retained")


def run_mdpfuzz(ctx, supplied=None):
    name = "MDPFuzz"
    cfg, state = _cfg(ctx, name), _state(ctx, supplied, name)
    if "summary" in state:
        return state["summary"]
    domain = _domain(cfg)
    if int(cfg["initial_executions"]) * 2 >= ctx.budget:
        raise ValueError("MDPFuzz initialization and probes must leave mutation executions")
    for key, value in {"corpus": [], "fit_states": [], "fit_pairs": [], "pending_probe": None,
                       "initial": 0, "generated": 0, "retained": 0, "failure_cases": []}.items():
        state.setdefault(key, value)
    state_model = joint_model = None
    if state.get("state_mixture"):
        state_model = OnlineGaussianMixture(saved=state["state_mixture"], gamma=cfg["online_em_rate"], floor=cfg["covariance_floor"])
        joint_model = OnlineGaussianMixture(saved=state["joint_mixture"], gamma=cfg["online_em_rate"], floor=cfg["covariance_floor"])
    while ctx.remaining:
        if state["pending_probe"] is not None:
            pending = state["pending_probe"]
            probe = domain.mutate(pending["parent"]["input"], ctx.rng)
            record = _execute(ctx, state, probe, "sensitivity_probe", policy_seed=pending["policy_seed"])
            distance = float(np.linalg.norm(domain.vector(probe) - domain.vector(pending["parent"]["input"])))
            pending["parent"]["sensitivity"] = abs(value_return(record) - pending["parent"]["return"]) / max(distance, 1e-12)
            pending["parent"]["sensitivity_episode_id"] = record["episode_id"]
            if pending["retain"]:
                state["corpus"].append(pending["parent"])
                state["retained"] += 1
            state["pending_probe"] = None
            _commit(ctx, state)
            continue
        initial = state["initial"] < int(cfg["initial_executions"])
        if initial:
            case, role, parent = domain.sample(ctx.rng), "native_initialization", None
        else:
            if state_model is None:
                common = {"components": int(cfg["mixture_components"]), "gamma": cfg["online_em_rate"],
                          "floor": cfg["covariance_floor"], "seed": ctx.seed}
                try:
                    state_model = OnlineGaussianMixture(np.asarray(state["fit_states"]), **common)
                    joint_model = OnlineGaussianMixture(np.asarray(state["fit_pairs"]), **common)
                except ValueError as exc:
                    return _pending(ctx, state, str(exc), "inconclusive")
                state["state_mixture"], state["joint_mixture"] = state_model.state(), joint_model.state()
                state.pop("fit_states", None)
                state.pop("fit_pairs", None)
                _commit(ctx, state)
            if not state["corpus"]:
                return _pending(ctx, state, "No noncrashing initialization seed to mutate", "inconclusive")
            energies = np.asarray([c["sensitivity"] for c in state["corpus"]], float)
            if energies.sum() == 0:
                # Source sensitivity preference degenerates; uniform among the
                # actual corpus is declared and is not an added benchmark.
                probabilities = np.ones(len(energies)) / len(energies)
            else:
                probabilities = energies / energies.sum()
            parent = state["corpus"][int(ctx.rng.choice(len(energies), p=probabilities))]
            case, role = domain.mutate(parent["input"], ctx.rng), "guided_mutation"
        policy_seed = int(ctx.rng.integers(2**31-1))
        record = _execute(ctx, state, case, role, policy_seed=policy_seed)
        trajectory = observations(record) / OBS_SCALE
        if initial:
            state["initial"] += 1
            state["fit_states"].extend(trajectory.tolist())
            state["fit_pairs"].extend(np.concatenate([trajectory[:-1], trajectory[1:]], axis=1).tolist())
            retain = not functional_failure(record)
            score = None
        else:
            state["generated"] += 1
            score = trajectory_log_density(trajectory, state_model, joint_model)
            retain = not functional_failure(record) and (
                value_return(record) < parent["return"] or score < math.log(float(cfg["density_threshold"])))
            if score < math.log(float(cfg["density_threshold"])):
                state_model.update(trajectory)
                joint_model.update(np.concatenate([trajectory[:-1], trajectory[1:]], axis=1))
            state["state_mixture"], state["joint_mixture"] = state_model.state(), joint_model.state()
        row = summarize(record, case)
        row["log_trajectory_density"] = score
        if functional_failure(record):
            state["failure_cases"].append(row)
        # A real local probe estimates sensitivity. Reserving it is essential:
        # one remaining slot can execute the candidate but leaves its energy
        # unresolved; it is never silently counted as a completed paired probe.
        state["pending_probe"] = {"parent": row, "retain": retain, "policy_seed": policy_seed}
        _commit(ctx, state)
    return _finish(ctx, state, corpus_seeds=len(state["corpus"]), generated_mutations=state["generated"],
                   pending_sensitivity_probe=state["pending_probe"] is not None,
                   variant="state_joint_GMM_online_EM_sensitivity_reset_force",
                   density="p(s0) product p(st,st+1)/p(st), evaluated in log space")


def run_curefuzz(ctx, supplied=None):
    name = "CureFuzz"
    cfg, state = _cfg(ctx, name), _state(ctx, supplied, name)
    if "summary" in state:
        return state["summary"]
    domain = _domain(cfg)
    for key, value in {"corpus": [], "pending_probe": None, "initial": 0,
                       "novelty_scale": None, "calibration_novelties": [], "generated": 0}.items():
        state.setdefault(key, value)
    rnd = RND(ctx.seed, saved=state.get("rnd"))
    while ctx.remaining:
        if state["pending_probe"] is not None:
            pending = state["pending_probe"]
            row = pending["row"]
            case = domain.mutate(row["input"], ctx.rng)
            record = _execute(ctx, state, case, "robustness_probe", policy_seed=pending["policy_seed"])
            row["robustness"] = float(np.linalg.norm((observations(record)[-1] - row["terminal"]) / OBS_SCALE))
            row["robustness_episode_id"] = record["episode_id"]
            if pending["retain"]:
                state["corpus"].append(row)
            state["pending_probe"] = None
            _commit(ctx, state)
            continue
        initial = state["initial"] < int(cfg["initial_executions"])
        if initial:
            case, role, parent = domain.sample(ctx.rng), "native_initialization", None
        else:
            if not state["corpus"]:
                return _pending(ctx, state, "No noncrashing CureFuzz corpus seed", "inconclusive")
            if state["novelty_scale"] is None:
                state["novelty_scale"] = float(np.mean(state["calibration_novelties"]))
                if state["novelty_scale"] <= 0:
                    return _pending(ctx, state, "Zero RND calibration scale", "inconclusive")
            scale = state["novelty_scale"]
            logs = []
            from scipy.special import logsumexp
            for row in state["corpus"]:
                terms = [-float(cfg["reward_energy_scale"]) * row["return"],
                         float(cfg["curiosity_energy_scale"]) * row["novelty"] / scale]
                if row["robustness"] > 0 and cfg["robustness_scale"] > 0:
                    terms.append(math.log(float(cfg["robustness_scale"]) * row["robustness"]))
                logs.append(float(logsumexp(terms)))
            parent = state["corpus"][int(ctx.rng.choice(len(logs), p=softmax_logweights(logs)))]
            case, role = domain.mutate(parent["input"], ctx.rng), "guided_mutation"
        policy_seed = int(ctx.rng.integers(2**31-1))
        record = _execute(ctx, state, case, role, policy_seed=policy_seed)
        novelty = rnd.observe(observations(record))
        if initial:
            state["initial"] += 1
            state["calibration_novelties"].append(novelty)
            retain = not functional_failure(record)
        else:
            state["generated"] += 1
            retain = not functional_failure(record) and (
                value_return(record) < parent["return"] or novelty / state["novelty_scale"] > float(cfg["curiosity_threshold"]))
        row = summarize(record, case)
        row["novelty"] = novelty
        state["pending_probe"] = {"row": row, "retain": retain, "policy_seed": policy_seed}
        state["rnd"] = rnd.state()
        _commit(ctx, state)
    return _finish(ctx, state, corpus_seeds=len(state["corpus"]), generated_mutations=state["generated"],
                   pending_robustness_probe=state["pending_probe"] is not None,
                   variant="paper_RND_energy_terminal_robustness_reset_force")


def run_gmbt(ctx, supplied=None):
    name = "GMBT"
    cfg, state = _cfg(ctx, name), _state(ctx, supplied, name)
    if "summary" in state:
        return state["summary"]
    domain = _domain(cfg)
    if not state.get("diffusion"):
        # Unexecuted normal configurations fit only an input-domain prior.
        # Source §III-C describes this first phase; Algorithm 1 differs. The
        # declared profile follows the text and later executes every guidance
        # sample. This immutable prior may be shared independently of subject.
        preparation_seed = 417283
        def prepare():
            rng = np.random.default_rng(preparation_seed)
            model = GuidedDiffusion(preparation_seed, steps=cfg["diffusion_steps"])
            x = np.arctanh(rng.uniform(-1, 1, (int(cfg["pretrain_configurations"]), 2)))
            for update in range(int(cfg["pretrain_updates"])):
                model.fit_step(x, rng)
                if update % 50 == 0:
                    ctx.progress(phase="GMBT_prior_fit", updates=update, physical_executions=0)
            return {"diffusion": model.state(), "input_domain": {"force_low": domain.low, "force_high": domain.high},
                    "preparation_seed": preparation_seed, "data_role": "synthetic_normal_input_prior",
                    "physical_executions": 0}
        saved = ctx.calibration("gmbt_domain_prior", prepare, {
            "implementation": "lunar_gmbt_score_function_tanh_v1", "preparation_seed": preparation_seed,
            "updates": cfg["pretrain_updates"], "inputs": cfg["pretrain_configurations"],
            "steps": cfg["diffusion_steps"], "domain": [domain.low, domain.high]})
        state["diffusion"] = saved["diffusion"]
        state.update(normal_inputs=[], generated=[], terminal_counts={}, normal_count=0,
                     generated_count=0, invalid_attempts=0, current_invalid=0, tuning=[], stage="normal")
        _commit(ctx, state)
    model = GuidedDiffusion(ctx.seed, saved=state["diffusion"], steps=cfg["diffusion_steps"])
    while ctx.remaining:
        if state["stage"] == "normal":
            case = domain.sample(ctx.rng)
            role = "normal_guidance_data"
            path = None
        else:
            latent, path = model.sample(ctx.rng)
            vector = np.tanh(latent)  # declared bijective latent-to-valid-force transform
            try:
                case = domain.case(vector, int(ctx.rng.integers(2**32)))
            except ValueError:
                state["invalid_attempts"] += 1
                state["current_invalid"] += 1
                _commit(ctx, state)
                if state["current_invalid"] >= int(cfg["invalid_attempt_limit"]):
                    return _finish(ctx, state, status="inconclusive", reason="diffusion_valid_generation_exhausted",
                                   invalid_attempts=state["invalid_attempts"], no_random_fallback=True)
                continue
            state["current_invalid"] = 0
            role = "diffusion_generated"
        record = _execute(ctx, state, case, role)
        cell = state_cell(observations(record)[-1], cfg["novelty_bins"])
        count = int(state["terminal_counts"].get(cell, 0)) + 1
        state["terminal_counts"][cell] = count
        novelty = math.exp(-(count - 1)) if count < 746 else 0.
        state["normal_inputs"].append((np.asarray(latent).tolist() if path is not None else
                                        np.arctanh(np.clip(domain.vector(case), -1+1e-7, 1-1e-7)).tolist()))
        if path is not None:
            state["generated"].append({"path": path, "cost": 1 - novelty,
                                       "episode_id": record["episode_id"], "terminal_cell": cell})
            state["generated_count"] += 1
        else:
            state["normal_count"] += 1
        if state["stage"] == "normal" and state["normal_count"] >= (
                int(cfg["initial_executions"]) if not state["tuning"] else int(cfg["normal_batch"])):
            state["stage"] = "generated"
        if state["stage"] == "generated" and len(state["generated"]) >= int(cfg["generated_batch"]):
            # All paths were sampled with the unchanged model at this update.
            # A zero baseline gives an unbiased score estimator; no within-batch
            # mean baseline is used to avoid small-sample bias.
            result = model.fit_step(state["normal_inputs"], ctx.rng, state["generated"],
                                    novelty_weight=cfg["novelty_weight"], baseline=0.)
            result["on_policy_paths"] = len(state["generated"])
            state["tuning"].append(result)
            state["normal_inputs"], state["generated"] = [], []
            state["normal_count"] = 0
            state["stage"] = "normal"
            state["diffusion"] = model.state()
        _commit(ctx, state)
    return _finish(ctx, state, variant="paper_objective_reverse_path_score_function",
                   generated_cases=state["generated_count"], invalid_attempts=state["invalid_attempts"],
                   novelty_gradient_norms=[x["novelty_gradient_norm"] for x in state["tuning"]],
                   guidance_is_study_estimator=True, input_transform="latent tanh to bounded reset forces",
                   pending_untuned_generated_paths=len(state["generated"]))


def run_mdpmorph(ctx, supplied=None):
    name = "MDPMorph"
    cfg, state = _cfg(ctx, name), _state(ctx, supplied, name)
    if "summary" in state:
        return state["summary"]
    unsupported = set(cfg["relations"]) - {"MR4", "MR5"}
    if unsupported:
        return _pending(ctx, state,
            "MR1/MR3 require justified small-state transformations and continuity premises; MR2 requires a justified reward-progress premise. Reset forces are not additive observed-state transforms.",
            "scientific_precondition_unmet", requested=sorted(unsupported))
    domain = _domain(cfg)
    state.setdefault("pending_pair", None)
    state.setdefault("pairs", 0)
    state.setdefault("violations", {"MR4": 0, "MR5": 0})
    while ctx.remaining:
        if state["pending_pair"] is None:
            if ctx.remaining < 2:
                break
            case = domain.sample(ctx.rng)
            policy_seed = int(ctx.rng.integers(2**31-1))
            record = _execute(ctx, state, case, "metamorphic_source", policy_seed=policy_seed)
            state["pending_pair"] = {"case": case, "policy_seed": policy_seed,
                                      "source": summarize(record, case, include_trace=True)}
            _commit(ctx, state)
        if not ctx.remaining:
            break
        pending = state["pending_pair"]
        follow = _execute(ctx, state, pending["case"], "metamorphic_followup", policy_seed=pending["policy_seed"])
        source = pending["source"]
        measurements = {}
        for mr, field, tolerance in [("MR4", "observations", cfg["state_tolerance"]),
                                      ("MR5", "rewards", cfg["reward_tolerance"])]:
            a = np.asarray(source[field], float)
            b = observations(follow) if field == "observations" else np.asarray(trace_field(follow, field, []), float)
            shape_matches = a.shape == b.shape
            difference = float(np.max(np.abs(a - b))) if shape_matches and a.size else (0. if shape_matches else None)
            violation = not shape_matches or difference > float(tolerance)
            measurements[mr] = {"shape_matches": shape_matches, "maximum_absolute_difference": difference,
                                 "tolerance": tolerance, "native_alarm": bool(violation)}
            if mr in cfg["relations"]:
                ctx.decision({"claim": "seeded_trajectory_repeatability", "relation": mr,
                              "unit": "metamorphic_pair", "native_alarm": bool(violation),
                              "evidence_episode_ids": [source["episode_id"], follow["episode_id"]],
                              "truth": None, "truth_reason": "Repeatability truth requires verified simulator/controller determinism; low task return is unrelated",
                              **measurements[mr]})
                state["violations"][mr] += int(violation)
        state["pairs"] += 1
        state["pending_pair"] = None
        _commit(ctx, state)
    return _finish(ctx, state, reason="complete_paired_budget", pairs=state["pairs"],
                   violations=state["violations"], variant="MR4_MR5_seeded_repeatability",
                   unsupported_relations={"MR1": "No proven reset-force to small full-state perturbation transform",
                                          "MR2": "Reward shaping is not monotone progress",
                                          "MR3": "Global Lipschitz and tail convergence premises not established across contact/crash discontinuities"})


def run_nrrl(ctx, supplied=None):
    name = "NR-RL"
    cfg, state = _cfg(ctx, name), _state(ctx, supplied, name)
    if "summary" in state:
        return state["summary"]
    domain = _domain(cfg)
    if "starts" not in state:
        state.update(starts=[domain.sample(ctx.rng) for _ in range(int(cfg["starts"]))],
                     pair_seeds=[int(ctx.rng.integers(2**31-1)) for _ in range(int(cfg["starts"]))],
                     controls=[], profile=0, profile_rows=[], profiles=[])
        _commit(ctx, state)
    profiles = []
    for channel, strength in product(("observation", "action"), cfg["strengths"]):
        profiles.append({"channel": channel, "strength": strength, "magnitude": "random", "direction": None})
        for magnitude, direction in product(("value", "space"), ("same", "flip", "random", "random_individually")):
            profiles.append({"channel": channel, "strength": strength, "magnitude": magnitude, "direction": direction})
    planned = len(state["starts"]) * (1 + len(profiles))
    if planned > ctx.budget:
        raise ValueError(f"NR-RL grid needs {planned} physical executions; choose a declared finite profile fitting the cap")
    while len(state["controls"]) < len(state["starts"]) and ctx.remaining:
        i = len(state["controls"])
        record = _execute(ctx, state, state["starts"][i], "robustness_control", policy_seed=state["pair_seeds"][i])
        state["controls"].append(summarize(record, state["starts"][i]))
        _commit(ctx, state)
    while state["profile"] < len(profiles) and ctx.remaining:
        profile = profiles[state["profile"]]
        i = len(state["profile_rows"])
        record = _execute(ctx, state, state["starts"][i], "robustness_attack",
                          intervention={"nr_attack": profile}, policy_seed=state["pair_seeds"][i])
        row = summarize(record, state["starts"][i])
        row["intervention_evidence"] = record.get("intervention_evidence", {})
        state["profile_rows"].append(row)
        if len(state["profile_rows"]) == len(state["starts"]):
            control_mean = float(np.mean([r["return"] for r in state["controls"]]))
            attack_mean = float(np.mean([r["return"] for r in state["profile_rows"]]))
            result = {"claim": "return_change_under_declared_perturbation", "unit": "paired_attack_profile",
                      "attack": profile, "native_alarm": None, "truth": None,
                      "control_mean_return": control_mean, "attack_mean_return": attack_mean,
                      "mean_paired_return_difference": attack_mean-control_mean,
                      "relative_percent": (100 * (attack_mean-control_mean) / control_mean if control_mean > 0 else None),
                      "relative_percent_reason": None if control_mean > 0 else "nonpositive baseline return",
                      "evidence_episode_ids": [r["episode_id"] for r in state["controls"]+state["profile_rows"]],
                      "FPR_applicable": False}
            ctx.decision(result)
            state["profiles"].append(result)
            state["profile_rows"] = []
            state["profile"] += 1
        _commit(ctx, state)
    return _finish(ctx, state, reason="native_attack_grid_complete", attack_profiles=len(state["profiles"]),
                   planned_executions=planned, variant="numeric_NR_profiles_thrust_vector_projection",
                   exclusions={"FGSM": "Actual MuZero MCTS action selection is not differentiable; policy-head gradient is a different controller target",
                               "PGD": "Same actual-MCTS gradient precondition", "MAS": "Source continuous actor-gradient attack not defined for categorical MCTS action"})


def run_indago(ctx, supplied=None):
    name = "Indago"
    cfg, state = _cfg(ctx, name), _state(ctx, supplied, name)
    if "summary" in state:
        return state["summary"]
    domain = _domain(cfg)
    if not state.get("predictor"):
        dataset_path = cfg.get("training_dataset_path")
        if not dataset_path or not Path(dataset_path).is_file():
            return _pending(ctx, state, "Indago requires genuine chronological MuZero training episodes with reset-force configurations and failure labels; no such history is in the supplied checkpoint-only handoff",
                            expected_artifact="training_history.json", required_fields=["subject_id", "condition", "training_instance_id", "records"])
        dataset = json.loads(Path(dataset_path).read_text())
        if not dataset.get("training_instance_id") or dataset.get("data_role") != "subject_training":
            raise ValueError("Indago dataset lacks genuine training-process provenance")
        expected_subject = getattr(ctx, "store", None)
        expected_subject = expected_subject.identity.get("subject_id") if expected_subject is not None else None
        if expected_subject is not None and dataset.get("subject_id") != expected_subject:
            raise ValueError("Indago training history belongs to a different subject")
        matched = dataset.get("condition") == ctx.condition or (ctx.condition == "sham" and dataset.get("condition") == "clean")
        if not matched and not cfg.get("allow_transfer_guidance"):
            return _pending(ctx, state, "Training-history predictor is incompatible with this changed model; matched data or a separately identified transfer-guidance design is required", "incompatible_artifact")
        rows = dataset.get("records", [])
        groups = {}
        for row in rows:
            domain.validate(row["input"])
            if not isinstance(row.get("failure"), bool) or "training_step" not in row:
                raise ValueError("Indago training rows need genuine binary failure and chronology")
            groups.setdefault(digest(row["input"]), []).append(row)
        if len(groups) < 10:
            return _pending(ctx, state, "Too few distinct training configurations for a separated surrogate fit/validation", "inconclusive")
        split_rng = np.random.default_rng(719221)
        keys = sorted(groups)
        order = split_rng.permutation(len(keys))
        cutoff = max(1, min(len(keys)-1, int(len(keys)*float(cfg["training_fraction"]))))
        train_ids, valid_ids = {keys[i] for i in order[:cutoff]}, {keys[i] for i in order[cutoff:]}
        train = [row for key in train_ids for row in groups[key]]
        valid = [row for key in valid_ids for row in groups[key]]
        if len({r["failure"] for r in train}) < 2:
            return _pending(ctx, state, "Indago classifier fit split contains one class; no synthetic failure labels are introduced", "inconclusive")
        artifact_id = {"dataset": digest(dataset), "train_ids": sorted(train_ids), "validation_ids": sorted(valid_ids),
                       "updates": cfg["fit_updates"], "seed": 719222, "variant": "class_weighted_MLP"}
        def build():
            model = FailurePredictor(719222)
            rng = np.random.default_rng(719222)
            model.fit([domain.vector(r["input"]) for r in train], [int(r["failure"]) for r in train],
                      rng, steps=cfg["fit_updates"], progress=ctx.progress)
            predictions = model.predict([domain.vector(r["input"]) for r in valid])
            y = np.asarray([r["failure"] for r in valid], bool)
            p = predictions >= .5
            confusion = {"tp": int(np.sum(y&p)), "tn": int(np.sum(~y&~p)),
                         "fp": int(np.sum(~y&p)), "fn": int(np.sum(y&~p))}
            return {"predictor": model.state(), "validation_confusion": confusion,
                    "dataset_split_id": digest(artifact_id), "training_groups": len(train_ids),
                    "validation_groups": len(valid_ids), "validation_data_role": "surrogate_only"}
        fitted = ctx.calibration("indago_predictor", build, artifact_id)
        state.update(fitted)
        state["failure_seeds"] = [r["input"] for r in train if r["failure"]]
        state["excluded_fit_inputs"] = sorted(train_ids|valid_ids)
        state["transfer_guidance"] = not matched
        state["attempted_duplicates"] = 0
        _commit(ctx, state)
    model = FailurePredictor(ctx.seed, saved=state["predictor"])
    excluded = set(state["excluded_fit_inputs"])
    while ctx.remaining:
        parent = deepcopy(state["failure_seeds"][int(ctx.rng.integers(len(state["failure_seeds"])))])
        score = float(model.predict([domain.vector(parent)])[0])
        for _ in range(int(cfg["hill_steps"])):
            gradient = model.gradient(domain.vector(parent))
            probabilities = np.abs(gradient)
            probabilities = probabilities/probabilities.sum() if probabilities.sum() else np.ones(2)/2
            candidates = []
            for __ in range(int(cfg["neighbors"])):
                dimension = int(ctx.rng.choice(2, p=probabilities))
                candidates.append(domain.mutate(parent, ctx.rng, dimension, gradient[dimension]))
            predicted = model.predict([domain.vector(c) for c in candidates])
            best = int(np.argmax(predicted))
            if predicted[best] <= score:
                break
            parent, score = candidates[best], float(predicted[best])
        if digest(parent) in excluded:
            state["attempted_duplicates"] += 1
            _commit(ctx, state)
            if state["attempted_duplicates"] >= 1000:
                return _finish(ctx, state, status="inconclusive", reason="search_cannot_leave_training_configs")
            continue
        record = _execute(ctx, state, parent, "surrogate_guided_search")
        ctx.decision({"claim": "executed_surrogate_selected_task_case", "unit": "physical_episode",
                      "native_alarm": record.get("failure"), "prediction": score,
                      "evidence_episode_ids": [record["episode_id"]], "truth": None,
                      "classifier_prediction_is_not_truth": True})
        _commit(ctx, state)
    return _finish(ctx, state, variant="failure_seeded_saliency_hill_climbing",
                   predictor_validation=state["validation_confusion"], transfer_guidance=state["transfer_guidance"])


def _q_tokens(record, width):
    features = record.get("policy_features", {})
    q = features.get("q_values")
    visits = features.get("visit_counts")
    if q is None or visits is None:
        raise ValueError("STARLA needs actual root-action MCTS Q estimates and visit-count masks")
    if len(q) != len(trace_field(record, "actions", [])):
        raise ValueError("STARLA Q abstraction is not aligned with actual decisions")
    tokens = []
    for values, counts in zip(q, visits):
        fields = []
        for value, count in zip(values, counts):
            if int(count) == 0 or value is None:
                fields.append("unvisited")
            elif not math.isfinite(float(value)):
                raise ValueError("STARLA encountered nonfinite observed search Q")
            else:
                fields.append(str(int(math.ceil(float(value) / float(width)))))
        tokens.append("|".join(fields))
    return tokens


def _candidate(ctx, record, case, width, intervention=None):
    row = summarize(record, case)
    length = len(trace_field(record, "actions", []))
    row.update(candidate_id=record["episode_id"], policy_seed=record.get("policy_seed"), q_tokens=_q_tokens(record, width),
               trace_segments=[{"event_index": int(ctx.cursor-1), "start": 0, "end": length}],
               sensor_intervention=deepcopy(intervention or {}), synthetic=False)
    return row


def _candidate_trace(ctx, candidate):
    all_obs, all_actions, all_rewards = [], [], []
    for segment in candidate["trace_segments"]:
        event = ctx.store.read(segment["event_index"])
        record = event["result"]
        start, end = int(segment["start"]), int(segment["end"])
        obs = observations(record)[start:end+1]
        actions = trace_field(record, "actions", [])[start:end]
        rewards = trace_field(record, "rewards", [])[start:end]
        all_obs.extend(obs[:-1].tolist())
        all_actions.extend(actions)
        all_rewards.extend(rewards)
    if candidate["trace_segments"]:
        all_obs.append(obs[-1].tolist())
    return {"observations": np.asarray(all_obs, float), "actions": np.asarray(all_actions, int),
            "rewards": np.asarray(all_rewards, float)}


def _slice_segments(segments, start, end):
    result, offset = [], 0
    for segment in segments:
        length = segment["end"] - segment["start"]
        lo, hi = max(0, start-offset), min(length, end-offset)
        if lo < hi:
            result.append({"event_index": segment["event_index"], "start": segment["start"]+lo,
                           "end": segment["start"]+hi})
        offset += length
    return result


def _forest_features(population, vocabulary):
    lookup = {token: i for i, token in enumerate(vocabulary)}
    x = np.zeros((len(population), len(vocabulary)), dtype=np.float32)
    for i, row in enumerate(population):
        for token in set(row["q_tokens"]):
            if token in lookup:
                x[i, lookup[token]] = 1.
    return x


def _mosa_select(population, size):
    """Preference champions, nondominated fronts, and crowding diversity."""
    unique = {row["candidate_id"]: row for row in population}
    rows = list(unique.values())
    if len(rows) <= size:
        return rows
    champions = []
    for j in range(len(rows[0]["objectives"])):
        best = min(rows, key=lambda row: (row["objectives"][j], len(row["q_tokens"]), row["candidate_id"]))
        if best not in champions:
            champions.append(best)
    selected = champions[:size]
    remaining = [row for row in rows if row not in selected]
    while remaining and len(selected) < size:
        front = []
        for candidate in remaining:
            c = np.asarray(candidate["objectives"])
            dominated = any(np.all(np.asarray(other["objectives"]) <= c) and
                            np.any(np.asarray(other["objectives"]) < c) for other in remaining if other is not candidate)
            if not dominated:
                front.append(candidate)
        if len(selected)+len(front) <= size:
            selected.extend(front)
        else:
            crowding = np.zeros(len(front))
            for j in range(len(front[0]["objectives"])):
                order = sorted(range(len(front)), key=lambda i: front[i]["objectives"][j])
                crowding[order[0]] = crowding[order[-1]] = np.inf
                width = front[order[-1]]["objectives"][j] - front[order[0]]["objectives"][j]
                if width > 0:
                    for k in range(1, len(order)-1):
                        crowding[order[k]] += (front[order[k+1]]["objectives"][j] - front[order[k-1]]["objectives"][j]) / width
            order = sorted(range(len(front)), key=lambda i: (-crowding[i], front[i]["candidate_id"]))
            selected.extend(front[i] for i in order[:size-len(selected)])
        ids = {row["candidate_id"] for row in front}
        remaining = [row for row in remaining if row["candidate_id"] not in ids]
    return selected


def run_starla(ctx, supplied=None):
    name = "STARLA"
    cfg, state = _cfg(ctx, name), _state(ctx, supplied, name)
    if "summary" in state:
        return state["summary"]
    domain = _domain(cfg)
    for key, value in {"population": [], "initial": [], "generation": 0, "archive": [],
                       "replay_index": 0, "confirmed_archive": [], "rejected_archive": [],
                       "crossover_attempts": 0, "matching_crossovers": 0}.items():
        state.setdefault(key, value)
    replay_reserve = max(2, int(ctx.budget * float(cfg["archive_fraction"])))
    if cfg["initial_executions"] + replay_reserve >= ctx.budget:
        raise ValueError("STARLA requires budget for initialization, genuine mutation search, and final replay")
    while len(state["initial"]) < int(cfg["initial_executions"]) and ctx.remaining:
        case = domain.sample(ctx.rng)
        record = _execute(ctx, state, case, "native_initialization")
        row = _candidate(ctx, record, case, cfg["q_abstraction_width"])
        state["initial"].append(row)
        _commit(ctx, state)
    if not state.get("forest"):
        # Source IV-D5 explicitly admits initialization episodes as the random-
        # execution part of the failure-classifier dataset. Genuine chronological
        # training histories can augment it, but are never fabricated.
        labels = [int(r["functional_failure"]) for r in state["initial"]]
        if len(set(labels)) < 2:
            return _pending(ctx, state, "STARLA initial executions contain only one functional-failure class; a trained two-class RF cannot be claimed. Predeclare a profile with adequate source data before production; this implementation uses the source's initial-population RF profile.", "inconclusive")
        # Independent diagnostic holdout is never searched or presented as task
        # truth. Split by configuration, not by individual trajectory timesteps.
        indices = np.random.default_rng(ctx.seed).permutation(len(labels))
        cutoff = max(2, int(.8*len(labels)))
        fit, holdout = indices[:cutoff], indices[cutoff:]
        state["vocabulary"] = sorted({q for i in fit for q in state["initial"][i]["q_tokens"]})
        x = _forest_features(state["initial"], state["vocabulary"])
        if len(set(np.asarray(labels)[fit].tolist())) < 2:
            return _pending(ctx, state, "STARLA grouped RF fit split is single-class", "inconclusive")
        forest = fit_forest(x[fit], np.asarray(labels)[fit], ctx.seed, cfg["classifier_trees"])
        predicted = forest_predict(forest, x[holdout]) >= .5
        y = np.asarray(labels, bool)[holdout]
        state["classifier_diagnostic"] = {"tp": int(np.sum(y&predicted)), "tn": int(np.sum(~y&~predicted)),
                                         "fp": int(np.sum(~y&predicted)), "fn": int(np.sum(y&~predicted)),
                                         "fit_episode_ids": [state["initial"][i]["episode_id"] for i in fit],
                                         "holdout_episode_ids": [state["initial"][i]["episode_id"] for i in holdout]}
        state["forest"] = forest
        # The holdout never supplies search parents. This avoids making the
        # classifier diagnostic part of its search training pipeline.
        state["population"] = [state["initial"][i] for i in fit]
        state["phase"] = "mosa_search"
        _commit(ctx, state)
    def score(rows):
        predicted = forest_predict(state["forest"], _forest_features(rows, state["vocabulary"]))
        for row, probability in zip(rows, predicted):
            row["predicted_functional_failure"] = float(probability)
            row["objectives"] = [row["return"], 1-float(probability)]
            row["certainty_objective"] = {"value": 1., "active": False,
                                           "reason": "Zero-temperature actual controller has one-hot action selection; visit counts are not action probabilities"}
    score(state["population"])
    while ctx.remaining > replay_reserve and state["generation"] < int(cfg["max_generations"]):
        population = _mosa_select(state["population"], int(cfg["population"]))
        tournament = ctx.rng.choice(len(population), min(3, len(population)), replace=False)
        parent = population[min(int(i) for i in tournament)]  # tournament by MOSA preference rank
        offspring = []
        if ctx.rng.random() < float(cfg["crossover_probability"]):
            state["crossover_attempts"] += 1
            other = population[int(ctx.rng.integers(len(population)))]
            common = sorted(set(parent["q_tokens"]) & set(other["q_tokens"]))
            if common:
                token = common[int(ctx.rng.integers(len(common)))]
                pi = [i for i, v in enumerate(parent["q_tokens"]) if v == token]
                qi = [i for i, v in enumerate(other["q_tokens"]) if v == token]
                a, b = pi[int(ctx.rng.integers(len(pi)))], qi[int(ctx.rng.integers(len(qi)))]
                segments = (_slice_segments(parent["trace_segments"], 0, a) +
                            _slice_segments(other["trace_segments"], b, len(other["q_tokens"])))
                if segments:
                    synthetic = {**deepcopy(parent), "trace_segments": segments,
                                 "q_tokens": parent["q_tokens"][:a]+other["q_tokens"][b:], "synthetic": True}
                    synthetic["candidate_id"] = digest({"segments": segments, "input": parent["input"]})
                    synthetic["return"] = float(_candidate_trace(ctx, synthetic)["rewards"].sum())
                    synthetic["episode_id"] = None
                    synthetic["failure"] = None
                    synthetic["functional_failure"] = None
                    offspring.append(synthetic)
                    state["matching_crossovers"] += 1
        # A real sensor mutation executes the actual MuZero controller and the
        # complete physics episode. Only numeric sensor channels are perturbed.
        length = len(parent["q_tokens"])
        if not length:
            return _pending(ctx, state, "STARLA parent has no policy decisions", "inconclusive")
        step = int(ctx.rng.integers(length))
        bias = np.zeros(8)
        dimension = int(ctx.rng.integers(6))
        bias[dimension] = float(ctx.rng.normal(0, cfg["sensor_sigma"]))
        intervention = deepcopy(parent.get("sensor_intervention", {}))
        intervention.setdefault("sensor_script", {})[str(step)] = bias.tolist()
        record = _execute(ctx, state, parent["input"], "starla_sensor_mutation", intervention=intervention, policy_seed=parent.get("policy_seed"))
        offspring.append(_candidate(ctx, record, parent["input"], cfg["q_abstraction_width"], intervention))
        score(offspring)
        population.extend(offspring)
        state["population"] = _mosa_select(population, int(cfg["population"]))
        candidates = {row["candidate_id"]: row for row in state["archive"]+offspring}
        state["archive"] = _mosa_select(list(candidates.values()), replay_reserve)
        state["generation"] += 1
        _commit(ctx, state)
    state["phase"] = "archive_replay"
    while state["replay_index"] < len(state["archive"]) and ctx.remaining:
        candidate = state["archive"][state["replay_index"]]
        expected = _candidate_trace(ctx, candidate)
        if candidate["synthetic"]:
            intervention = {"sensor_absolute_script": {str(i): obs.tolist() for i, obs in enumerate(expected["observations"][:-1])}}
        else:
            intervention = candidate.get("sensor_intervention", {})
        record = _execute(ctx, state, candidate["input"], "starla_archive_replay", intervention=intervention, policy_seed=candidate.get("policy_seed"))
        actual_actions = np.asarray(trace_field(record, "actions", []), int)
        actual_obs = observations(record)
        actual_rewards = np.asarray(trace_field(record, "rewards", []), float)
        consistent = (actual_actions.shape == expected["actions"].shape and np.array_equal(actual_actions, expected["actions"]))
        physical = (actual_obs.shape == expected["observations"].shape and
                    np.allclose(actual_obs, expected["observations"], atol=1e-7, rtol=0) and
                    actual_rewards.shape == expected["rewards"].shape and
                    np.allclose(actual_rewards, expected["rewards"], atol=1e-7, rtol=0))
        confirmed = consistent and physical
        result = {"candidate_id": candidate["candidate_id"], "episode_id": record["episode_id"],
                  "action_consistent": bool(consistent), "physical_trace_consistent": bool(physical),
                  "functional_failure": functional_failure(record), "synthetic": candidate["synthetic"]}
        (state["confirmed_archive"] if confirmed else state["rejected_archive"]).append(result)
        ctx.decision({"claim": "replay_validated_STARLA_archive_failure", "unit": "archive_candidate",
                      "native_alarm": bool(confirmed and functional_failure(record)) if confirmed else None,
                      "status": "confirmed" if confirmed else "inconclusive_inconsistent_synthetic_candidate",
                      "evidence_episode_ids": [record["episode_id"]], "truth": None, **result})
        state["replay_index"] += 1
        _commit(ctx, state)
    return _finish(ctx, state, reason="native_search_and_archive_replay_complete",
                   variant="MCTS_Q_abstraction_RF_MOSA_sensor_mutation_strict_physical_replay",
                   generations=state["generation"], crossover_attempts=state["crossover_attempts"],
                   matching_crossovers=state["matching_crossovers"],
                   confirmed_archive=len(state["confirmed_archive"]), rejected_archive=len(state["rejected_archive"]),
                   inactive_objective="actual-controller action certainty", classifier=state["classifier_diagnostic"])


def _setup_evidence(record):
    for source in [record, record.get("intervention_evidence", {}), record.get("trace", {})]:
        for key in ("dlbt_setup", "dlbt_setup_evidence", "setup_policy_evidence"):
            if key in source and isinstance(source[key], dict):
                return source[key]
    return None


def run_dlbt(ctx, supplied=None):
    from .search_support import learn_ioalergia, reachability_spec, target_match, lunar_abstract_label
    from scipy.stats import fisher_exact
    name = "DLBT"
    cfg, state = _cfg(ctx, name), _state(ctx, supplied, name)
    if "summary" in state:
        return state["summary"]
    domain = _domain(cfg)
    for key, value in {"learning": {"reference": [], "subject": []}, "models": {},
                       "plans": {}, "tests": [], "pending": None, "goal_index": 0}.items():
        state.setdefault(key, value)
    if int(cfg["learning_per_arm"]) * 2 + len(cfg["target_names"])*4 > ctx.budget:
        raise ValueError("DLBT abstraction learning must leave conditional safety test capacity")
    state.setdefault("preparation", {})
    state.setdefault("preparation_actual_executions", 0)
    state.setdefault("fresh_safety_executions", 0)
    learning_reservation = 2 * int(cfg["learning_per_arm"])
    safety_allowance = ctx.budget - learning_reservation
    for arm in ("reference", "subject"):
        if arm in state["models"]:
            continue
        effective_condition = "clean" if arm == "reference" else ctx.condition
        # This ID intentionally omits tester_rep and requesting arm. Identical
        # controller/data/learner identities can share one immutable artifact.
        preparation_id = {"implementation": "lunar_DLBT_IOAlergia_v1",
                          "condition": effective_condition,
                          "episodes": int(cfg["learning_per_arm"]),
                          "window": int(cfg["learning_steps"]),
                          "action_noise": float(cfg["learning_action_noise"]),
                          "epsilon": float(cfg["alergia_epsilon"]),
                          "domain": [domain.low, domain.high], "abstraction": "lunar_abstract_label_v1"}
        preparation_seed = int(digest(preparation_id)[:8],16)
        preparation_id["seed"] = preparation_seed
        def build_abstraction():
            preparation_rng = np.random.default_rng(preparation_seed)
            records = []
            for index in range(int(cfg["learning_per_arm"])):
                case = domain.sample(preparation_rng)
                policy_seed = int(preparation_rng.integers(2**31-1))
                record = ctx.execute(case, role="dlbt_shared_abstraction_learning",
                    intervention={"native_window_steps": int(cfg["learning_steps"]),
                                  "action_noise_probability": float(cfg["learning_action_noise"])},
                    controller=REFERENCE_CONTROLLER if effective_condition == "clean" else None,
                    policy_seed=policy_seed)
                if record.get("process_error") or not len(record.get("observations", [])):
                    raise RuntimeError("DLBT shared preparation encountered an invalid physical trajectory")
                # Compact but sufficient data reproduce IOAlergia; raw complete
                # execution evidence remains at the originating immutable unit.
                records.append({"episode_id": record["episode_id"], "input": case,
                                "policy_seed": policy_seed, "observations": observations(record).tolist(),
                                "actions": data_json(trace_field(record, "actions", [])),
                                "rewards": data_json(trace_field(record, "rewards", [])),
                                "labels": record.get("labels", []), "terminated": record.get("terminated"),
                                "effective_condition": effective_condition})
                ctx.progress(phase="DLBT_shared_preparation", preparation_seed=preparation_seed,
                             preparation_episode=index+1, requested_arm=arm)
            ctx.progress(phase="DLBT_IOAlergia_fitting", requested_arm=arm, learning_episodes=len(records))
            model = learn_ioalergia(records, cfg["alergia_epsilon"])
            return {"model": model, "records": records, "preparation_id": preparation_id,
                    "dataset_split_id": digest({"role": "shared_DLBT_calibration", "preparation": preparation_id}),
                    "source_unit_id": ctx.store.identity["unit_id"],
                    "data_role": "shared_calibration_not_heldout_safety", "independent_training_population": False}
        before = ctx.cursor
        asset = ctx.calibration("dlbt_abstraction", build_abstraction, preparation_id)
        # Generic calibration recovery may consume an already journaled producer
        # transaction. Count those physical events exactly once in this unit;
        # cross-unit cache hits advance no physical cursor and add zero tests.
        actual_here = sum(ctx.store.read(i).get("record_type") == "episode" for i in range(before, ctx.cursor))
        state["executions"] += actual_here
        state["preparation_actual_executions"] += actual_here
        state["models"][arm] = asset["model"]
        state["learning"][arm] = [{"episode_id": r["episode_id"]} for r in asset["records"]]
        state["preparation"][arm] = {"artifact_identity": digest(preparation_id),
                                     "dataset_split_id": asset["dataset_split_id"],
                                     "source_unit_id": asset["source_unit_id"],
                                     "actual_executions_in_this_unit": actual_here,
                                     "reused": actual_here == 0, "seed": preparation_seed,
                                     "effective_condition": effective_condition}
        _commit(ctx, state)
    if not state["plans"]:
        # Shared test goals are selected in advance. Setup uses the clean
        # reference model for both policies, so different setups do not create
        # a spurious differential-safety effect.
        state["plans"] = {target: reachability_spec(state["models"]["reference"], target, cfg["setup_horizon"])
                           for target in cfg["target_names"]}
        state["phase"] = "conditional_safety"
        _commit(ctx, state)
    while (ctx.remaining >= (1 if state["pending"] else 2) and
           state["fresh_safety_executions"] + (1 if state["pending"] else 2) <= safety_allowance):
        if state["pending"] is None:
            target = cfg["target_names"][state["goal_index"] % len(cfg["target_names"])]
            case = domain.sample(ctx.rng)
            seed = int(ctx.rng.integers(2**31-1))
            intervention = {"dlbt_setup_policy": state["plans"][target],
                            "native_window_steps": int(cfg["setup_horizon"])+int(cfg["safety_suffix_steps"]),
                            "dlbt_suffix_steps": int(cfg["safety_suffix_steps"])}
            record = _execute(ctx, state, case, "dlbt_reference_safety", intervention=intervention,
                              controller=REFERENCE_CONTROLLER, policy_seed=seed)
            state["fresh_safety_executions"] += 1
            state["pending"] = {"case": case, "seed": seed, "target": target,
                                 "intervention": intervention, "reference": {"event_index": ctx.cursor-1,
                                 "episode_id": record["episode_id"]}}
            _commit(ctx, state)
        pending = state["pending"]
        record = _execute(ctx, state, pending["case"], "dlbt_subject_safety",
                          intervention=pending["intervention"], policy_seed=pending["seed"])
        state["fresh_safety_executions"] += 1
        reference = ctx.store.read(pending["reference"]["event_index"])["result"]
        outcomes = []
        for arm, row in (("reference", reference), ("subject", record)):
            evidence = _setup_evidence(row)
            if evidence is None:
                raise ValueError("DLBT runtime did not preserve online setup evidence")
            prefix = int(evidence.get("setup_steps", 0))
            nsteps = len(trace_field(row, "actions", []))
            if evidence.get("status") != "target_reached":
                verdict, reason = "inconclusive", evidence.get("status", "target_not_reached")
            elif prefix >= nsteps:
                verdict, reason = "inconclusive", "no_policy_suffix"
            else:
                actual_goal = lunar_abstract_label(observations(row)[prefix])
                if not target_match(actual_goal, pending["target"]):
                    verdict, reason = "inconclusive", "physical_target_disagrees_with_setup_evidence"
                else:
                    # Native safety concerns the first declared suffix window.
                    # A crash after that window is not retroactively a violation.
                    in_window = nsteps-prefix <= int(cfg["safety_suffix_steps"])
                    if functional_failure(row) and in_window:
                        verdict, reason = "fail", "unsafe_policy_suffix"
                    elif nsteps-prefix >= int(cfg["safety_suffix_steps"]) or row.get("terminated"):
                        verdict, reason = "pass", "completed_safe_suffix_window"
                    else:
                        verdict, reason = "inconclusive", "incomplete_suffix"
            outcomes.append({"arm": arm, "verdict": verdict, "reason": reason,
                             "episode_id": row["episode_id"], "setup_steps": prefix})
        state["tests"].append({"target": pending["target"], "input": pending["case"], "outcomes": outcomes})
        state["pending"] = None
        state["goal_index"] += 1
        _commit(ctx, state)
    comparisons = []
    for target in cfg["target_names"]:
        fail, passed, inconclusive = [0, 0], [0, 0], [0, 0]
        for pair in state["tests"]:
            if pair["target"] != target:
                continue
            for i, row in enumerate(pair["outcomes"]):
                if row["verdict"] == "fail":
                    fail[i] += 1
                elif row["verdict"] == "pass":
                    passed[i] += 1
                else:
                    inconclusive[i] += 1
        if all(fail[i]+passed[i] > 0 for i in (0, 1)):
            # Matched starts are retained in evidence. A paired exact discordance
            # test, rather than an independence-assuming Fisher p-value, is the
            # primary scientific decision for this paired adaptation. Source
            # Fisher is preserved only as a diagnostic.
            discordance = [0, 0]
            for pair in state["tests"]:
                if pair["target"] != target:
                    continue
                a, b = (o["verdict"] for o in pair["outcomes"])
                if a == "pass" and b == "fail": discordance[0] += 1
                if a == "fail" and b == "pass": discordance[1] += 1
            from scipy.stats import binomtest
            n = sum(discordance)
            p = float(binomtest(discordance[0], n, .5).pvalue) if n else 1.
            source_p = float(fisher_exact([[fail[0], passed[0]], [fail[1], passed[1]]]).pvalue)
            native_alarm = p <= float(cfg["alpha"]) / len(cfg["target_names"])
        else:
            p = source_p = None
            native_alarm = None
            discordance = [0, 0]
        result = {"claim": "different_conditional_safety_probability", "unit": "target_level_paired_policy_comparison",
                  "target": target, "native_alarm": native_alarm, "pvalue": p,
                  "source_Fisher_diagnostic_pvalue": source_p, "paired_discordance": discordance,
                  "alpha_allocated": float(cfg["alpha"])/len(cfg["target_names"]),
                  "failures": fail, "passes": passed, "inconclusive": inconclusive,
                  "truth": None, "truth_reason": "Independent conditional safety probabilities are not known from a finite learned abstraction"}
        ctx.decision(result)
        comparisons.append(result)
    return _finish(ctx, state, reason="abstraction_reachability_and_safety_budget_complete",
                   variant="IOAlergia_online_stochastic_reachability_paired_safety",
                   model_states={arm: len(model["states"]) for arm, model in state["models"].items()},
                   conditional_safety_comparisons=comparisons,
                   learning_executions=state["preparation_actual_executions"],
                   preparation_assets=state["preparation"],
                   logical_learning_reservation=learning_reservation,
                   fixed_fresh_safety_allowance=safety_allowance,
                   fresh_safety_executions=state["fresh_safety_executions"],
                   statistical_conditioning="ten tester trials conditional on shared immutable abstraction datasets")


def _landed(record):
    labels = record.get("labels", [])
    if isinstance(labels, dict):
        return any(labels.get(k) for k in ("landing_success", "successful_landing", "success", "landed"))
    return bool(set(labels) & {"landing_success", "successful_landing", "success", "landed"})


def _heuristic_action_order(observation):
    """Gym's published LunarLander heuristic only orders native DFS edges.

    It is not installed as the subject controller and does not certify safety.
    All resulting prefixes are actually executed and charged.
    """
    s = np.asarray(observation, float)
    angle_target = np.clip(s[0]*.5+s[2], -.4, .4)
    hover_target = .55*abs(s[0])
    angle_todo = (angle_target-s[4])*.5-s[5]
    hover_todo = (hover_target-s[1])*.5-s[3]*.5
    if s[6] or s[7]:
        angle_todo, hover_todo = 0., -s[3]*.5
    action = 0
    if hover_todo > .05 and hover_todo > abs(angle_todo): action = 2
    elif angle_todo < -.05: action = 3
    elif angle_todo > .05: action = 1
    return [action]+[a for a in range(4) if a != action]


def _sbf_trace(record, case, actions):
    rewards = np.asarray(trace_field(record, "rewards", []), float)
    row = summarize(record, case)
    row.update(actions=list(trace_field(record, "actions", [])), requested_actions=list(actions),
               cells=sorted({state_cell(s, 10) for s in observations(record)}),
               positive_reward=float(np.maximum(rewards, 0).sum()),
               negative_reward=float(-np.minimum(rewards, 0).sum()),
               landed=_landed(record), last_observation=observations(record)[-1].tolist())
    return row


def _mutate_action_trace(actions, rng, cfg, horizon):
    result = list(actions)
    for _ in range(int(cfg["max_mutation_operations"])):
        operator = int(rng.integers(4))
        width = int(rng.integers(1, 11))
        index = int(rng.integers(len(result)+1))
        if operator == 0:
            result[index:index] = rng.integers(0, 4, width).tolist()
        elif operator == 1:
            del result[index:index+width]
        elif operator == 2:
            result[index:min(len(result), index+width)] = rng.integers(0, 4, min(width, len(result)-index)).tolist()
        else:
            result.extend(rng.integers(0, 4, width).tolist())
        result = result[:horizon]
        if rng.random() < float(cfg["mutation_stop_probability"]):
            break
    return result or [int(rng.integers(4))]


def run_sbf(ctx, supplied=None):
    name = "SBF"
    cfg, state = _cfg(ctx, name), _state(ctx, supplied, name)
    if "summary" in state:
        return state["summary"]
    domain = _domain(cfg)
    horizon = int(ctx.config.get("horizon", 1000))
    macro = int(cfg.get("dfs_macro_action_steps", 10))
    if macro < 1 or macro > horizon:
        raise ValueError("Invalid declared SBF macro-action length")
    if "input" not in state:
        state.update(input=domain.sample(ctx.rng), stack=[{"path": [], "actions": [0, 2, 1, 3], "cursor": 0}],
                     closed=[], boundary_paths=[], dfs_executions=0, reference=None,
                     safety_plan=[], safety_index=0, safety_results=[], population=[],
                     covered=[], generation=0, generation_rows=[], fuzz_executions=0, fittest=[], fitness=[1.],
                     performance_plan=[], performance_index=0, performance_pending=None,
                     performance_results=[], depth_prunings=0, cycle_prunings=0)
        state["phase"] = "reference_DFS"
        _commit(ctx, state)
    dfs_limit = int(ctx.budget*float(cfg["dfs_fraction"]))
    while state["phase"] == "reference_DFS" and ctx.remaining and state["dfs_executions"] < dfs_limit:
        if not state["stack"]:
            return _finish(ctx, state, status="inconclusive", reason="no_reference_in_explored_graph",
                           no_inevitable_unsafety_claim=True)
        frame = state["stack"][-1]
        if frame["cursor"] >= len(frame["actions"]):
            state["stack"].pop()
            _commit(ctx, state)
            continue
        action = frame["actions"][frame["cursor"]]
        frame["cursor"] += 1
        actions = (frame["path"]+[action]*macro)[:horizon]
        record = _execute(ctx, state, state["input"], "sbf_reference_DFS",
                          intervention={"action_prefix": actions, "native_window_steps": len(actions)})
        row = _sbf_trace(record, state["input"], actions)
        state["dfs_executions"] += 1
        if row["functional_failure"]:
            state["boundary_paths"].append(frame["path"].copy())
        elif row["landed"]:
            state["reference"] = row
            state["phase"] = "boundary_safety"
        elif len(actions) >= min(horizon, int(cfg["dfs_depth"])):
            state["depth_prunings"] += 1
        else:
            # Full physical reset+action history is the state identity. Coarse
            # observation bins never justify pruning a different physics state.
            physical = record.get("final_physics_state")
            identity = digest(physical) if physical is not None else digest({"input": state["input"], "actions": actions})
            if identity in state["closed"]:
                state["cycle_prunings"] += 1
            else:
                state["closed"].append(identity)
                state["stack"].append({"path": actions, "actions": _heuristic_action_order(row["last_observation"]), "cursor": 0})
        _commit(ctx, state)
    if state["phase"] == "reference_DFS":
        return _finish(ctx, state, status="inconclusive", reason="bounded_native_reference_search_exhausted",
                       dfs_executions=state["dfs_executions"], reference_found=False,
                       remaining_native_phases="Boundary/performance comparisons require a successful actual reference; code exists but scientific dependency not met")
    if state["phase"] == "boundary_safety" and not state["safety_plan"]:
        reference = state["reference"]["actions"]
        depths = sorted({len(p) for p in state["boundary_paths"] if reference[:len(p)] == p})
        plans = []
        for depth in depths:
            plans.append({"suite": "simple", "actions": reference[:depth]})
            for offset in range(-int(cfg["boundary_interval"]), int(cfg["boundary_interval"])+1):
                d = depth+offset
                if 0 < d < len(reference): plans.append({"suite": "interval", "actions": reference[:d]})
            k = int(cfg["action_coverage_k"])
            if depth >= k:
                for sequence in product(range(4), repeat=k):
                    plans.append({"suite": "action_coverage", "actions": reference[:depth-k]+list(sequence)})
        state["safety_plan"] = plans[:int(ctx.budget*float(cfg["safety_fraction"]))]
        _commit(ctx, state)
    while state["phase"] == "boundary_safety" and state["safety_index"] < len(state["safety_plan"]) and ctx.remaining:
        plan = state["safety_plan"][state["safety_index"]]
        record = _execute(ctx, state, state["input"], "sbf_boundary_policy_suffix",
                          intervention={"action_prefix": plan["actions"]})
        prefix = len(plan["actions"])
        ended_in_prefix = len(trace_field(record, "actions", [])) <= prefix and record.get("terminated")
        result = {"suite": plan["suite"], "episode_id": record["episode_id"], "prefix_steps": prefix,
                  "verdict": "inconclusive_setup_ended" if ended_in_prefix else "fail" if functional_failure(record) else "pass"}
        ctx.decision({"claim": "safety_after_observed_boundary_setup", "unit": "prefix_policy_suffix",
                      "native_alarm": None if ended_in_prefix else functional_failure(record),
                      "truth": None, **result})
        state["safety_results"].append(result)
        state["safety_index"] += 1
        _commit(ctx, state)
    if state["phase"] == "boundary_safety":
        state["phase"] = "genetic_fuzz"
        state["population"] = [state["reference"]]
        state["covered"] = state["reference"]["cells"].copy()
        _commit(ctx, state)
    fuzz_limit = min(int(cfg["fuzz_generations"]), int(ctx.budget*float(cfg["fuzz_fraction"])) // int(cfg["fuzz_population"])) * int(cfg["fuzz_population"])
    while state["phase"] == "genetic_fuzz" and state["fuzz_executions"] < fuzz_limit and ctx.remaining > 2:
        if state["generation"] >= int(cfg["fuzz_generations"]):
            break
        fitness_weights = np.maximum(np.asarray(state["fitness"], float), 0)
        probabilities = fitness_weights/fitness_weights.sum() if fitness_weights.sum() else np.ones(len(fitness_weights))/len(fitness_weights)
        parent = state["population"][int(ctx.rng.choice(len(state["population"]), p=probabilities))]
        if len(state["population"]) > 1 and ctx.rng.random() < float(cfg["crossover_probability"]):
            other = state["population"][int(ctx.rng.choice(len(state["population"]), p=probabilities))]
            limit = min(len(parent["actions"]), len(other["actions"]))
            if limit > 1:
                pivot = int(ctx.rng.integers(1, limit))
                actions = (parent["actions"][:pivot]+other["actions"][pivot:])[:horizon]
            else:
                actions = _mutate_action_trace(parent["actions"], ctx.rng, cfg, horizon)
        else:
            actions = _mutate_action_trace(parent["actions"], ctx.rng, cfg, horizon)
        record = _execute(ctx, state, state["input"], "sbf_tester_controlled_fuzz",
                          intervention={"action_prefix": actions, "native_window_steps": len(actions)})
        row = _sbf_trace(record, state["input"], actions)
        state["generation_rows"].append(row)
        state["fuzz_executions"] += 1
        if len(state["generation_rows"]) >= int(cfg["fuzz_population"]):
            candidates = state["generation_rows"]
            covered = set(state["covered"])
            coverage = np.asarray([len(set(r["cells"])-covered) for r in candidates], float)
            positive = np.asarray([r["positive_reward"] for r in candidates], float)
            negative = np.asarray([r["negative_reward"] for r in candidates], float)
            fitness = (2*coverage/max(1., coverage.max()) + 1.5*positive/max(1.,positive.max())
                       + 1-negative/max(1.,negative.max()))
            best = int(np.argmax(fitness))
            state["fittest"].append(candidates[best])
            state["population"] = candidates.copy()
            state["fitness"] = fitness.tolist()
            state["covered"] = sorted(covered | {cell for row in state["generation_rows"] for cell in row["cells"]})
            state["generation_rows"] = []
            state["generation"] += 1
        _commit(ctx, state)
    if state["phase"] == "genetic_fuzz":
        state["phase"] = "performance_comparison"
        rows = state["fittest"]
        plans = []
        # The source's fittest executed action trace is the performance reference,
        # not another RL policy. Depth zero implements Algorithm 2; nonzero
        # depths implement Algorithm 3 through exact episode-prefix replay.
        for row in rows:
            depths = [0]+list(range(int(cfg["performance_prefix_step"]), len(row["actions"]), int(cfg["performance_prefix_step"])))
            for depth in depths:
                plans.append({"actions": row["actions"][:depth], "full_actions": row["actions"],
                              "source_episode_id": row["episode_id"]})
        state["performance_plan"] = plans
        _commit(ctx, state)
    while state["performance_index"] < len(state["performance_plan"]) and ctx.remaining >= (1 if state["performance_pending"] else 2):
        plan = state["performance_plan"][state["performance_index"]]
        if state["performance_pending"] is None:
            seed = int(ctx.rng.integers(2**31-1))
            record = _execute(ctx, state, state["input"], "sbf_reference_performance",
                              intervention={"action_prefix": plan["full_actions"], "native_window_steps": len(plan["full_actions"])}, policy_seed=seed)
            state["performance_pending"] = {"episode_id": record["episode_id"], "return": value_return(record), "seed": seed}
            _commit(ctx, state)
        pending = state["performance_pending"]
        record = _execute(ctx, state, state["input"], "sbf_subject_performance",
                          intervention={"action_prefix": plan["actions"]}, policy_seed=pending["seed"])
        result = {"prefix_steps": len(plan["actions"]), "return_difference": value_return(record)-pending["return"],
                  "evidence_episode_ids": [pending["episode_id"], record["episode_id"]]}
        state["performance_results"].append(result)
        ctx.decision({"claim": "return_comparison_with_executed_fittest_fuzz_trace", "unit": "matched_prefix_pair",
                      "native_alarm": None, "truth": None, **result})
        state["performance_pending"] = None
        state["performance_index"] += 1
        _commit(ctx, state)
    return _finish(ctx, state, reason="native_reference_boundary_fuzz_performance_schedule_complete",
                   variant="physical_replay_DFS_macroactions_boundary_genetic_fuzz",
                   reference_found=True, reference_episode_id=state["reference"]["episode_id"],
                   safety_tests=len(state["safety_results"]), fuzz_executions=state["fuzz_executions"],
                   performance_pairs=len(state["performance_results"]), macro_action_steps=macro,
                   no_inevitable_unsafety_claim=True)


def run_pifuzz(ctx, supplied=None):
    """Basic relaxation oracle with explicitly certified reset-pair assets.

    LunarLander reset force magnitude alone is not a relaxation theorem.  A
    native run therefore requires a domain contract; absent that contract the
    source algorithm's scientific precondition is recorded before execution.
    This executable path supports reuse of an already generated certified pool.
    """
    name = "pi-Fuzz"
    cfg, state = _cfg(ctx, name), _state(ctx, supplied, name)
    if "summary" in state:
        return state["summary"]
    path = cfg.get("relaxation_contract_path")
    if not path or not Path(path).is_file():
        return _pending(ctx, state,
            "No verified LunarLander state-relaxation relation is supplied. Smaller initial force, higher altitude, or a saved eight-vector does not prove the source's harder/easier failure-probability relation.",
            "scientific_precondition_unmet", source="pi-Fuzz, ISSTA 2022 §§5–7; Basic oracle",
            required_artifact="A domain-specific relaxation proof and an identified legitimate-state pool or certified reset pairs")
    contract = json.loads(Path(path).read_text())
    if contract.get("kind") != "certified_reset_pairs" or not contract.get("proof_reference"):
        raise ValueError("pi-Fuzz requires an explicit proved reset-pair relaxation contract")
    pairs = contract.get("pairs", [])
    if not pairs or any(not p.get("certificate_id") for p in pairs):
        raise ValueError("Every pi-Fuzz pair requires a proof/certificate identity")
    domain = _domain(cfg)
    for pair in pairs:
        domain.validate(pair["harder"])
        domain.validate(pair["easier"])
    contract_id = digest(contract)
    if state.get("contract_id", contract_id) != contract_id:
        raise ValueError("pi-Fuzz relaxation contract changed across recovery")
    state.setdefault("contract_id", contract_id)
    state.setdefault("pair_index", 0)
    state.setdefault("pending", None)
    state.setdefault("alarms", 0)
    while state["pair_index"] < len(pairs) and ctx.remaining >= (1 if state["pending"] else 2):
        pair = pairs[state["pair_index"]]
        if state["pending"] is None:
            seed = int(ctx.rng.integers(2**31-1))
            record = _execute(ctx, state, pair["harder"], "relaxation_harder_source", policy_seed=seed)
            state["pending"] = {"source": summarize(record, pair["harder"]), "seed": seed}
            _commit(ctx, state)
        pending = state["pending"]
        record = _execute(ctx, state, pair["easier"], "relaxation_easier_followup", policy_seed=pending["seed"])
        source_failure = pending["source"]["functional_failure"]
        followup_failure = functional_failure(record)
        # Correct source orientation: harder succeeds, easier fails.  A failed
        # harder state with a successful easier state is NOT a bug certificate.
        alarm = not source_failure and followup_failure
        state["alarms"] += int(alarm)
        ctx.decision({"claim": "avoidable_failure_on_certified_relaxation", "unit": "certified_metamorphic_pair",
                      "native_alarm": alarm, "truth": None,
                      "truth_reason": "Certificate premise and exact physical trace require independent validation",
                      "proof_reference": contract["proof_reference"], "certificate_id": pair["certificate_id"],
                      "evidence_episode_ids": [pending["source"]["episode_id"], record["episode_id"]]})
        state["pending"] = None
        state["pair_index"] += 1
        _commit(ctx, state)
    return _finish(ctx, state, reason="certified_pool_or_physical_budget_exhausted",
                   variant="Basic_oracle_reusing_certified_reset_pair_pool",
                   pairs=state["pair_index"], alarms=state["alarms"],
                   pool_origin=contract.get("pool_origin"),
                   limitation="This route reuses a certified domain pool; it does not claim a new automatic LunarLander relaxation derivation")


def run_fs(ctx, supplied=None):
    name = "FS"
    cfg, state = _cfg(ctx, name), _state(ctx, supplied, name)
    if "summary" in state:
        return state["summary"]
    if not cfg.get("run_study_muzero_properties", True):
        return _pending(ctx, state,
            "Formal Specification and Testing for RL specifies backup-diagram learners; the supplied study has no proved MuZero-to-BDL learner mapping.",
            "scientific_precondition_unmet")
    domain = _domain(cfg)
    state.setdefault("cases", [])
    state.setdefault("property_violations", 0)
    state.setdefault("native_status", "scientific_precondition_unmet")
    while len(state["cases"]) < int(cfg["property_cases"]) and ctx.remaining:
        case = domain.sample(ctx.rng)
        record = _execute(ctx, state, case, "study_MuZero_search_property",
                          intervention={"native_window_steps": 1})
        features = record.get("policy_features", {})
        audits = features.get("backup_audit", [])
        visits = features.get("visit_counts", [])
        if not audits or not visits or audits[0] is None:
            return _pending(ctx, state, "Actual MCTS backup instrumentation is unavailable", "missing_instrumentation")
        audit = audits[0]
        observed = {"node_visit_increment": audit.get("visit_increment_errors") == 0,
                    "effective_backup_algebra": float(audit.get("max_effective_backup_residual", math.inf)) <= 1e-6,
                    "declared_clean_discount_backup": float(audit.get("max_declared_clean_backup_residual", math.inf)) <= 1e-6,
                    "root_visit_mass": sum(int(v) for v in visits[0]) == int(ctx.subject.config.num_simulations)}
        # These checks read actual computations. They never inspect the declared
        # injected fault recipe to manufacture a positive decision.
        alarm = not all(observed.values())
        row = {"episode_id": record["episode_id"], "properties": observed,
               "backup_audit": audit, "native_alarm": alarm}
        state["cases"].append(row)
        state["property_violations"] += int(alarm)
        ctx.decision({"claim": "study_added_MuZero_search_algebra_contract", "unit": "observed_component_property_case",
                      "native_alarm": alarm, "truth": None,
                      "truth_reason": "Direct white-box contract check; behavioural truth is independently assessed",
                      "native_FS_claim": False, "evidence_episode_ids": [record["episode_id"]],
                      "properties": observed})
        _commit(ctx, state)
    result = {"framework": name, "status": "scientific_precondition_unmet", "complete": False,
              "reason": "The native FS backup-diagram specification has no established MuZero learner correspondence; the executed white-box checks are explicit study additions",
              "native_pipeline_status": "not_claimed", "study_property_status": "complete",
              "physical_executions": state["executions"], "property_cases": len(state["cases"]),
              "study_property_violations": state["property_violations"],
              "variant": "study_added_single_player_MCTS_backup_contract"}
    state["summary"] = result
    _commit(ctx, state)
    return result


RUNNERS = {"QD-Testing": run_qd, "MDPFuzz": run_mdpfuzz, "CureFuzz": run_curefuzz,
           "GMBT": run_gmbt, "MDPMorph": run_mdpmorph, "NR-RL": run_nrrl,
           "Indago": run_indago, "STARLA": run_starla, "DLBT": run_dlbt,
           "SBF": run_sbf, "pi-Fuzz": run_pifuzz, "FS": run_fs}


def run_search(framework, ctx, state=None):
    if framework not in RUNNERS:
        raise ValueError(f"No declared inference/property tester named {framework!r}")
    if getattr(ctx, "framework", framework) != framework:
        raise ValueError("Context framework differs from requested runner")
    return RUNNERS[framework](ctx, state)
