"""Genuine RLMutation and μPRL training populations and native finalization.

The first block prepares one matched original/mutant block and representative
evaluations. Population finalization cannot silently launch missing first-order
blocks. Higher-order training is a separate, declared source-dependent stage.
"""
from __future__ import annotations
from copy import deepcopy
from itertools import combinations, product
import numpy as np
from ._learning_stats import (seed_for, stable_id, rlmutation_source_test,
                              muprl_pair_test, muprl_population)
from ._learning_common import (base_training_request, block_of, prepare_asset,
                               deterministic_starts, actual_training_starts, evaluate_suite,
                               evidence_ids, task_failures, native_decision, checkpoint_note)


OPERATOR_ELIGIBILITY = {
    "RLMutation": {
        "M": "supported: replay next-observation and reward association; reward field has no dynamics-loss consumer",
        "Ra": "supported: paired replay next-observation/reward replacement; active next-observation target",
        "R": "supported: repeat previous observed outcome in model-learning transitions",
        "MSU": "supported: stale state input in actual collected model-learning transitions",
        "ILF": "supported_operator_adaptation: MSE to L1 at learned dynamics, not a nonexistent policy network",
        "PAC": "supported_operator_adaptation: ReLU to Tanh at learned dynamics, not a nonexistent policy network",
        "POC": "supported_operator_adaptation: Adam to SGD at learned dynamics, preserving learning rate",
        "RN": "operator_ineligible: saved transition reward is unused by the supervised dynamics loss; injecting planner objective noise is a different operator",
        "NDF": "operator_ineligible: identified CEM objective has no discount-factor parameter",
        "MTS": "operator_ineligible: Pendulum has no task-terminal transition and dynamics loss has no Bellman terminal mask",
        "NR": "operator_ineligible: no reversed return/advantage accumulation exists in supervised delta training",
    },
    "μPRL": {
        "NEI": "supported: reduce genuine online dynamics-learning iterations using a matched prefix",
        "SLS": "supported_operator_adaptation: change real initial random-data/learning-start boundary at fixed total environment episodes",
        "SDF": "operator_ineligible: no discount factor in the identified learner or CEM objective",
        "SNR": "operator_ineligible: no on-policy advantage rollout-length target",
        "SEC": "operator_ineligible: no entropy-regularized policy objective",
        "SNU": "operator_ineligible: no target network update frequency",
        "SPV": "operator_ineligible: no Polyak target averaging",
        "SMR": "operator_ineligible: no epsilon-greedy minimum exploration schedule in the source program",
        "SPR,SRS,NRS,MNA,MNO,SBS,SER": "proposed_only_in_source: outside its implemented-eight native replication profile",
    },
}


def rlmutation_configurations(probabilities=(0.5, 1.0)):
    rows = []
    for operator in ("M", "Ra", "R"):
        for probability in probabilities:
            if not 0 < float(probability) <= 1:
                raise ValueError("Transition mutation probability must be in (0,1]")
            rows.append({"id": f"{operator}_p{float(probability):g}", "operator": operator,
                         "operators": [{"operator": operator, "site": "replay_transition",
                                        "probability": float(probability)}], "updates": {}})
    rows.extend([
        {"id": "MSU", "operator": "MSU", "operators": [{"operator": "MSU", "site": "state_input", "probability": 1.0}], "updates": {}},
        {"id": "ILF_l1", "operator": "ILF", "operators": [{"operator": "ILF", "site": "dynamics_loss", "value": "l1"}], "updates": {"loss": "l1"}},
        {"id": "PAC_tanh", "operator": "PAC", "operators": [{"operator": "PAC", "site": "dynamics_activation", "value": "tanh"}], "updates": {"activation": "tanh"}},
        {"id": "POC_sgd", "operator": "POC", "operators": [{"operator": "POC", "site": "dynamics_optimizer", "value": "sgd"}], "updates": {"optimizer": "sgd"}},
    ])
    return rows


def muprl_configurations(online_episodes=20, warmup_episodes=5, count=5, seed=84001):
    """Presample effective configurations before observing any mutation outcome."""
    rng = np.random.default_rng(seed)
    total = int(online_episodes) + int(warmup_episodes)
    # Source uses percentages of a step budget. This adapter freezes decisions
    # at reproducible episode boundaries and records the effective values.
    nei_candidates = sorted(set(max(1, int(round(online_episodes * f / 100)))
                                for f in range(10, 100, 5)) - {int(online_episodes)})
    sls_candidates = sorted(set(int(round(total * f / 100))
                                for f in (0.5, 1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50)) - {int(warmup_episodes)})
    if len(nei_candidates) < count or len(sls_candidates) < count:
        raise ValueError("Native population profile cannot supply requested distinct effective operator configurations")
    rows = []
    for value in sorted(map(int, rng.choice(nei_candidates, count, replace=False))):
        rows.append({"id": f"NEI_online_{value}", "operator": "NEI", "value": value,
                     "distance_from_original": abs(value - online_episodes),
                     "operators": [{"operator": "NEI", "site": "online_training_episodes", "value": value}],
                     "updates": {"episodes": value}, "exact_prefix_eligible": True})
    for value in sorted(map(int, rng.choice(sls_candidates, count, replace=False))):
        rows.append({"id": f"SLS_warmup_{value}", "operator": "SLS", "value": value,
                     "distance_from_original": abs(value - warmup_episodes),
                     "operators": [{"operator": "SLS", "site": "learning_start_episode", "value": value}],
                     "updates": {"warmup_episodes": value, "episodes": total - value},
                     "exact_prefix_eligible": False, "fixed_total_environment_episodes": total})
    return rows


def request_for_configuration(ctx, configuration, block):
    request = base_training_request(ctx, block=block, operators=configuration["operators"])
    request.update(deepcopy(configuration.get("updates", {})))
    return request


def _request_of(asset):
    return asset.get("request") or asset.get("manifest", {}).get("request") or {}


def _present_asset(ctx, request):
    for asset in getattr(ctx, "training_assets", []):
        present = _request_of(asset)
        if all(present.get(key) == value for key, value in request.items()):
            return asset
    return None


def _population_assets(ctx, configurations, required):
    requests, missing = {}, []
    for block in range(1, required + 1):
        original = base_training_request(ctx, block=block)
        requests[(block, "original")] = original
        if _present_asset(ctx, original) is None:
            missing.append({"block": block, "configuration": "original", "request_id": stable_id(original, "training_request")})
        for configuration in configurations:
            request = request_for_configuration(ctx, configuration, block)
            requests[(block, configuration["id"])] = request
            if _present_asset(ctx, request) is None:
                missing.append({"block": block, "configuration": configuration["id"], "request_id": stable_id(request, "training_request")})
    if missing:
        return None, missing
    # Every request was checked against committed assets above. These calls may
    # restore compatible saved weights but cannot launch a missing first-order
    # training block under this branch.
    assets = {key: prepare_asset(ctx, request) for key, request in requests.items()}
    return assets, []


def _population_records(ctx, kind, current=None, population_id=None):
    records = []
    candidates = getattr(ctx, "population_records", None) or getattr(ctx, "prior_native_results", [])
    for item in candidates:
        if isinstance(item, dict) and "result" in item and isinstance(item["result"], dict):
            item = item["result"]
        if isinstance(item, dict) and "summary" in item and isinstance(item["summary"], dict):
            item = item["summary"]
        if isinstance(item, dict) and "block_evidence" in item:
            item = item["block_evidence"]
        if isinstance(item, dict) and item.get("kind") == kind and (population_id is None or item.get("population_verdict_id") == population_id):
            records.append(item)
    if current is not None:
        records.append(current)
    by_block = {}
    for row in records:
        block = int(row["training_block"])
        if block in by_block and stable_id(by_block[block]) != stable_id(row):
            raise ValueError(f"Conflicting committed {kind} block {block}; do not silently merge")
        by_block[block] = row
    return by_block


def _native_suite(ctx, subject, starts, key, env=None, role="native_population_evaluation"):
    rows = []
    for i, start in enumerate(starts):
        row = ctx.execute(deepcopy(start), subject=subject, key=f"{key}/{i:05d}",
                          env_options=deepcopy(env or {}), role=role,
                          budget_scope="native_population_evaluation",
                          metadata={"common_endpoint_eligible": False, "native_population_phase": True})
        rows.append(row)
        ctx.heartbeat(native_population_executions=i + 1, current_suite_size=len(starts))
    return rows


def _paired_signflip(original, mutant):
    difference = np.asarray(original, float) - np.asarray(mutant, float)
    if len(difference) < 2:
        return None
    if len(difference) <= 20:
        signs = np.asarray(list(product((-1, 1), repeat=len(difference))))
        return float(np.mean(np.abs(signs @ difference) >= abs(difference.sum()) - 1e-12))
    return None


def _source_population_test(original, mutant, cfg):
    result = rlmutation_source_test(original, mutant, float(cfg["alpha"]),
                                    float(cfg["effect_threshold"]), float(cfg["minimum_source_power"]))
    result["paired_exact_signflip_p_value"] = _paired_signflip(original, mutant)
    result["native_GLM_independent_groups_assumption"] = "source_convention; matched training seeds create dependence, paired diagnostic also reported"
    return result


def _rl_population_id(ctx, cfg):
    request = base_training_request(ctx, block=1)
    for key in ("seed", "training_seed", "training_block", "training_stream_id", "dataset_split_id"):
        request.pop(key, None)
    return stable_id({"learner": request, "config": cfg}, "rlmutation_population")


def run_rlmutation_native(ctx, cfg):
    configurations = rlmutation_configurations(cfg["probabilities"])
    required = int(cfg["training_blocks"])
    population_id = _rl_population_id(ctx, cfg)
    ctx.note({"kind": "operator_eligibility", "framework": "RLMutation", "operators": OPERATOR_ELIGIBILITY["RLMutation"]})
    current = None
    if not getattr(ctx, "native_finalize", False):
        block = block_of(ctx)
        if not 1 <= block <= required:
            raise ValueError("RLMutation training block outside declared population")
        original = prepare_asset(ctx, base_training_request(ctx))
        starts = deterministic_starts(seed_for(population_id, block, "baseline_evaluation"), cfg["evaluation_episodes"])
        original_rows = evaluate_suite(ctx, original["subject"], starts, f"rlmutation/block_{block}/original")
        original_mean = float(np.mean([r["return"] for r in original_rows]))
        mutants = []
        for configuration in configurations:
            mutant = prepare_asset(ctx, request_for_configuration(ctx, configuration, block))
            rows = evaluate_suite(ctx, mutant["subject"], starts, f"rlmutation/block_{block}/{configuration['id']}")
            mutants.append({"configuration": configuration["id"], "operator": configuration["operator"],
                            "training_instance_id": mutant["training_instance_id"],
                            "original_mutant_pair_id": stable_id([original["training_instance_id"], mutant["training_instance_id"]], "pair"),
                            "mean_return": float(np.mean([r["return"] for r in rows])),
                            "episode_ids": evidence_ids(rows), "returns": [float(r["return"]) for r in rows]})
            ctx.heartbeat(mutant_configuration=configuration["id"], native_training_block=block)
        current = {"kind": "rlmutation_block", "population_verdict_id": population_id, "training_block": block,
                   "original_training_id": original["training_instance_id"], "training_seed": base_training_request(ctx)["training_seed"],
                   "original_mean_return": original_mean, "original_returns": [float(r["return"]) for r in original_rows],
                   "original_episode_ids": evidence_ids(original_rows), "starts": starts, "mutants": mutants}
        ctx.note(current)
        checkpoint_note(ctx, {"population_id": population_id, "block_evidence": current})
    records = _population_records(ctx, "rlmutation_block", current, population_id)
    if len(records) < required or not getattr(ctx, "native_finalize", False):
        decision = native_decision(ctx, "trained_mutant_population_killing", "independent_training_population",
                                  "pending_population" if len(records) < required else "pending_native_finalization",
                                  population_verdict_id=population_id, native_alarm=None,
                                  independent_blocks_observed=len(records), independent_blocks_required=required,
                                  first_order_configurations=[c["id"] for c in configurations],
                                  representative_mechanics="actual matched training and held-out baseline evaluation",
                                  source_boundary_population_required=True)
        return {"framework": "RLMutation", "status": decision["verdict"], "native_decisions": [decision],
                "block_evidence": current, "population_verdict_id": population_id}
    assets, missing = _population_assets(ctx, configurations, required)
    if missing:
        return {"framework": "RLMutation", "status": "artifact_blocked", "missing_training_assets": missing,
                "population_verdict_id": population_id}
    return _finalize_rlmutation(ctx, cfg, configurations, assets, records, population_id)


def _finalize_rlmutation(ctx, cfg, configurations, assets, records, population_id):
    required = int(cfg["training_blocks"])
    # Cache all per-agent/environment native evaluation means in the tester
    # checkpoint, not by pretending a cached trace is a fresh rollout.
    saved = ctx.load_state() or {}
    if saved.get("population_id") not in (None, population_id):
        raise ValueError("RLMutation finalization identity mismatch")
    score_cache = saved.get("score_cache", {})
    source_original_means = [records[b]["original_mean_return"] for b in range(1, required + 1)]
    env_names = list(cfg["boundary_parameters"])
    if len(env_names) != 2 or any(k not in {"m", "l", "g", "dt"} for k in env_names):
        raise ValueError("Native boundary/refinement profile requires two explicit Pendulum parameters")
    defaults = {"m": 1.0, "l": 1.0, "g": 10.0, "dt": 0.05}
    origin = np.array([defaults[k] for k in env_names], float)
    boundary_evidence = []

    def scores(configuration, values):
        env = dict(zip(env_names, map(float, values)))
        key = stable_id([configuration, env], "native_scores")
        if key in score_cache:
            return score_cache[key]["scores"]
        if np.array_equal(np.asarray(values), origin):
            if configuration == "original":
                values_by_block = source_original_means
            else:
                values_by_block = [next(m["mean_return"] for m in records[b]["mutants"]
                                       if m["configuration"] == configuration) for b in range(1, required + 1)]
            score_cache[key] = {"scores": values_by_block, "provenance": "reused_committed_block_evaluations", "episode_ids": []}
            return values_by_block
        result, evidence = [], []
        for b in range(1, required + 1):
            rows = _native_suite(ctx, assets[(b, configuration)]["subject"], records[b]["starts"],
                                 f"rlmutation/population/{key}/block_{b}", env)
            result.append(float(np.mean([r["return"] for r in rows])))
            evidence.extend(evidence_ids(rows))
        score_cache[key] = {"scores": result, "episode_ids": evidence, "provenance": "fresh_native_population_execution"}
        checkpoint_note(ctx, {"population_id": population_id, "score_cache": score_cache})
        return result

    def is_different(values):
        test = _source_population_test(source_original_means, scores("original", values), cfg)
        boundary_evidence.append({"values": list(map(float, values)), "source_test": test})
        return test["native_killed"]

    def find_boundary(candidate):
        candidate = np.asarray(candidate, float)
        different = is_different(candidate)
        if different is None:
            return None
        if not different:
            return candidate
        accepted, rejected = origin.copy(), candidate.copy()
        scale = np.maximum(np.abs(candidate - origin), 1e-12)
        for _ in range(32):
            if float(np.max(abs(rejected - accepted) / scale)) <= cfg["boundary_precision"]:
                return accepted
            midpoint = (accepted + rejected) / 2
            different = is_different(midpoint)
            if different is None:
                return None
            if different:
                rejected = midpoint
            else:
                accepted = midpoint
        return None

    boundaries, unresolved = [origin.tolist()], []
    for axis, name in enumerate(env_names):
        for endpoint in cfg["boundary_parameters"][name]:
            if float(endpoint) == origin[axis]:
                continue
            candidate = origin.copy(); candidate[axis] = float(endpoint)
            boundary = find_boundary(candidate)
            if boundary is None:
                unresolved.append(candidate.tolist())
            else:
                boundaries.append(boundary.tolist())
    # Source refinement adds between-axis midpoint environments at each depth.
    for _ in range(int(cfg["boundary_depth"])):
        ring = [v for v in boundaries if not np.array_equal(v, origin)]
        ring.sort(key=lambda v: np.arctan2(v[1] - origin[1], v[0] - origin[0]))
        additions = []
        for i in range(len(ring)):
            candidate = (np.asarray(ring[i]) + ring[(i + 1) % len(ring)]) / 2
            if np.array_equal(candidate, origin):
                continue
            boundary = find_boundary(candidate)
            if boundary is None:
                unresolved.append(candidate.tolist())
            else:
                additions.append(boundary.tolist())
        boundaries.extend(additions)
    unique = {stable_id(v): v for v in boundaries}
    boundaries = list(unique.values())
    native_tests, killed_sets = {}, {}
    for configuration in configurations:
        tests = []
        killed = set()
        for index, env in enumerate(boundaries):
            result = _source_population_test(scores("original", env), scores(configuration["id"], env), cfg)
            tests.append({"environment_index": index, "environment": dict(zip(env_names, env)), **result})
            if result.get("native_killed"):
                killed.add(index)
        native_tests[configuration["id"]] = tests
        killed_sets[configuration["id"]] = killed
    nontrivial = [c for c in configurations if 0 < len(killed_sets[c["id"]]) < len(boundaries)
                  and all(t.get("native_killed") is not None for t in native_tests[c["id"]])]
    hom_results = []
    pending_homs = []
    combinations_to_run = [(a, b) for a, b in combinations(nontrivial, 2) if a["operator"] != b["operator"]]
    if cfg.get("include_higher_order"):
        limit = int(cfg["max_higher_order_combinations"])
        for combination_index, (a, b) in enumerate(combinations_to_run):
            if combination_index >= limit:
                pending_homs.append([a["id"], b["id"]]); continue
            hom_id = f"HOM_{a['id']}__{b['id']}"
            hom_assets = {}
            updates = {**a["updates"], **b["updates"]}
            configuration = {"id": hom_id, "operators": a["operators"] + b["operators"], "updates": updates}
            # These new jobs are source-required HOMs selected by first-order
            # evidence, not hidden repeats of first-order training.
            for block in range(1, required + 1):
                hom_assets[block] = prepare_asset(ctx, request_for_configuration(ctx, configuration, block))
                assets[(block, hom_id)] = hom_assets[block]
            hom_tests, killed = [], set()
            for index, env in enumerate(boundaries):
                # Baseline HOM evaluations do not exist in first-order records.
                means = []
                for block in range(1, required + 1):
                    rows = _native_suite(ctx, hom_assets[block]["subject"], records[block]["starts"],
                                         f"rlmutation/{hom_id}/env_{index}/block_{block}", dict(zip(env_names, env)))
                    means.append(float(np.mean([r["return"] for r in rows])))
                result = _source_population_test(scores("original", env), means, cfg)
                hom_tests.append(result)
                if result.get("native_killed"):
                    killed.add(index)
            parents_union = killed_sets[a["id"]] | killed_sets[b["id"]]
            parents_intersection = killed_sets[a["id"]] & killed_sets[b["id"]]
            all_known = all(t.get("native_killed") is not None for t in hom_tests)
            hom_results.append({"id": hom_id, "parents": [a["id"], b["id"]], "tests": hom_tests,
                                "killing_environment_indices": sorted(killed),
                                "coupled": bool(killed & parents_union) if all_known else None,
                                "source_subsuming_cardinality": bool(len(killed) < len(parents_union)) if all_known else None,
                                "strongly_subsuming": bool(killed < parents_intersection) if all_known else None,
                                "property_decisions_complete": all_known,
                                "training_instance_ids": [hom_assets[k]["training_instance_id"] for k in sorted(hom_assets)]})
    unidentified = any(t.get("native_killed") is None for tests in native_tests.values() for t in tests)
    final_status = ("pending_higher_order_budget" if pending_homs else
                    ("inconclusive_boundaries" if unresolved else
                     ("inconclusive_native_statistics" if unidentified else "complete")))
    decision = native_decision(ctx, "first_and_higher_order_trained_mutant_killing",
                              "independent_training_population", final_status,
                              evidence=[e for value in score_cache.values() for e in value["episode_ids"]],
                              population_verdict_id=population_id, native_alarm=None,
                              training_blocks=required, boundary_environments=[dict(zip(env_names, p)) for p in boundaries],
                              boundary_search_evidence=boundary_evidence, unresolved_boundary_candidates=unresolved,
                              first_order_tests=native_tests,
                              HOM_selection_rule="source_Algorithm1_IsDifferent_Eq2_GLM_and_effect; source_power_filter_reported_separately",
                              nontrivial_first_order_configurations=[c["id"] for c in nontrivial],
                              higher_order_results=hom_results, pending_higher_order_configurations=pending_homs,
                              higher_order_enabled=bool(cfg.get("include_higher_order")),
                              source_power_discrepancy="Author passes Cohen d as ANOVA f; original convention and corrected d/2 diagnostic both retained",
                              performance_ratio_ineligible_for_negative_returns=True)
    return {"framework": "RLMutation", "status": final_status, "native_decisions": [decision],
            "population_verdict_id": population_id}


def _matching_training_prefix(original, mutant):
    left, right = actual_training_starts(original), actual_training_starts(mutant)
    keys = ("theta", "omega", "env_seed")
    match = len(right) <= len(left) and all(all(a.get(k) == b.get(k) for k in keys)
                                          for a, b in zip(left, right))
    return match, len(left), len(right)


def run_muprl_native(ctx, cfg):
    baseline = base_training_request(ctx)
    configurations = muprl_configurations(baseline["episodes"], baseline["warmup_episodes"],
                                         int(cfg["configurations_per_operator"]), int(cfg["configuration_seed"]))
    required = int(cfg["training_blocks"])
    common = deepcopy(baseline)
    for key in ("seed", "training_seed", "training_block", "training_stream_id", "dataset_split_id"):
        common.pop(key, None)
    population_id = stable_id({"learner": common, "config": cfg, "configurations": configurations}, "muprl_population")
    ctx.note({"kind": "operator_eligibility", "framework": "μPRL", "operators": OPERATOR_ELIGIBILITY["μPRL"],
              "presampled_configurations": configurations})
    current = None
    if not getattr(ctx, "native_finalize", False):
        block = block_of(ctx)
        if not 1 <= block <= required:
            raise ValueError("μPRL training block outside declared population")
        original = prepare_asset(ctx, baseline)
        starts = actual_training_starts(original)
        # Native killability explicitly replays the actual original training
        # starts; held-out random rollouts cannot replace this dependency.
        original_rows = evaluate_suite(ctx, original["subject"], starts, f"muprl/block_{block}/original_training_replay",
                                       role="native_training_start_replay")
        original_failures = task_failures(original_rows)
        mutants = []
        for configuration in configurations:
            mutant = prepare_asset(ctx, request_for_configuration(ctx, configuration, block))
            matched, original_n, mutant_n = _matching_training_prefix(original, mutant)
            if not matched:
                raise ValueError("μPRL original/mutant training reset sequences are not actually matched prefixes")
            rows = evaluate_suite(ctx, mutant["subject"], starts, f"muprl/block_{block}/{configuration['id']}/training_replay",
                                  role="native_training_start_replay")
            failures = task_failures(rows)
            result = muprl_pair_test(original_failures, failures, cfg["alpha"])
            mutants.append({"configuration": configuration["id"], "operator": configuration["operator"],
                            "training_instance_id": mutant["training_instance_id"],
                            "original_mutant_pair_id": stable_id([original["training_instance_id"], mutant["training_instance_id"]], "pair"),
                            "pair_result": result, "failures": failures, "episode_ids": evidence_ids(rows),
                            "training_prefix_verified": True, "training_episode_counts": [original_n, mutant_n]})
            ctx.heartbeat(native_training_block=block, mutant_configuration=configuration["id"])
        current = {"kind": "muprl_block", "population_verdict_id": population_id, "training_block": block,
                   "original_training_id": original["training_instance_id"], "training_seed": baseline["training_seed"],
                   "starts": starts, "original_failures": original_failures,
                   "original_episode_ids": evidence_ids(original_rows), "mutants": mutants}
        ctx.note(current)
        checkpoint_note(ctx, {"population_id": population_id, "block_evidence": current})
    records = _population_records(ctx, "muprl_block", current, population_id)
    if len(records) < required or not getattr(ctx, "native_finalize", False):
        decision = native_decision(ctx, "mutation_killability_triviality_and_generator_adequacy",
                                  "matched_independent_training_population", "pending_population" if len(records) < required
                                  else "pending_native_finalization", population_verdict_id=population_id,
                                  native_alarm=None, independent_blocks_observed=len(records),
                                  independent_blocks_required=required,
                                  presampled_configurations=configurations,
                                  representative_mechanics="genuine matched learning, exact-training-start replay and source Fisher pair tests")
        return {"framework": "μPRL", "status": decision["verdict"], "native_decisions": [decision],
                "block_evidence": current, "population_verdict_id": population_id}
    assets, missing = _population_assets(ctx, configurations, required)
    if missing:
        return {"framework": "μPRL", "status": "artifact_blocked", "missing_training_assets": missing,
                "population_verdict_id": population_id}
    return _finalize_muprl(ctx, cfg, configurations, assets, records, population_id)


def _start_features(starts):
    return np.asarray([[np.cos(s["theta"]), np.sin(s["theta"]), float(s["omega"]) / 8] for s in starts], dtype=np.float32)


def fit_failure_predictor(starts, failures, seed, hidden=32, epochs=100, learning_rate=0.0003, heartbeat=None):
    """Real neural failure predictor fitted only on native training-start replay."""
    import torch
    x = _start_features(starts)
    y = np.asarray(failures, dtype=np.float32)
    if len(x) != len(y) or not len(y):
        raise ValueError("Failure predictor inputs and labels must be nonempty and aligned")
    if len(np.unique(y)) < 2:
        return {"status": "inconclusive_one_class_training_data", "class_counts": {"0": int((y == 0).sum()), "1": int((y == 1).sum())}}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        model = torch.nn.Sequential(torch.nn.Linear(3, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 1))
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        xt, yt = torch.from_numpy(x), torch.from_numpy(y[:, None])
        generator = torch.Generator().manual_seed(int(seed))
        for epoch in range(int(epochs)):
            order = torch.randperm(len(x), generator=generator)
            for batch in order.split(32):
                loss = torch.nn.functional.binary_cross_entropy_with_logits(model(xt[batch]), yt[batch])
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            if heartbeat is not None and epoch % 10 == 0:
                heartbeat(failure_predictor_epoch=epoch + 1, failure_predictor_epochs=int(epochs))
        weights = {key: value.detach().cpu().numpy().tolist() for key, value in model.state_dict().items()}
        final_loss = float(torch.nn.functional.binary_cross_entropy_with_logits(model(xt), yt).detach())
    return {"status": "fitted", "weights": weights, "hidden": int(hidden), "training_examples": len(x),
            "class_counts": {"0": int((y == 0).sum()), "1": int((y == 1).sum())},
            "epochs": int(epochs), "final_training_loss": final_loss,
            "training_data_id": stable_id({"starts": starts, "labels": list(map(bool, y))}, "predictor_training")}


def predictor_scores(predictor, starts):
    if predictor["status"] != "fitted":
        raise ValueError("No fitted failure predictor; one-class data cannot create fabricated guidance")
    w = {key: np.asarray(value, dtype=np.float64) for key, value in predictor["weights"].items()}
    hidden = np.maximum(_start_features(starts) @ w["0.weight"].T + w["0.bias"], 0)
    logits = (hidden @ w["2.weight"].T + w["2.bias"]).reshape(-1)
    # Stable sigmoid without overflow or post hoc clipping of native metrics.
    return np.where(logits >= 0, 1 / (1 + np.exp(-np.abs(logits))), np.exp(-np.abs(logits)) / (1 + np.exp(-np.abs(logits))))


def _quality_of_control(row):
    rewards = np.asarray(row["rewards"], float)
    # Pendulum task failure is a finite cumulative-cost budget. With its
    # nonpositive physical reward, minimum remaining margin is attained at
    # episode end; unlike angle limits this matches the declared task oracle.
    return float(np.min((300 + np.cumsum(rewards)) / 300))


def _finalize_muprl(ctx, cfg, configurations, assets, records, population_id):
    required = int(cfg["training_blocks"])
    def population(values):
        return muprl_population(values, required, float(cfg["kill_rate_threshold"]), float(cfg["triviality_threshold"]))
    calibration, selected = {}, []
    for configuration in configurations:
        pairs = [next(m["pair_result"] for m in records[b]["mutants"] if m["configuration"] == configuration["id"])
                 for b in range(1, required + 1)]
        calibration[configuration["id"]] = population(pairs)
    for operator in sorted({c["operator"] for c in configurations}):
        eligible = [c for c in configurations if c["operator"] == operator
                    and calibration[c["id"]].get("killable") is True and calibration[c["id"]].get("trivial") is False]
        if eligible:
            selected.append(min(eligible, key=lambda c: (c["distance_from_original"], c["id"])))
    if not selected:
        unresolved = any(c["status"].startswith("inconclusive") for c in calibration.values())
        status = "inconclusive_mutant_selection" if unresolved else "no_eligible_nontrivial_killable_mutants"
        decision = native_decision(ctx, "mutation_generator_adequacy", "trained_mutant_population", status,
                                  population_verdict_id=population_id, native_alarm=None,
                                  calibration=calibration, selected_configurations=[],
                                  mutation_score_weak=None, mutation_score_strong=None, sensitivity=None,
                                  undefined_reason="No independently calibrated nontrivial killable operator configuration")
        return {"framework": "μPRL", "status": status, "native_decisions": [decision], "population_verdict_id": population_id}
    predictors, unavailable = {}, []
    for configuration in selected:
        fit_starts, labels = [], []
        for block in range(1, required + 1):
            fit_starts.extend(records[block]["starts"])
            labels.extend(next(m["failures"] for m in records[block]["mutants"] if m["configuration"] == configuration["id"]))
        fit_key = {"population": population_id, "configuration": configuration["id"],
                   "training_ids": [assets[(b, configuration["id"])]["training_instance_id"] for b in range(1, required + 1)],
                   "starts_and_labels": stable_id({"starts": fit_starts, "labels": labels}),
                   "hidden": cfg["predictor_hidden"], "epochs": cfg["predictor_epochs"], "learning_rate": cfg["predictor_lr"]}
        predictor = ctx.cached_fit("muprl_failure_predictor", fit_key,
                                   lambda: fit_failure_predictor(fit_starts, labels, seed_for(fit_key),
                                                                 int(cfg["predictor_hidden"]), int(cfg["predictor_epochs"]),
                                                                 float(cfg["predictor_lr"]), ctx.heartbeat))
        predictors[configuration["id"]] = predictor
        if predictor["status"] != "fitted":
            unavailable.append(configuration["id"])
    weak_pairs = {c["id"]: [] for c in selected}
    strong_pairs = {c["id"]: [] for c in selected}
    strong_matched_pairs = {c["id"]: [] for c in selected}
    generation_evidence = []
    weak_size = int(cfg["suite_size"])
    strong_size = int(cfg.get("strong_suite_size", 100))
    candidate_pool = int(cfg.get("strong_candidate_pool", 500))
    for block in range(1, required + 1):
        candidates = deterministic_starts(seed_for(population_id, block, "weak_candidates"), cfg["weak_candidates"])
        original_rows = _native_suite(ctx, assets[(block, "original")]["subject"], candidates,
                                      f"muprl/generator/weak_candidates/block_{block}", role="native_generator_selection")
        ranking = sorted(range(len(candidates)), key=lambda i: (-_quality_of_control(original_rows[i]), i))
        selected_indices = ranking[:weak_size]
        weak_starts = [candidates[i] for i in selected_indices]
        weak_original_rows = [original_rows[i] for i in selected_indices]
        for configuration in selected:
            cid = configuration["id"]
            rows = _native_suite(ctx, assets[(block, cid)]["subject"], weak_starts,
                                 f"muprl/generator/weak/{cid}/block_{block}")
            weak = muprl_pair_test(task_failures(weak_original_rows), task_failures(rows), cfg["alpha"])
            weak_pairs[cid].append(weak)
            entry = {"block": block, "configuration": cid, "weak_input_ids": [r["input_id"] for r in weak_original_rows],
                     "weak_original_episode_ids": evidence_ids(weak_original_rows), "weak_mutant_episode_ids": evidence_ids(rows),
                     "weak_original_evidence_reused_from_candidate_selection": True,
                     "weak_quality_metric": "minimum_remaining_cumulative_task_cost_margin",
                     "weak_pair_test": weak}
            if cid not in unavailable:
                strong_starts = []
                pool_ids = []
                # Source strong generator selects each new point as the maximum
                # predicted failure probability among 500 fresh candidates.
                for case in range(strong_size):
                    pool = deterministic_starts(seed_for(population_id, block, cid, "strong_pool", case), candidate_pool)
                    prediction = predictor_scores(predictors[cid], pool)
                    winner = int(np.argmax(prediction))
                    strong_starts.append(pool[winner])
                    pool_ids.append(stable_id({"pool": pool, "winner": winner}, "strong_candidate_pool"))
                original = _native_suite(ctx, assets[(block, "original")]["subject"], strong_starts,
                                         f"muprl/generator/strong/{cid}/block_{block}/original")
                mutant = _native_suite(ctx, assets[(block, cid)]["subject"], strong_starts,
                                       f"muprl/generator/strong/{cid}/block_{block}/mutant")
                strong = muprl_pair_test(task_failures(original), task_failures(mutant), cfg["alpha"])
                strong_pairs[cid].append(strong)
                matched = muprl_pair_test(task_failures(original[:weak_size]), task_failures(mutant[:weak_size]), cfg["alpha"])
                strong_matched_pairs[cid].append(matched)
                entry.update({"strong_pair_test": strong, "strong_equal_length_prefix_pair_test": matched,
                              "strong_original_episode_ids": evidence_ids(original), "strong_mutant_episode_ids": evidence_ids(mutant),
                              "strong_candidate_pool_ids": pool_ids, "strong_input_ids": [r["input_id"] for r in original]})
            generation_evidence.append(entry)
            checkpoint_note(ctx, {"population_id": population_id, "generator_evidence": generation_evidence,
                                 "weak_pairs": weak_pairs, "strong_pairs": strong_pairs,
                                 "strong_matched_pairs": strong_matched_pairs}, generator_block=block,
                            generator_configuration=cid)
    weak_population = {cid: population(values) for cid, values in weak_pairs.items()}
    strong_population = {cid: population(values) for cid, values in strong_pairs.items() if values}
    strong_equal_length = {cid: population(values) for cid, values in strong_matched_pairs.items() if values}

    def mean_score(table):
        if len(table) != len(selected) or any(v.get("kill_rate") is None for v in table.values()):
            return None
        # One selected configuration per operator: source Eq.1 average KR.
        return float(np.mean([v["kill_rate"] for v in table.values()]))

    weak_score, strong_score = mean_score(weak_population), mean_score(strong_population)
    if strong_score is None or weak_score is None or strong_score == 0:
        sensitivity, sensitivity_reason = None, "zero_or_undefined_strong_mutation_score"
    else:
        sensitivity = (strong_score - weak_score) / strong_score if strong_score >= weak_score else 0.0
        sensitivity_reason = None
    status = "complete" if not unavailable and weak_score is not None and strong_score is not None else "inconclusive_generator"
    decision = native_decision(ctx, "mutation_generator_adequacy", "matched_independent_training_population",
                              status, population_verdict_id=population_id, native_alarm=None,
                              calibration=calibration, selected_configurations=[c["id"] for c in selected],
                              predictors={k: {q: v for q, v in p.items() if q != "weights"} for k, p in predictors.items()},
                              weak_population=weak_population, strong_population=strong_population,
                              strong_equal_length_prefix_population=strong_equal_length,
                              weak_suite_size=weak_size, strong_suite_size=strong_size,
                              source_unequal_generator_suite_sizes_preserved=(weak_size != strong_size),
                              mutation_score_weak=weak_score, mutation_score_strong=strong_score,
                              sensitivity=sensitivity, sensitivity_undefined_reason=sensitivity_reason,
                              generator_evidence=generation_evidence,
                              source_Fisher_and_matched_McNemar_both_retained=True)
    return {"framework": "μPRL", "status": status, "native_decisions": [decision], "population_verdict_id": population_id}
