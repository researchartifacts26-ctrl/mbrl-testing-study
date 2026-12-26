"""RLMutation and muPRL with actual trained mutant populations.

One invocation supplies one matched training block. Population decisions are
computed only after all ten blocks have completed. The paper's native tests
are retained alongside the paired analyses required by this Taxi design.
"""

from copy import deepcopy
from itertools import product
from time import perf_counter, process_time

import numpy as np
from scipy.stats import binomtest, fisher_exact, ncf, f as f_distribution, norm

from study_io import digest, stable_seed


RL_OPERATORS = (
    ("RN", "reward_noise"), ("M", "mangled"), ("Ra", "random_transition"),
    ("R", "repeat_transition"), ("NDF", "no_discount"),
    ("MTS", "missing_terminal"), ("MSU", "missing_state_update"),
)
EXCLUDED = {
    "RLMutation": {
        "NR": "Dyna-Q does not compute a reversed trajectory-return accumulation.",
        "ILF": "A tabular TD assignment has no neural loss function to replace.",
        "PAC": "The subject has no neural activation function.",
        "POC": "The subject has no neural optimizer.",
    },
    "μPRL": {
        "SNR": "No batched on-policy rollout length in this one-step tabular learner.",
        "SLS": "No replay-buffer warm-up or delayed learning-start parameter.",
        "SEC": "No entropy-regularized policy objective.",
        "SNU": "No target neural network or target-network update interval.",
        "SPV": "No target-network Polyak averaging.",
        "SPR,SRS,NRS,MNA,MNO,SBS,SER":
            "Proposed but unimplemented operators in the paper's Table II; outside its eight-operator artifact profile.",
    },
}


def default_settings(name):
    if name == "RLMutation":
        return {
            "environment_mutation_probabilities": [0.5, 1.0],
            "training_episodes": 8000, "evaluation_starts": 50,
            "boundary_calibration_starts": 30, "boundary_precision": 0.05,
            "boundary_reliability_min": 0.1, "boundary_step_cost_max": 8.0,
            "boundary_refinement_depth": 1, "alpha": 0.05,
            "effect_threshold": 0.5, "source_power_threshold": 0.8,
            "primary_killing_rule": "matched_block_exact_permutation",
            "scope": "first_order_operators_and_generated_boundary_environments",
        }
    if name == "μPRL":
        return {
            "training_episodes": 8000, "configurations_per_operator": 5,
            "calibration_fraction": 0.5, "candidate_configurations": 200,
            "test_suite_size": 50, "alpha": 0.05, "kill_rate_threshold": 0.5,
            "triviality_threshold": 0.9,
            "primary_pair_test": "exact_paired_mcnemar",
            "predictor_hidden": 32, "predictor_epochs": 100,
            "predictor_learning_rate": 0.0003, "predictor_batch_size": 32,
        }
    raise ValueError(f"Unknown mutation framework: {name}")


def exact_paired_mean(left, right):
    """Two-sided, exhaustive sign-flip test on independent training blocks."""
    left, right = np.asarray(left, float), np.asarray(right, float)
    if left.ndim != 1 or left.shape != right.shape or not len(left):
        raise ValueError("Matched scores must be equally sized finite one-dimensional arrays")
    difference = left - right
    if not np.isfinite(difference).all():
        raise ValueError("Matched scores must be equally sized finite one-dimensional arrays")
    if len(difference) > 20:
        raise ValueError("Exact enumeration is restricted to at most 20 independent pairs")
    observed = abs(float(difference.mean()))
    if observed == 0:
        return 1.0
    exceed = 0
    for signs in product((-1.0, 1.0), repeat=len(difference)):
        value = abs(float(np.dot(signs, difference) / len(difference)))
        exceed += value >= observed - 1e-12
    return exceed / (2 ** len(difference))


def paired_binary_evidence(original_failures, mutant_failures, alpha=0.05):
    """Source Fisher counts plus exact matched-input McNemar evidence."""
    original = np.asarray(original_failures, dtype=bool)
    mutant = np.asarray(mutant_failures, dtype=bool)
    if original.ndim != 1 or original.shape != mutant.shape or not len(original):
        raise ValueError("Mutation killing needs equally sized, paired outcome vectors")
    b = int(np.sum(~original & mutant))
    c = int(np.sum(original & ~mutant))
    table = [[int((~original).sum()), int(original.sum())],
             [int((~mutant).sum()), int(mutant.sum())]]
    source_p = float(fisher_exact(table, alternative="two-sided").pvalue)
    paired_p = float(binomtest(b, b + c, p=0.5, alternative="two-sided").pvalue) if b + c else 1.0
    weaker_original = int(original.sum()) > int(mutant.sum())
    original_successes = int((~original).sum())
    return {
        "cases": len(original), "original_successes": table[0][0], "original_failures": table[0][1],
        "mutant_successes": table[1][0], "mutant_failures": table[1][1],
        "original_success_mutant_failure": b, "original_failure_mutant_success": c,
        "both_success": int(np.sum(~original & ~mutant)), "both_failure": int(np.sum(original & mutant)),
        "source_fisher_pvalue": source_p, "paired_mcnemar_pvalue": paired_p,
        "source_fisher_killed": bool(not weaker_original and source_p < alpha),
        "paired_mcnemar_killed": bool(not weaker_original and paired_p < alpha),
        "original_weaker_excluded": bool(weaker_original),
        "mutant_failure_fraction_on_original_successes": b / original_successes if original_successes else None,
    }


def source_gaussian_glm(left, right, alpha=0.05, effect_threshold=0.5, power_threshold=0.8):
    """Closed form of the source's Gaussian identity-link two-group GLM.

    Source code feeds Cohen's d into an ANOVA function expecting Cohen's f.
    Both the literal artifact diagnostic and the corrected balanced f=d/2
    power are retained. Observed power is never the study's uncertainty test.
    """
    left, right = np.asarray(left, float), np.asarray(right, float)
    if len(left) < 2 or len(right) < 2:
        return {"pvalue": None, "cohen_d": None, "power_corrected": None,
                "power_artifact": None, "native_killed": None,
                "source_artifact_verdict": "inconclusive", "status": "insufficient_population"}
    nx, ny = len(left), len(right)
    pooled = float(((nx - 1) * left.var(ddof=1) + (ny - 1) * right.var(ddof=1)) / (nx + ny - 2))
    difference = float(left.mean() - right.mean())
    if pooled == 0:
        # Avoid reporting infinite effect sizes/undefined regression standard
        # errors as ordinary finite estimates. The paired test remains valid.
        return {"pvalue": 1.0 if difference == 0 else None, "cohen_d": 0.0 if difference == 0 else None,
                "power_corrected": None, "power_artifact": None,
                "native_killed": False if difference == 0 else None,
                "source_artifact_verdict": "not_killed" if difference == 0 else "inconclusive",
                "status": "identical_constant_populations" if difference == 0 else "zero_within_group_variance"}
    standard = float(np.sqrt(pooled))
    d = abs(difference) / standard
    se = standard * np.sqrt(1 / nx + 1 / ny)
    p = float(2 * norm.sf(abs(difference) / se))
    n = nx + ny
    critical = float(f_distribution.isf(alpha, 1, n - 2))
    # scipy's noncentral-F survival function has returned a negative value at
    # zero noncentrality in some versions. The CDF complement has the correct
    # central-F limit: power equals alpha when the effect is zero.
    corrected_power = float(np.clip(1 - ncf.cdf(critical, 1, n - 2, (d / 2) ** 2 * n), 0, 1))
    artifact_power = float(np.clip(1 - ncf.cdf(critical, 1, n - 2, d ** 2 * n), 0, 1))
    p_effect_killed = bool(p < alpha and d >= effect_threshold)
    source_verdict = ("not_killed" if np.array_equal(left, right) else
                      "inconclusive" if artifact_power < power_threshold else
                      "killed" if p_effect_killed else "not_killed")
    return {"pvalue": p, "cohen_d": d, "power_corrected": corrected_power,
            "power_artifact": artifact_power, "source_p_effect_killed": p_effect_killed,
            "source_artifact_verdict": source_verdict, "source_power_threshold": power_threshold,
            "native_killed": None if source_verdict == "inconclusive" else source_verdict == "killed",
            "status": "estimated", "model": "Gaussian identity-link GLM; two independent groups"}


def _seed(ctx, label, shared=False):
    master = int(ctx.config.get("master_seed", 20261105))
    return stable_seed(master, "mutation_assay", 0 if shared else int(ctx.run), label)


def _settings(ctx, framework):
    result = default_settings(framework)
    result.update(ctx.settings)
    return result


def _base(ctx, settings):
    from learning_support import train
    source = getattr(ctx, "reference_training_state", None)
    seed = int(source["seed"]) if source is not None else stable_seed(
        int(ctx.config.get("master_seed", 20261105)), int(ctx.run), "training")
    # A common request has one content-identified training artifact, even when
    # several frameworks need its complete history.
    state = train(ctx, "mutation/original", config={"episodes": int(settings["training_episodes"])}, seed=seed)
    if not state.get("observed_pairs") or not state.get("_records"):
        raise ValueError("Mutation analysis requires actual training history and learned components")
    return state


def _pair_evaluations(ctx, key, starts, original, mutant, metadata, environment=None):
    original_records, mutant_records = [], []
    for i, start in enumerate(starts):
        environment_seed = _seed(ctx, f"{key}/paired_environment/{i}")
        for suffix, model, records in (("original", original, original_records), ("mutant", mutant, mutant_records)):
            records.append(ctx.evaluate(
                f"{key}/{suffix}/{i:04d}", int(start), q=model["q"],
                role="mutation_original" if suffix == "original" else "mutation_mutant",
                environment=environment, environment_seed=environment_seed,
                metadata={**metadata, "pair_member": suffix, "training_id": model.get("_training_id"),
                          "paired_environment_seed": environment_seed},
            ))
    failures = ([bool(r["outcome"]["failure"]) for r in original_records],
                [bool(r["outcome"]["failure"]) for r in mutant_records])
    if any(r["outcome"]["failure"] is None for r in original_records + mutant_records):
        raise ValueError("A mutation comparison contains an incomplete policy execution")
    return original_records, mutant_records, failures


def _boundary_plan(ctx, settings):
    from alpha_taxi import environment_for, relative_distance

    population = getattr(ctx, "reference_population", None)
    if not population:
        raise ValueError("RLMutation boundary calibration requires the shared trained clean population")
    if len(population) != int(ctx.config.get("repetitions", 10)):
        raise ValueError("The clean boundary-calibration population is incomplete")
    definition = {
        "training_ids": [m.get("_training_id") for m in population],
        "q_hashes": [digest(np.asarray(m["q"]).tolist()) for m in population],
        "settings": {k: settings[k] for k in ("boundary_calibration_starts", "boundary_precision",
                      "boundary_reliability_min", "boundary_step_cost_max", "boundary_refinement_depth", "alpha")},
        "calibration_seed": _seed(ctx, "RLMutation/boundary", shared=True),
    }
    key = "rlmutation/boundary/" + digest(definition)
    prior = ctx.shared_load(key)
    if prior is not None:
        ctx.note_cost("rlmutation/shared_boundary_reuse", "shared_native_setup_reuse", 0.0, 0.0,
                      {"shared_artifact": key, "definition": definition,
                       "physical_executions_reused": True, "new_executions": 0})
        return prior
    rng = np.random.default_rng(definition["calibration_seed"])
    starts = rng.choice(ctx.valid_states, int(settings["boundary_calibration_starts"]), replace=True).tolist()
    observations = []
    computed = {}

    def assess(point):
        point_key = digest([round(float(x), 12) for x in point])[:16]
        if point_key in computed:
            return computed[point_key]
        scores, ids = [], []
        for block, model in enumerate(population):
            records = []
            for i, start in enumerate(starts):
                record = ctx.evaluate(
                    f"rlmutation/boundary/{point_key}/block_{block:02d}/{i:03d}", int(start), q=model["q"],
                    role="shared_mutation_boundary_calibration", environment=environment_for(point),
                    environment_seed=_seed(ctx, f"boundary/block/{block}/episode/{i}", shared=True),
                    metadata={"cost_scope": "shared_population_calibration", "parameters": list(point),
                              "training_id": model.get("_training_id"), "training_block": block + 1},
                )
                records.append(record)
            scores.append(float(np.mean([r["return"] for r in records])))
            ids.extend(r["episode_id"] for r in records)
        result = {"parameters": list(point), "mean_returns_by_training_block": scores,
                  "evidence_episode_ids": ids}
        computed[point_key] = result
        observations.append(result)
        return result

    base_point = [1.0, 1.0]
    baseline = assess(base_point)

    def different(point):
        measured = assess(point)
        p = exact_paired_mean(baseline["mean_returns_by_training_block"], measured["mean_returns_by_training_block"])
        measured["paired_population_pvalue"] = p
        measured["source_glm"] = source_gaussian_glm(baseline["mean_returns_by_training_block"],
                                                    measured["mean_returns_by_training_block"])
        return p < settings["alpha"]

    bounds = [base_point]
    for dimension, limit in ((0, float(settings["boundary_reliability_min"])),
                             (1, float(settings["boundary_step_cost_max"]))):
        outside = base_point.copy()
        outside[dimension] = limit
        inside = base_point.copy()
        if not different(outside):
            inside = outside
        else:
            while relative_distance(inside, outside) > settings["boundary_precision"]:
                middle = [(a + b) / 2 for a, b in zip(inside, outside)]
                if different(middle):
                    outside = middle
                else:
                    inside = middle
        if inside not in bounds:
            bounds.append(inside)
    for _ in range(int(settings["boundary_refinement_depth"])):
        prior_bounds = [p for p in bounds if p != base_point]
        for left, right in zip(prior_bounds, prior_bounds[1:]):
            outside = [(a + b) / 2 for a, b in zip(left, right)]
            inside = base_point.copy()
            if not different(outside):
                inside = outside
            else:
                while relative_distance(inside, outside) > settings["boundary_precision"]:
                    middle = [(a + b) / 2 for a, b in zip(inside, outside)]
                    if different(middle):
                        outside = middle
                    else:
                        inside = middle
            if inside not in bounds:
                bounds.append(inside)
    plan = {"definition": definition, "parameters": bounds, "calibration": observations,
            "shared_artifact": key, "cost_scope": "shared_population_calibration",
            "acceptance_rule": "No significant matched-population reward difference; source Algorithm2 with paired correction",
            "equivalence_claim": False, "first_owner_run": int(ctx.run)}
    ctx.decision("rlmutation/boundary_plan", {
        "framework": "RLMutation", "claim": "generated_test_environment_boundary_calibration",
        "unit": "shared_population_calibration", "native_alarm": None,
        "evidence_episode_ids": [e for o in observations for e in o["evidence_episode_ids"]],
        "cost_scope": "shared_population_calibration", "shared_artifact": key,
        "parameters": bounds, "task_failure_claim": False,
        "limitation": "A nonsignificant difference does not establish statistical equivalence.",
    })
    # Publishing the shared plan commits its native decision and all referenced
    # rollouts first. A restart can therefore never reuse a plan whose evidence
    # was still only in memory when the session ended.
    ctx.shared_save(key, plan)
    return plan


def rlmutation_configurations(settings):
    configurations = []
    for short, operator in RL_OPERATORS:
        probabilities = settings["environment_mutation_probabilities"] if short in {"RN", "M", "Ra", "R"} else [1.0]
        for probability in probabilities:
            if not 0 < probability <= 1:
                raise ValueError("RLMutation probability must be in (0, 1]")
            mutation = {"operator": operator, "probability": float(probability)}
            if short == "RN":
                mutation["sigma_fraction"] = 0.1
            if short in {"M", "Ra"}:
                mutation["buffer_size"] = 1000
            configurations.append({"operator": short, "configuration": f"{short}_{probability:g}",
                                   "mutation": mutation})
    return configurations


def run_rlmutation(ctx):
    from alpha_taxi import environment_for
    from learning_frameworks import MBRL_OPERATORS
    from learning_support import train

    settings = _settings(ctx, "RLMutation")
    internal = ctx.condition in MBRL_OPERATORS
    if internal:
        original, fixed_mutant = ctx.reference_training_state, ctx.training_state
        if original is None or fixed_mutant is None:
            raise ValueError("The MBRL mutation assay requires a verified matched checkpoint pair")
        configurations = [{"operator": ctx.condition, "configuration": ctx.condition,
                           "mutation": {"operator": ctx.condition}}]
        environments = [[1.0, 1.0]]
        plan_key = None
    else:
        original = _base(ctx, settings)
        configurations = rlmutation_configurations(settings)
        plan = _boundary_plan(ctx, settings)
        environments, plan_key = plan["parameters"], plan["shared_artifact"]
    rng = np.random.default_rng(_seed(ctx, "RLMutation/test_configurations"))
    starts = rng.choice(ctx.valid_states, int(settings["evaluation_starts"]), replace=False).tolist()
    records = []
    for entry in configurations:
        mutant = fixed_mutant if internal else train(
            ctx, "rlmutation/" + entry["configuration"],
            config={"episodes": int(settings["training_episodes"])}, seed=int(original["seed"]),
            mutation=entry["mutation"],
        )
        for environment_index, parameters in enumerate(environments):
            key = f"rlmutation/{entry['configuration']}/environment_{environment_index:02d}"
            metadata = {"framework": "RLMutation", "operator": entry["operator"],
                        "mutation_configuration": entry["configuration"], "parameters": parameters,
                        "intervention_scope": "learned_component_after_planning" if internal else "training_program"}
            left, right, outcomes = _pair_evaluations(ctx, key, starts, original, mutant, metadata,
                                                      environment=environment_for(parameters))
            binary = paired_binary_evidence(*outcomes, alpha=settings["alpha"])
            mean_original, mean_mutant = float(np.mean([r["return"] for r in left])), float(np.mean([r["return"] for r in right]))
            row = {**metadata, "run": int(ctx.run), "condition": ctx.condition, "phase": "test",
                   "environment_index": environment_index, "shared_boundary_plan": plan_key,
                   "original_training_id": original.get("_training_id"), "mutant_training_id": mutant.get("_training_id"),
                   "original_mean_return": mean_original, "mutant_mean_return": mean_mutant,
                   "original_returns": [r["return"] for r in left], "mutant_returns": [r["return"] for r in right],
                   "source_reward_ratio": mean_mutant / mean_original if mean_original > 0 else None,
                   "source_reward_ratio_eligible": mean_original > 0,
                   "evidence_episode_ids": [r["episode_id"] for r in left + right],
                   "binary_evidence": binary, "settings": settings}
            records.append(row)
            ctx.decision(key + "/block_evidence", {
                **row, "claim": "original_mutant_performance_difference",
                "unit": "matched_training_block", "native_alarm": None,
                "reason": "Population killing decision is computed after all ten independent training blocks.",
                "task_failure_claim": False,
            })
            ctx.flush()
    result = {"framework": "RLMutation", "run": int(ctx.run), "condition": ctx.condition,
              "status": "complete", "variant": settings["scope"], "mutation_records": records,
              "native_population_decision_pending": True, "excluded_operators": EXCLUDED["RLMutation"]}
    ctx.save("rlmutation/block_result", result)
    return result


def muprl_configurations(ctx, settings):
    """Five configurations per applicable operator, shared across all ten pairs."""
    rng = np.random.default_rng(_seed(ctx, "muPRL/mutation_configuration_sampling", shared=True))
    n = int(settings["configurations_per_operator"])
    gamma_values = [0.45, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.995, 0.999, 0.9999]
    epsilon_values = [x / 100 for x in range(2, 101)]
    fractions = [x / 100 for x in range(10, 100, 5)]
    if not 1 <= n <= min(len(gamma_values), len(epsilon_values), len(fractions)):
        raise ValueError("Invalid number of distinct mutation configurations")
    result = []
    for name, values, original, field in (("SDF", gamma_values, 0.99, "gamma"),
                                         ("SMR", epsilon_values, 0.01, "epsilon_end"),
                                         ("NEI", fractions, 1.0, "episodes")):
        for value in sorted(rng.choice(values, n, replace=False).tolist()):
            config = {field: max(1, int(round(settings["training_episodes"] * value))) if name == "NEI" else value}
            result.append({"operator": name, "configuration": f"{name}_{value:.8g}",
                           "value": float(value), "original_value": original,
                           "distance_to_original": abs(float(value) - original), "config": config})
    return result


def _strong_predictor(ctx, key, states, labels, candidates, settings):
    """An actual failure classifier fitted only on the calibration partition."""
    import torch
    from torch import nn
    from search_support import configuration_features, restore_torch, torch_state

    before, cpu = perf_counter(), process_time()
    seed = _seed(ctx, "muPRL/predictor/" + key)
    x = torch.tensor(configuration_features(states), dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.float32)[:, None]
    saved = ctx.load(key + "/predictor")
    identity = digest({"states": states, "labels": labels, "settings": settings, "seed": seed})
    rng = np.random.default_rng(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(10, int(settings["predictor_hidden"])), nn.ReLU(),
                              nn.Linear(int(settings["predictor_hidden"]), 1))
        optimizer = torch.optim.Adam(model.parameters(), lr=settings["predictor_learning_rate"], foreach=False)
        epoch, losses = 0, []
        if saved is not None:
            if saved["identity"] != identity:
                raise ValueError("The mutation predictor's calibration labels changed")
            restore_torch(model, saved["model"], optimizer)
            epoch, losses = saved["epoch"], saved["losses"]
            rng.bit_generator.state = deepcopy(saved["rng"])
            torch.set_rng_state(torch.tensor(saved["torch_rng"], dtype=torch.uint8))
        positives, negatives = sum(labels), len(labels) - sum(labels)
        weight = negatives / positives if positives and negatives else 1.0
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([weight]))
        while epoch < int(settings["predictor_epochs"]):
            order = rng.permutation(len(states))
            total = 0.0
            for first in range(0, len(order), int(settings["predictor_batch_size"])):
                indices = order[first:first + int(settings["predictor_batch_size"])]
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(x[indices]), y[indices])
                loss.backward()
                optimizer.step()
                total += float(loss.detach()) * len(indices)
            losses.append(total / len(states))
            epoch += 1
            if epoch % 5 == 0 or epoch == settings["predictor_epochs"]:
                ctx.save(key + "/predictor", {"identity": identity, "epoch": epoch,
                         "model": torch_state(model, optimizer), "losses": losses,
                         "rng": deepcopy(rng.bit_generator.state), "torch_rng": torch.get_rng_state().tolist(),
                         "calibration_states": states, "class_counts": [negatives, positives]})
        model.eval()
        with torch.no_grad():
            probabilities = torch.sigmoid(model(torch.tensor(configuration_features(candidates)))).numpy().ravel()
    ctx.note_cost(key + "/predictor_fit", "mutation_failure_predictor", perf_counter() - before,
                  process_time() - cpu, {"calibration_cases": len(states), "class_counts": [negatives, positives],
                                        "single_class_calibration": positives == 0 or negatives == 0})
    return probabilities


def _qoc(record, horizon=200):
    """Finite Taxi distance to timeout, with a zero margin after an illegal act."""
    if record["outcome"]["illegal_pickup"] or record["outcome"]["illegal_dropoff"]:
        return 0.0
    return max(0.0, (horizon - record["steps"]) / horizon)


def run_muprl(ctx):
    from learning_frameworks import MBRL_OPERATORS
    from learning_support import train

    settings = _settings(ctx, "μPRL")
    internal = ctx.condition in MBRL_OPERATORS
    if internal:
        original, fixed_mutant = ctx.reference_training_state, ctx.training_state
        if original is None or fixed_mutant is None:
            raise ValueError("The MBRL mutation assay requires a matched complete checkpoint pair")
        configurations = [{"operator": ctx.condition, "configuration": ctx.condition,
                           "value": 1.0, "original_value": 0.0, "distance_to_original": 1.0, "config": {}}]
    else:
        original = _base(ctx, settings)
        configurations = muprl_configurations(ctx, settings)
    rng = np.random.default_rng(_seed(ctx, "muPRL/configuration_partition", shared=True))
    partition = rng.permutation(ctx.valid_states).tolist()
    cutoff = int(round(len(partition) * settings["calibration_fraction"]))
    if not 2 <= cutoff < len(partition) - 1:
        raise ValueError("muPRL needs nonempty, disjoint calibration and testing configuration domains")
    calibration_domain, testing_domain = set(partition[:cutoff]), sorted(partition[cutoff:])
    training_records = original.get("_records", getattr(ctx, "training_records", []))
    if not training_records:
        raise ValueError("muPRL killability requires recorded original training configurations")
    observed = {int(r["initial_state"] if "initial_state" in r else r["start_state"])
                for r in training_records}
    calibration = sorted(observed & calibration_domain)
    if len(calibration) < 2:
        raise ValueError("Too few original training configurations occur in the calibration partition")
    candidate_count = min(int(settings["candidate_configurations"]), len(testing_domain))
    candidates_rng = np.random.default_rng(_seed(ctx, "muPRL/test_candidates"))
    candidates = candidates_rng.choice(testing_domain, candidate_count, replace=False).tolist()
    suite_size = min(int(settings["test_suite_size"]), len(candidates))
    if suite_size < 1:
        raise ValueError("muPRL needs a nonempty test suite")
    ctx.save("muprl/partitions", {
        "calibration_states": calibration, "test_candidates": candidates, "suite_size": suite_size,
        "calibration_domain": sorted(calibration_domain), "testing_domain": testing_domain,
        "overlap": [], "duplicate_training_configurations_removed": len(training_records) - len(observed),
        "calibration_scope": "unique recorded original training configurations in a prespecified half-domain",
        "testing_scope": "unseen to the mutation oracle/predictor; the subject may have trained on these states",
    })
    weak_results = []
    for i, start in enumerate(candidates):
        record = ctx.evaluate(f"muprl/weak_candidate/{i:04d}", int(start), q=original["q"],
                              role="mutation_weak_generator_calibration",
                              metadata={"quality_of_control": "remaining_timeout_margin_and_legality",
                                        "training_id": original.get("_training_id")})
        weak_results.append((int(start), _qoc(record, ctx.horizon), record["episode_id"]))
    weak_starts = [x[0] for x in sorted(weak_results, key=lambda v: (-v[1], v[0]))[:suite_size]]
    ctx.save("muprl/weak_generator", {"candidates": weak_results, "selected_states": weak_starts,
                                      "candidate_count_capped_by_unique_domain": candidate_count < settings["candidate_configurations"]})
    rows = []
    for entry in configurations:
        name = entry["configuration"]
        mutant = fixed_mutant if internal else train(
            ctx, "muprl/" + name,
            config={"episodes": int(settings["training_episodes"]), **entry["config"]},
            seed=int(original["seed"]),
        )
        metadata = {"framework": "μPRL", "operator": entry["operator"],
                    "mutation_configuration": name, "intervention_scope":
                    "learned_component_after_planning" if internal else "training_program"}
        calibration_key = "muprl/" + name + "/calibration"
        left, right, outcomes = _pair_evaluations(ctx, calibration_key, calibration, original, mutant, metadata)
        binary = paired_binary_evidence(*outcomes, alpha=settings["alpha"])
        record = {**metadata, "run": int(ctx.run), "condition": ctx.condition,
                  "phase": "calibration", "generator": "training_configuration_replay",
                  "configuration_value": entry["value"], "distance_to_original": entry["distance_to_original"],
                  "binary_evidence": binary, "settings": settings,
                  "evidence_episode_ids": [r["episode_id"] for r in left + right],
                  "original_training_id": original.get("_training_id"), "mutant_training_id": mutant.get("_training_id")}
        rows.append(record)
        ctx.decision(calibration_key + "/pair", _muprl_decision(record, settings))
        labels = [int(x) for x in outcomes[1]]
        probabilities = _strong_predictor(ctx, "muprl/" + name, calibration, labels, candidates, settings)
        rank = sorted(range(len(candidates)), key=lambda i: (-float(probabilities[i]), candidates[i]))
        strong_starts = [candidates[i] for i in rank[:suite_size]]
        ctx.save("muprl/" + name + "/strong_generator", {
            "candidate_states": candidates, "predicted_failure_probabilities": probabilities.tolist(),
            "selected_states": strong_starts, "calibration_label_states": calibration,
            "fault_test_labels_used_for_ranking": False,
        })
        for generator, starts in (("weak", weak_starts), ("strong", strong_starts)):
            key = f"muprl/{name}/{generator}"
            left, right, outcomes = _pair_evaluations(ctx, key, starts, original, mutant, metadata)
            binary = paired_binary_evidence(*outcomes, alpha=settings["alpha"])
            result = {**record, "phase": "test", "generator": generator,
                      "binary_evidence": binary, "evidence_episode_ids": [r["episode_id"] for r in left + right],
                      "selected_test_states": starts}
            rows.append(result)
            ctx.decision(key + "/pair", _muprl_decision(result, settings))
        ctx.flush()
    result = {"framework": "μPRL", "run": int(ctx.run), "condition": ctx.condition,
              "status": "complete", "variant": "native_mutation_pipeline_with_matched_input_test_correction",
              "mutation_records": rows, "native_population_decision_pending": True,
              "excluded_operators": EXCLUDED["μPRL"], "test_suite_size": suite_size,
              "calibration_cases": len(calibration)}
    ctx.save("muprl/block_result", result)
    return result


def _muprl_decision(record, settings):
    test = settings["primary_pair_test"]
    if test not in {"exact_paired_mcnemar", "source_fisher"}:
        raise ValueError("Unknown muPRL pairwise killing procedure")
    binary = record["binary_evidence"]
    alarm = binary["paired_mcnemar_killed"] if test == "exact_paired_mcnemar" else binary["source_fisher_killed"]
    return {**record, "claim": "mutation_killed_on_a_matched_test_configuration_suite",
            "unit": "matched_training_pair_test_suite", "native_alarm": alarm,
            "pair_test": test, "task_failure_claim": False,
            "selection_uses_this_record": record["phase"] == "calibration"}


def _population_group(records, required_runs):
    ids = [int(r["run"]) for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("A native population decision contains duplicate training blocks")
    complete = len(ids) == required_runs and set(ids) == set(range(1, required_runs + 1))
    return sorted(records, key=lambda r: r["run"]), complete


def _holm(rows, p_field, output_field):
    valid = [(i, float(row[p_field])) for i, row in enumerate(rows) if row.get(p_field) is not None]
    order = sorted(valid, key=lambda pair: pair[1])
    previous = 0.0
    for rank, (index, value) in enumerate(order):
        previous = max(previous, min(1.0, (len(order) - rank) * value))
        rows[index][output_field] = previous


def finalize_learning_assays(rows, required_runs=10):
    """Aggregate returned run summaries; do not treat episodes as run replicates.

    `rows` is a list of complete return dictionaries from run_rlmutation and
    run_muprl. The result contains population decisions, calibration-only
    selection and separate weak/strong mutation scores.
    """
    evidence = [record for row in rows if row.get("framework") in {"RLMutation", "μPRL"}
                for record in row.get("mutation_records", [])]
    grouped = {}
    for record in evidence:
        key = (record["framework"], record["condition"], record["operator"],
               record["mutation_configuration"], record["phase"], record.get("generator"),
               record.get("environment_index"))
        grouped.setdefault(key, []).append(record)
    decisions, selection, scores = [], [], []
    for key, group in sorted(grouped.items(), key=lambda pair: str(pair[0])):
        framework, condition, operator, configuration, phase, generator, environment_index = key
        group, complete = _population_group(group, required_runs)
        row = {"framework": framework, "condition": condition, "operator": operator,
               "mutation_configuration": configuration, "phase": phase, "generator": generator,
               "environment_index": environment_index, "training_blocks": len(group),
               "required_blocks": required_runs, "complete": complete,
               "intervention_scope": group[0]["intervention_scope"], "native_alarm": None,
               "unit": "trained_population_comparison", "settings": group[0]["settings"]}
        if not complete:
            row["status"] = "incomplete_population"
            decisions.append(row)
            continue
        if framework == "RLMutation":
            if any(r["parameters"] != group[0]["parameters"] for r in group):
                raise ValueError("RLMutation blocks were tested under different boundary environments")
            original = [r["original_mean_return"] for r in group]
            mutant = [r["mutant_mean_return"] for r in group]
            test = source_gaussian_glm(original, mutant, row["settings"]["alpha"],
                                       row["settings"]["effect_threshold"], row["settings"]["source_power_threshold"])
            p = exact_paired_mean(original, mutant)
            differences = np.asarray(original) - np.asarray(mutant)
            row.update({"original_mean_return": float(np.mean(original)), "mutant_mean_return": float(np.mean(mutant)),
                        "mean_paired_difference": float(differences.mean()), "paired_exact_pvalue": p,
                        "source_gaussian_glm": test, "source_reward_ratios": [r["source_reward_ratio"] for r in group],
                        "parameters": group[0]["parameters"], "status": "estimated",
                        "direction": "degraded" if differences.mean() > 0 else "improved" if differences.mean() < 0 else "equal"})
            row["native_alarm"] = bool(p < row["settings"]["alpha"])
        else:
            binary = [r["binary_evidence"] for r in group]
            usable = [b for b in binary if not b["original_weaker_excluded"]]
            selected_test = row["settings"]["primary_pair_test"]
            selected_field = "paired_mcnemar_killed" if selected_test == "exact_paired_mcnemar" else "source_fisher_killed"
            rate = float(np.mean([b[selected_field] for b in usable])) if usable else None
            source_rate = float(np.mean([b["source_fisher_killed"] for b in usable])) if usable else None
            trivial_values = [b["mutant_failure_fraction_on_original_successes"] for b in binary
                              if b["mutant_failure_fraction_on_original_successes"] is not None]
            row.update({"usable_training_pairs": len(usable), "original_weaker_pairs": len(binary) - len(usable),
                        "killing_rate": rate, "source_fisher_killing_rate": source_rate,
                        "mean_failure_fraction_on_original_successes": float(np.mean(trivial_values)) if trivial_values else None,
                        "distance_to_original": group[0]["distance_to_original"],
                        "configuration_value": group[0]["configuration_value"],
                        "pair_test": selected_test,
                        "status": "estimated" if usable else "no_eligible_original_mutant_pairs"})
            row["native_alarm"] = rate >= row["settings"]["kill_rate_threshold"] if rate is not None else None
        decisions.append(row)
    # Source killing is reported per mutant. The study also gets the complete
    # Holm-adjusted family across operators/configurations/environments.
    for condition in {r["condition"] for r in decisions if r["framework"] == "RLMutation"}:
        subset = [r for r in decisions if r["framework"] == "RLMutation" and r["condition"] == condition]
        _holm(subset, "paired_exact_pvalue", "paired_exact_holm_pvalue")
        for row in subset:
            row["study_adjusted_killed"] = (row["paired_exact_holm_pvalue"] < row["settings"]["alpha"]
                                            if "paired_exact_holm_pvalue" in row else None)
    calibration_groups = {}
    for row in decisions:
        if row["framework"] == "μPRL" and row["phase"] == "calibration":
            calibration_groups.setdefault((row["condition"], row["operator"]), []).append(row)
    for (condition, operator), candidates in sorted(calibration_groups.items()):
        eligible = []
        complete = all(row["complete"] for row in candidates)
        for row in candidates:
            failure_fraction = row.get("mean_failure_fraction_on_original_successes")
            trivial = failure_fraction is not None and failure_fraction > row["settings"]["triviality_threshold"]
            if row["native_alarm"] is True and not trivial:
                eligible.append(row)
            row["trivial"] = trivial if failure_fraction is not None else None
            row["likely_equivalent_in_calibration"] = row["native_alarm"] is False if row["complete"] else None
        chosen = min(eligible, key=lambda r: (r["distance_to_original"], r["mutation_configuration"])) if eligible and complete else None
        result = {"framework": "μPRL", "condition": condition, "operator": operator,
                  "selected_configuration": chosen["mutation_configuration"] if chosen else None,
                  "selection_uses": "calibration partition only",
                  "candidate_count": len(candidates), "eligible_count": len(eligible),
                  "complete": complete,
                  "status": "selected" if chosen else "no_killable_nontrivial_configuration" if complete else "incomplete"}
        selection.append(result)
        if chosen:
            for generator in ("weak", "strong"):
                matching = [r for r in decisions if r["framework"] == "μPRL" and r["condition"] == condition
                            and r["mutation_configuration"] == chosen["mutation_configuration"]
                            and r["phase"] == "test" and r["generator"] == generator]
                if len(matching) != 1:
                    raise ValueError("Selected mutation lacks exactly one test-generator result")
                scores.append({"condition": condition, "operator": operator, "generator": generator,
                               "configuration": chosen["mutation_configuration"],
                               "mutation_score": matching[0].get("killing_rate"),
                               "source_fisher_mutation_score": matching[0].get("source_fisher_killing_rate"),
                               "complete": matching[0]["complete"], "unit": "selected_mutation_operator"})
    overall = []
    for condition in sorted({r["condition"] for r in selection}):
        means = {}
        for generator in ("weak", "strong"):
            subset = [r for r in scores if r["condition"] == condition and r["generator"] == generator]
            values = [r["mutation_score"] for r in subset if r["complete"] and r["mutation_score"] is not None]
            means[generator] = float(np.mean(values)) if values else None
        strong, weak = means["strong"], means["weak"]
        sensitivity = (max(0.0, (strong - weak) / strong) if strong is not None and weak is not None and strong > 0 else None)
        overall.append({"condition": condition, "weak_mutation_score": weak, "strong_mutation_score": strong,
                        "sensitivity": sensitivity,
                        "sensitivity_status": "estimated" if sensitivity is not None else "undefined_zero_or_missing_strong_score",
                        "selected_operators": sum(r["condition"] == condition and r["status"] == "selected" for r in selection)})
    return {"population_decisions": decisions, "muprl_selection": selection,
            "muprl_scores": scores, "muprl_overall": overall, "operator_exclusions": EXCLUDED,
            "replication_unit": f"independent trained original-mutant pair; {required_runs} blocks, one native population decision",
            "analysis_scope": "production_ten_block_population" if required_runs == 10 else "software_verification_population_diagnostics",
            "selection_warning": "Likely-equivalent means not discriminated by this calibration set, not semantic equivalence."}
