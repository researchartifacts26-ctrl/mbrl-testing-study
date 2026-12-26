"""Native learning-program assays for the Taxi revision.

F-Oracle follows Algorithms 1--3 of Zhang et al. (2024), with an explicit
finite-state reward policy. FS follows Varshosaz et al. (ICFP 2023), Sections
5.1--5.2. AlphaTest and the two mutation pipelines have their own modules.
These assays do not turn one program-level verdict into episode failures.
"""

from copy import deepcopy
from math import fsum
from time import perf_counter, process_time

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import beta, linregress

from study_io import digest, stable_seed


MBRL_OPERATORS = (
    "model_transition_repeat", "model_reward_sign", "model_premature_terminal",
    "model_missed_terminal", "planner_successor_min",
)


def default_settings(name):
    if name == "F-Oracle":
        return {
            "intended_policies": 10, "training_episodes": 300,
            "epsilon_decay_episodes": 150, "window": 5,
            "convergence_tolerance": 0.01, "oracle_threshold": 0.7,
            "state_membership_threshold": 0.1,
            "reward_match": 0.0, "reward_other": -1.0,
            "evaluation_starts": 30,
            "trend_profile": "paper_algorithm_3",
        }
    if name == "FS":
        return {
            "update_cases": 1500, "policy_cases": 6,
            "policy_samples": 10000, "epsilon": 0.3,
            "posterior_mass": 0.94, "policy_equivalence_radius": 0.02,
            "trained_policy_starts": 30,
        }
    if name == "AlphaTest":
        from alpha_taxi import default_settings as settings
        return settings()
    if name in {"RLMutation", "μPRL"}:
        from mutation_taxi import default_settings as settings
        return settings(name)
    raise ValueError(f"No learning assay is registered for {name}")


def settings_for(ctx, name):
    settings = default_settings(name)
    settings.update(ctx.settings)
    return settings


def block_seed(ctx, label):
    """Keep the tester's stochastic inputs matched across fault conditions."""
    master = int(ctx.config.get("master_seed", 20261105))
    return stable_seed(master, "learning_assay", int(ctx.run), label)


def condition_mutation(ctx):
    return {"operator": ctx.condition} if ctx.condition in MBRL_OPERATORS else None


def _value(value):
    if isinstance(value, np.generic):
        return value.item()
    return value


def fuzzy_reward_policy(intended_actions, reward_match=0.0, reward_other=-1.0):
    """Exact categorical membership is the finite Taxi specialization.

    As in the source's discrete FrozenLake adapter, an action either equals
    the intended action or does not. Every observable state is a reference
    state, so its nearest-reference membership is one. Numeric differences
    between arbitrary Taxi state/action identifiers are never a distance.
    """
    intended = np.asarray(intended_actions)
    if intended.shape != (500,) or not np.issubdtype(intended.dtype, np.integer):
        raise ValueError("An intended Taxi policy requires 500 integer actions")
    if np.any((intended < 0) | (intended >= 6)):
        raise ValueError("An intended action is outside the Taxi action domain")
    if not np.isfinite([reward_match, reward_other]).all() or reward_match <= reward_other:
        raise ValueError("Fuzzy reward must increase with compliance")
    membership = (np.arange(6)[None, :] == intended[:, None]).astype(float)
    rewards = reward_other + membership * (reward_match - reward_other)
    return membership, {"kind": "table", "values": rewards.tolist()}


def policy_compliance(records, membership, state_threshold=0.1):
    """Algorithm 2: average step membership in each actual learning epoch.

    The algorithm's state-membership filter is used, rather than filtering
    only matching actions as suggested by the inconsistent printed Eq. (9).
    The authors' log_parser_D_as_threashold.py makes the same distinction.
    All states have membership one in this finite, fully specified adapter.
    """
    if not 0 <= state_threshold <= 1:
        raise ValueError("State-membership threshold must be in [0, 1]")
    membership = np.asarray(membership, dtype=float)
    if membership.shape != (500, 6) or not np.isfinite(membership).all():
        raise ValueError("Malformed state/action membership table")
    series = []
    for episode in records:
        trace = episode["trajectory"]
        values = [float(membership[int(t["state"]), int(t.get("selected_action", t["action"]))])
                  for t in trace]
        series.append(fsum(values) / len(values) if values else 0.0)
    return series


def fuzzy_trend(series, window=5, tolerance=0.01):
    """Implement paper Algorithm 3, retaining the convergence evidence."""
    values = np.asarray(series, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Trend analysis needs at least two finite epochs")
    if not isinstance(window, int) or not 1 <= window < len(values):
        raise ValueError("Convergence window must be smaller than the epoch count")
    if tolerance <= 0 or not np.isfinite(tolerance):
        raise ValueError("Convergence tolerance must be positive")
    slope = float(linregress(np.arange(len(values)), values).slope)
    convergence = next((i for i in range(len(values) - window + 1)
                        if float(np.ptp(values[i:i + window])) <= tolerance), None)
    lower_bound = None
    break_index = None
    if convergence is not None:
        lower_bound = float(values[convergence] - np.ptp(values[convergence:convergence + window]))
        consecutive = 0
        for i in range(convergence + 1, len(values)):
            consecutive = consecutive + 1 if values[i] < lower_bound else 0
            if consecutive >= window:
                break_index = i - window + 1
                break
    return {
        "passes": bool(slope >= 0 and break_index is None),
        "slope": slope, "convergence_epoch_index": convergence,
        "post_convergence_lower_bound": lower_bound,
        "convergence_break_epoch_index": break_index,
        "window": window, "convergence_tolerance": tolerance,
        "profile": "paper_algorithm_3_range_based_lower_bound",
    }


def run_foracle(ctx):
    from learning_support import train

    settings = settings_for(ctx, "F-Oracle")
    count = int(settings["intended_policies"])
    epochs = int(settings["training_episodes"])
    if count < 1 or epochs <= settings["window"]:
        raise ValueError("F-Oracle needs policies and enough actual training epochs")
    if settings["trend_profile"] != "paper_algorithm_3":
        raise ValueError("Only the declared paper Algorithm 3 profile is implemented")
    trials = []
    for trial in range(count):
        key = f"foracle/policy_{trial:02d}"
        saved = ctx.load(key + "/completed")
        if saved is not None:
            trials.append(saved)
            continue
        rng = np.random.default_rng(block_seed(ctx, f"F-Oracle/policy/{trial}"))
        intended = rng.integers(6, size=500)
        membership, reward = fuzzy_reward_policy(
            intended, settings["reward_match"], settings["reward_other"])
        ctx.save(key + "/intended_policy", {
            "actions": intended.tolist(), "membership": membership.tolist(),
            "reward_policy": reward, "reference_state_domain": list(range(500)),
            "mapping": "exact categorical membership", "reward_ceiling": settings["reward_match"],
        })
        state = train(
            ctx, key + "/training",
            config={"episodes": epochs, "epsilon_decay_episodes": int(settings["epsilon_decay_episodes"])},
            seed=block_seed(ctx, f"F-Oracle/training/{trial}"),
            mutation=condition_mutation(ctx), reward_policy=reward,
        )
        records = state["_records"]
        if len(records) != epochs or any(not r.get("trajectory") for r in records):
            raise ValueError("F-Oracle needs the complete ordered learning traces")
        before, cpu = perf_counter(), process_time()
        series = policy_compliance(records, membership, settings["state_membership_threshold"])
        trend = fuzzy_trend(series, int(settings["window"]), settings["convergence_tolerance"])
        ctx.note_cost(key + "/analysis", "native_oracle_analysis", perf_counter() - before,
                      process_time() - cpu, {"training_epochs": len(series)})
        evaluation_ids = []
        for i, start in enumerate(rng.choice(ctx.valid_states, int(settings["evaluation_starts"]), replace=True)):
            result = ctx.evaluate(
                key + f"/trained/{i:04d}", int(start), q=state["q"],
                role="reward_variant_trained_policy_evaluation",
                metadata={"reward_policy_trial": trial, "training_id": state["_training_id"],
                          "evaluation_reward": "original Taxi reward", "native_evidence": False},
            )
            evaluation_ids.append(result["episode_id"])
        trial_result = {
            "trial": trial, "training_id": state["_training_id"],
            "training_directory": state.get("_directory"),
            "intended_policy_sha256": digest(intended.tolist()), "compliance": series,
            "training_epochs": len(records), "training_steps": sum(r["steps"] for r in records),
            "trend": trend, "trained_evaluation_episode_ids": evaluation_ids,
            "mutation": state.get("_mutation"),
        }
        ctx.decision(key + "/trend", {
            "claim": "learning_compliance_trend_under_intended_reward_policy",
            "unit": "reward_policy_training_trial", "native_alarm": not trend["passes"],
            "framework": "F-Oracle", "evidence_episode_ids": [],
            "training_id": state["_training_id"], "training_directory": state.get("_directory"),
            "training_episode_indices": [0, epochs - 1], "trend": trend,
            "task_failure_claim": False, "intervention_scope": "learning_program_operator",
        })
        ctx.save(key + "/completed", trial_result)
        trials.append(trial_result)
    fraction = float(np.mean([t["trend"]["passes"] for t in trials]))
    result = {
        "framework": "F-Oracle", "variant": "paper_algorithms_1_3_discrete_Taxi",
        "run": int(ctx.run), "condition": ctx.condition,
        "claim": "learning_program_conforms_to_reward_policy_trend_heuristics",
        "unit": "learning_program_test", "native_alarm": fraction < settings["oracle_threshold"],
        "evidence_episode_ids": [], "training_ids": [t["training_id"] for t in trials],
        "passing_policy_trials": sum(t["trend"]["passes"] for t in trials),
        "policy_trials": count, "passing_fraction": fraction,
        "threshold": settings["oracle_threshold"], "comparison": "passing_fraction >= threshold",
        "task_failure_claim": False,
        "intervention_scope": "learning_program_operator",
        "starting_point": "fresh_learner_for_each_reward_policy",
        "learning_mutation": condition_mutation(ctx),
        "published_checkpoint_retrained_or_replaced": False,
        "limitation": "The source oracle is a learning heuristic, not a proof of program correctness.",
    }
    ctx.decision("foracle/program", result)
    return result


def bdl_one_step_value(q, state, action, reward, successor, terminated, alpha, gamma):
    """Independent one-step backup-diagram interpreter for greedy Q-learning.

    The term is sample(real transition); accumulate(reward); discount(gamma);
    estimate(greedy successor); update(origin). Terminal leaves contribute zero.
    It operates on scalars and a Python action list rather than invoking the
    subject's vectorized TD target or model/planner helper.
    """
    row = [float(x) for x in q[int(successor)]]
    greedy = max(range(len(row)), key=lambda a: row[a])
    estimate = 0.0 if terminated else row[greedy]
    accumulated = fsum([float(reward), float(gamma) * estimate])
    previous = float(q[int(state)][int(action)])
    updated = fsum([(1.0 - float(alpha)) * previous, float(alpha) * accumulated])
    return float(np.asarray(updated, dtype=np.asarray(q).dtype))


def beta_hdi(successes, samples, mass=0.94):
    """Shortest posterior interval under the source's weak Beta(1, 1) prior."""
    if not 0 <= successes <= samples or samples < 1 or not 0 < mass < 1:
        raise ValueError("Invalid Bernoulli posterior data")
    a, b = successes + 1, samples - successes + 1
    upper_tail = 1 - mass

    def width(p):
        return float(beta.ppf(p + mass, a, b) - beta.ppf(p, a, b))

    fitted = minimize_scalar(width, bounds=(0.0, upper_tail), method="bounded")
    candidates = [0.0, upper_tail, float(fitted.x)]
    lower_probability = min(candidates, key=width)
    return [float(beta.ppf(lower_probability, a, b)),
            float(beta.ppf(lower_probability + mass, a, b))]


def run_fs(ctx):
    import gymnasium as gym

    from learning_support import subject_q_update
    from oracle_methods import fs_problem_checks
    from taxi_reference import reference_step
    from train_dynaq import DynaQTrainer, default_training_config

    settings = settings_for(ctx, "FS")
    rng = np.random.default_rng(block_seed(ctx, "FS/component_inputs"))
    before, cpu = perf_counter(), process_time()
    env = gym.make("Taxi-v3")
    try:
        problem_checks = fs_problem_checks(env, np.asarray(ctx.q))
    finally:
        env.close()
    for check in problem_checks:
        ctx.decision("fs/problem/" + check["property_id"], {
            **check, "claim": "formal_problem_property", "unit": "property_test",
            "native_alarm": check["status"] == "fail", "evidence_episode_ids": [],
            "source": check.get("source", "FS Section 5.1"), "task_failure_claim": False,
        })
    config = default_training_config()
    config["training_seeds"] = [block_seed(ctx, "FS/initialization")]
    trainer = DynaQTrainer(config, config["training_seeds"][0])
    try:
        initialization_ok = trainer.q.shape == (500, 6) and bool(np.all(trainer.q == 0))
    finally:
        trainer.close()
    ctx.decision("fs/initialization", {
        "framework": "FS", "claim": "Q_initialization_domain_and_zero_values",
        "unit": "property_test", "native_alarm": not initialization_ok,
        "evidence_episode_ids": [], "source": "FS Eqs.27-28", "task_failure_claim": False,
    })
    mutation = condition_mutation(ctx)
    failures = []
    cases = int(settings["update_cases"])
    for i in range(cases):
        q = rng.uniform(-100.0, 100.0, size=(500, 6)).astype(np.float32)
        state, successor = map(int, rng.integers(500, size=2))
        action = int(rng.integers(6))
        reward = float(rng.choice([-10.0, -1.0, 20.0]))
        terminated = bool(i % 2)
        alpha, gamma = float(rng.uniform(0.01, 1.0)), float(rng.uniform(0, 0.999))
        expected = bdl_one_step_value(q, state, action, reward, successor, terminated, alpha, gamma)
        for planning in (False, True):
            actual = q.copy()
            subject_q_update(actual, state, action, reward, successor, terminated, alpha, gamma,
                             mutation=mutation, planning=planning)
            changed = np.flatnonzero(actual.ravel() != q.ravel()).tolist()
            error = abs(float(actual[state, action]) - expected)
            # Scalar associativity may round by a few float32 ulps. A missing
            # discount/terminal/max operation is much larger on these inputs.
            scale = max(1.0, abs(expected), abs(float(q[state, action])),
                        abs(reward), gamma * float(np.max(np.abs(q[successor]))))
            tolerance = float(8 * np.finfo(np.float32).eps * scale)
            if error > tolerance or any(p != state * 6 + action for p in changed):
                failures.append({"case": i, "planning": planning, "state": state,
                                 "action": action, "successor": successor,
                                 "reward": reward, "terminated": terminated,
                                 "alpha": alpha, "gamma": gamma, "expected": expected,
                                 "actual": float(actual[state, action]), "absolute_error": error,
                                 "tolerance": tolerance, "changed_entries": changed})
    ctx.save("fs/backup_cases", {"cases": cases, "update_calls": 2 * cases, "violations": failures})
    ctx.decision("fs/backup_semantics", {
        "framework": "FS", "claim": "implemented_TD_backup_matches_independent_BDL_specification",
        "unit": "property_test", "native_alarm": bool(failures),
        "evidence_episode_ids": [], "source": "FS Eqs.31-32 and Section 5.2",
        "cases_checked": cases, "update_calls": 2 * cases,
        "violation_count": len(failures), "evidence_artifact": "fs/backup_cases",
        "task_failure_claim": False,
    })
    model_violations = []
    if ctx.training_state is not None:
        model = ctx.training_state
        for pair in model["observed_pairs"]:
            state, action = divmod(int(pair), 6)
            expected = reference_step(state, action)
            actual = {"next_state": model["model_next_state"][state][action],
                      "reward": model["model_reward"][state][action],
                      "terminated": model["model_terminated"][state][action]}
            if any(actual[k] != expected[k] for k in actual):
                model_violations.append({"state": state, "action": action, "observed": actual,
                                         "reference": {k: expected[k] for k in actual}})
        ctx.save("fs/learned_model_cases", {"violations": model_violations})
        ctx.decision("fs/learned_model_consistency", {
            "framework": "FS", "claim": "observed_learned_model_agrees_with_deterministic_Taxi_semantics",
            "unit": "property_test", "native_alarm": bool(model_violations),
            "evidence_episode_ids": [], "cases_checked": len(model["observed_pairs"]),
            "violation_count": len(model_violations), "evidence_artifact": "fs/learned_model_cases",
            "source": "Study MBRL extension of FS problem-specific properties",
            "variant": "FS_plus_MBRL_model_properties", "task_failure_claim": False,
        })
    ctx.note_cost("fs/formal_checks", "native_component_checks", perf_counter() - before,
                  process_time() - cpu, {"update_calls": 2 * cases,
                                        "model_entries": len(ctx.training_state["observed_pairs"])
                                        if ctx.training_state is not None else 0})

    policy_results = _check_exploration_policy(ctx, settings)
    episodes = []
    for i, start in enumerate(rng.choice(ctx.valid_states, int(settings["trained_policy_starts"]), replace=True)):
        record = ctx.evaluate(f"fs/trained_policy/{i:04d}", int(start), role="trained_policy_property_witness")
        episodes.append(record["episode_id"])
        invalid = [t for t in record["trajectory"] if not 0 <= int(t["action"]) < 6]
        ctx.decision(f"fs/action_domain/{i:04d}", {
            "framework": "FS", "claim": "trained_policy_action_domain",
            "unit": "policy_property_witness", "native_alarm": bool(invalid),
            "evidence_episode_ids": [record["episode_id"]], "source": "FS Eq.29",
            "task_failure_claim": False,
        })
    return {"framework": "FS", "status": "complete", "update_cases": cases,
            "backup_violations": len(failures), "model_violations": len(model_violations),
            "policy_property_results": policy_results,
            "trained_policy_evidence": episodes,
            "native_unit": "property_test", "variant": "finite_Taxi_BDL_and_MBRL_properties"}


def _check_exploration_policy(ctx, settings):
    from learning_support import select_action

    before, cpu = perf_counter(), process_time()
    rng = np.random.default_rng(block_seed(ctx, "FS/policy_selection"))
    epsilon, n = float(settings["epsilon"]), int(settings["policy_samples"])
    if not 0 < epsilon < 1 or n < 1:
        raise ValueError("FS policy-distribution check needs 0 < epsilon < 1 and samples")
    q = np.asarray(ctx.q)
    expected = epsilon * (5 / 6)
    results = []
    for i, state in enumerate(rng.choice(ctx.valid_states, int(settings["policy_cases"]), replace=False)):
        greedy = int(np.argmax(q[int(state)]))
        actions = [int(select_action(q, int(state), epsilon, rng)) for _ in range(n)]
        wrong_domain = any(not 0 <= a < 6 for a in actions)
        non_greedy = sum(a != greedy for a in actions)
        interval = beta_hdi(non_greedy, n, float(settings["posterior_mass"]))
        radius = float(settings["policy_equivalence_radius"])
        within = interval[0] >= max(0.0, expected - radius) and interval[1] <= min(1.0, expected + radius)
        contains = interval[0] <= expected <= interval[1]
        # The paper asks for concentrated posterior mass in a small interval
        # around the expected probability. A point lying barely outside an HDI
        # is retained as diagnostics, not confused with a material discrepancy.
        passes = within and not wrong_domain
        result = {"framework": "FS", "claim": "epsilon_greedy_selection_distribution",
                  "unit": "policy_distribution_test", "native_alarm": not passes,
                  "evidence_episode_ids": [], "source": "FS Eq.30 and Bayesian policy test",
                  "state": int(state), "epsilon": epsilon, "samples": n,
                  "non_greedy_count": non_greedy, "expected_probability": expected,
                  "posterior_HDI": interval, "posterior_mass": settings["posterior_mass"],
                  "equivalence_radius": radius, "expected_point_inside_HDI": contains,
                  "domain_violation": wrong_domain, "task_failure_claim": False,
                  "decision_rule": "HDI contained in prespecified probability-equivalence interval"}
        ctx.decision(f"fs/policy_distribution/{i:02d}", result)
        results.append(result)
    ctx.note_cost("fs/policy_distribution", "native_component_checks", perf_counter() - before,
                  process_time() - cpu, {"policy_samples": len(results) * n})
    return results


def run_alphatest(ctx):
    from alpha_taxi import run_alphatest as run
    return run(ctx)


def run_rlmutation(ctx):
    from mutation_taxi import run_rlmutation as run
    return run(ctx)


def run_muprl(ctx):
    from mutation_taxi import run_muprl as run
    return run(ctx)


def finalize_learning_assays(rows, required_runs=10):
    from mutation_taxi import finalize_learning_assays as finalize
    return finalize(rows, required_runs=required_runs)
