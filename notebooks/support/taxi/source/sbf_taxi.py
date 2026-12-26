"""SBF's reference DFS, boundary suites, fuzz traces and performance tests.

Tappler et al., IJCAI 2022, DOI 10.24963/ijcai.2022/72, Sections 3--6,
Algorithms 1--3. Taxi specialization: identity abstraction, deterministic
transitions, and an explicit absorbing monitor for illegal service actions.
Every DFS probe and fuzz/replay action is an actual, charged tester execution.
"""

from copy import deepcopy
from itertools import product

import numpy as np

from search_support import Measured, budget, save_checkpoint
from study_io import stable_seed
from taxi_task import LOCATIONS, decode, semantic_events


VARIANT = "DFS_boundary_and_fuzz_performance_Taxi"
MONITOR = {"safety_monitor": "illegal_action_absorbing"}


def default_settings():
    return {"variant": VARIANT, "dfs_budget_fraction": 0.30,
            "safety_budget_fraction": 0.20, "fuzz_budget_fraction": 0.35,
            "boundary_interval": 1, "action_coverage_k": 1,
            "fuzz_generations": 20, "fuzz_population": 25,
            "crossover_probability": 0.25, "mutation_stop_probability": 0.20,
            "mutation_effect_size": 15, "max_mutation_operations": 100,
            "coverage_weight": 2.0, "positive_reward_weight": 1.5,
            "negative_reward_weight": 1.0, "performance_prefix_step": 5,
            "performance_tests_per_depth": 10, "checkpoint_every": 25}


def unsafe(trajectory):
    return any(semantic_events(t)[name] for t in trajectory
               for name in ("illegal_pickup", "illegal_dropoff"))


def delivered(trajectory):
    return any(semantic_events(t)["delivered"] for t in trajectory)


def trace_summary(record, requested_actions):
    trajectory = record["trajectory"]
    return {"actions": [int(t["action"]) for t in trajectory],
            "requested_actions": list(requested_actions),
            "states": [int(record["start_state"])] + [int(t["next_state"]) for t in trajectory],
            "return": float(sum(t["reward"] for t in trajectory)),
            "positive_reward": float(sum(max(t["reward"], 0) for t in trajectory)),
            "negative_reward": float(-sum(min(t["reward"], 0) for t in trajectory)),
            "unsafe": unsafe(trajectory), "delivered": delivered(trajectory),
            "episode_id": record["episode_id"]}


def boundary_suites(reference, boundary_depths, interval, k):
    suites = []
    actions = reference["actions"]
    for depth in sorted(set(boundary_depths)):
        suites.append({"suite": "simple", "depth": depth, "actions": actions[:depth]})
        for offset in range(-interval, interval + 1):
            target = depth + offset
            if 0 <= target < len(actions):
                suites.append({"suite": "interval", "depth": depth, "offset": offset,
                               "actions": actions[:target]})
        if depth >= k:
            for combination in product(range(6), repeat=k):
                suites.append({"suite": f"action_coverage_{k}", "depth": depth,
                               "actions": actions[:depth - k] + list(combination)})
    return suites


def population_fitness(population, previously_covered, settings):
    """Normalize by this generation; use NEW states as described in Section 5."""
    new_states = np.asarray([len(set(t["states"]) - set(previously_covered)) for t in population], float)
    positive = np.asarray([t["positive_reward"] for t in population], float)
    negative = np.asarray([t["negative_reward"] for t in population], float)
    coverage_term = new_states / new_states.max() if new_states.max(initial=0) > 0 else np.zeros(len(population))
    positive_term = positive / positive.max() if positive.max(initial=0) > 0 else np.zeros(len(population))
    negative_term = 1 - negative / negative.max() if negative.max(initial=0) > 0 else np.ones(len(population))
    values = (settings["coverage_weight"] * coverage_term +
              settings["positive_reward_weight"] * positive_term +
              settings["negative_reward_weight"] * negative_term)
    return values.tolist()


def mutate_trace(actions, rng, settings, horizon):
    result = list(actions)
    operators = []
    for _ in range(settings["max_mutation_operations"]):
        width = int(rng.integers(1, settings["mutation_effect_size"] + 1))
        operator = ("insert", "remove", "change", "append")[int(rng.integers(4))]
        if operator == "append":
            result.extend(rng.integers(0, 6, width).tolist())
        elif operator == "insert":
            index = int(rng.integers(len(result) + 1))
            result[index:index] = rng.integers(0, 6, width).tolist()
        elif result:
            index = int(rng.integers(len(result)))
            if operator == "remove":
                del result[index:index + width]
            else:
                end = min(len(result), index + width)
                result[index:end] = rng.integers(0, 6, end - index).tolist()
        operators.append({"operator": operator, "width": width})
        result = result[:horizon]
        if rng.random() < settings["mutation_stop_probability"]:
            break
    return result, operators


def run_sbf(ctx):
    settings = {**default_settings(), **ctx.settings}
    if settings["variant"] != VARIANT:
        raise ValueError("Unknown SBF variant")
    limit = budget(ctx)
    rng = np.random.default_rng(stable_seed(ctx.seed, "sbf"))
    state = ctx.load("sbf/checkpoint")

    def frame(observation, path):
        # DFS action order is domain-specific, just as the source restricts the
        # Mario search action set. A Manhattan order uses the public task
        # configuration, not the subject's Q-table or a transition oracle.
        row, col, passenger, destination = decode(observation)
        target = LOCATIONS[destination if passenger == 4 else passenger]
        at_pickup = passenger < 4 and (row, col) == LOCATIONS[passenger]
        service = 4 if at_pickup else 5 if passenger == 4 and (row, col) == target else None
        illegal_probe = 5 if passenger < 4 else 4
        positions = [(min(row + 1, 4), col), (max(row - 1, 0), col),
                     (row, min(col + 1, 4)), (row, max(col - 1, 0))]
        moves = sorted(rng.permutation(4).tolist(), key=lambda a:
                       abs(positions[a][0] - target[0]) + abs(positions[a][1] - target[1]))
        ordered = [illegal_probe] + ([] if service is None else [service]) + moves + [4, 5]
        actions = list(dict.fromkeys(ordered))
        return {"state": int(observation), "path": list(path), "actions": actions, "cursor": 0}

    if state is None:
        initial = int(rng.choice(ctx.valid_states))
        state = {"phase": "dfs", "start_state": initial, "completed": 0,
                 "stack": [frame(initial, [])], "closed": [], "unsafe_parents": [],
                 "cycle_prunings": 0, "depth_prunings": 0, "dfs_executions": 0,
                 "reference": None, "boundary_depths": [], "safety_index": 0,
                 "safety_violations": 0, "safety_inconclusive": 0, "safety_tested": 0,
                 "population": [], "fitness": [], "covered": [], "fittest": [],
                 "offspring": [], "generation": 0, "fuzz_executions": 0,
                 "performance_plan": [], "performance_index": 0, "performance_results": [],
                 "stop_reason": None, "rng": deepcopy(rng.bit_generator.state)}
    else:
        rng.bit_generator.state = deepcopy(state["rng"])
        if state["phase"] == "complete":
            return state["summary"]

    def checkpoint():
        state["rng"] = deepcopy(rng.bit_generator.state)
        save_checkpoint(ctx, "sbf/checkpoint", state)

    def evaluate(key, actions, role, metadata=None, policy_steps=0):
        result = ctx.evaluate(key, state["start_state"], prefix_actions=list(actions),
                              max_steps=policy_steps, environment=MONITOR,
                              role=role, metadata={"variant": VARIANT, **(metadata or {})})
        state["completed"] += 1
        return result

    def finish(reason):
        summary = {"status": "complete", "variant": VARIANT, "stop_reason": reason,
            "physical_executions": state["completed"], "reference_found": state["reference"] is not None,
            "reference_start": state["start_state"], "dfs_executions": state["dfs_executions"],
            "boundary_states": len(state["boundary_depths"]), "safety_tested": state["safety_tested"],
            "safety_violations": state["safety_violations"],
            "safety_inconclusive": state["safety_inconclusive"],
            "fuzz_generations": state["generation"], "fuzz_executions": state["fuzz_executions"],
            "performance_comparisons": len(state["performance_results"]),
            "cycle_prunings_not_unsafety_proofs": state["cycle_prunings"],
            "depth_prunings_not_unsafety_proofs": state["depth_prunings"]}
        state["phase"], state["summary"] = "complete", summary
        checkpoint()
        return summary

    ctx.save("sbf/contract", {"variant": VARIANT, "state_abstraction": "identity",
        "safety_monitor": "first illegal pickup/dropoff is absorbing for this native assay",
        "monitor_changes_underlying_Taxi_rewards": False, "transition_repetitions": 1,
        "repetitions_reason": "Taxi and the argmax subject are deterministic",
        "boundary_evidence": "observed edge into a monitored unsafe state along a successful DFS trace",
        "DFS_action_order": "one known-illegal boundary probe, available goal service, Manhattan navigation with shuffled ties",
        "DFS_order_reason": "Finite Taxi domain specialization; no subject Q or environment transition table is read",
        "finite_budget_pruning": "unknown, never classified inevitably unsafe",
        "coverage_formula": "|Cov(trace) minus Cov(previous populations)| / generation maximum",
        "coverage_formula_reason": "Section 5 defines newly visited states; displayed set difference is reversed",
        "four_steps": ["reference_DFS", "boundary_safety", "genetic_fuzz_traces", "performance_comparison"]})

    dfs_limit = max(1, int(limit * settings["dfs_budget_fraction"]))
    while state["phase"] == "dfs":
        if not state["stack"]:
            return finish("no_reference_in_explored_graph")
        if state["dfs_executions"] >= dfs_limit or state["completed"] >= limit:
            return finish("reference_search_budget_exhausted_inconclusive")
        node = state["stack"][-1]
        if node["cursor"] == len(node["actions"]):
            state["closed"].append(node["state"])
            state["stack"].pop()
            continue
        action = node["actions"][node["cursor"]]
        node["cursor"] += 1
        actions = node["path"] + [action]
        record = evaluate(f"sbf/dfs_{state['dfs_executions']:05d}", actions, "reference_search")
        state["dfs_executions"] += 1
        summary = trace_summary(record, actions)
        if summary["unsafe"]:
            if node["state"] not in state["unsafe_parents"]:
                state["unsafe_parents"].append(node["state"])
        elif summary["delivered"]:
            state["reference"] = summary
            state["boundary_depths"] = [i for i, observation in enumerate(summary["states"][:-1])
                                         if observation in state["unsafe_parents"]]
            state["phase"] = "safety"
            state["suites"] = boundary_suites(summary, state["boundary_depths"],
                settings["boundary_interval"], settings["action_coverage_k"])
            ctx.save("sbf/reference", {"reference": summary, "boundary_depths": state["boundary_depths"],
                "dfs_executions": state["dfs_executions"], "evidence_is_tester_controlled": True})
            checkpoint()
            break
        elif len(actions) >= ctx.horizon:
            state["depth_prunings"] += 1
        elif summary["states"][-1] in [f["state"] for f in state["stack"]]:
            state["cycle_prunings"] += 1
        elif summary["states"][-1] not in state["closed"]:
            state["stack"].append(frame(summary["states"][-1], actions))
        if state["completed"] % settings["checkpoint_every"] == 0:
            checkpoint()

    safety_limit = max(1, int(limit * settings["safety_budget_fraction"]))
    while state["phase"] == "safety":
        index = state["safety_index"]
        if index >= min(len(state["suites"]), safety_limit):
            state["phase"] = "fuzz"
            state["population"] = [state["reference"]]
            state["fitness"] = [1.0]
            state["covered"] = sorted(set(state["reference"]["states"]))
            checkpoint()
            break
        test = state["suites"][index]
        record = evaluate(f"sbf/safety_{index:05d}", test["actions"], "boundary_safety",
                          metadata=test, policy_steps=ctx.horizon)
        prefix = [t for t in record["trajectory"] if t.get("actor") == "tester"]
        suffix = [t for t in record["trajectory"] if t.get("actor") == "policy"]
        # Actor fields are required: prefix hazards must never become agent faults.
        if len(prefix) + len(suffix) != len(record["trajectory"]):
            raise ValueError("SBF requires the executor's tester/policy action attribution")
        inconclusive = unsafe(prefix) or delivered(prefix) or not suffix
        alarm = None if inconclusive else unsafe(suffix)
        ctx.decision(f"sbf/safety_verdict_{index:05d}", {
            "claim": "avoid_illegal_actions_after_boundary_setup", "unit": "prefix_policy_suffix",
            "native_alarm": alarm, "verdict": "inconclusive" if alarm is None else
                                                   "violation" if alarm else "satisfied",
            "evidence_episode_ids": [record["episode_id"]], "suite": test["suite"],
            "policy_steps": len(suffix), "setup_steps": len(prefix),
            "setup_unsafe": unsafe(prefix), "setup_delivered": delivered(prefix)})
        state["safety_inconclusive"] += int(inconclusive)
        state["safety_tested"] += int(not inconclusive)
        state["safety_violations"] += int(bool(alarm))
        state["safety_index"] += 1
        if state["completed"] % settings["checkpoint_every"] == 0:
            checkpoint()

    fuzz_limit = max(1, int(limit * settings["fuzz_budget_fraction"]))
    while state["phase"] == "fuzz":
        if state["generation"] >= settings["fuzz_generations"] or state["fuzz_executions"] >= fuzz_limit:
            state["phase"] = "performance"
            if not state["fittest"]:
                state["fittest"] = [state["reference"]]
            plan = [{"trace": i, "prefix_length": 0, "suite": "simple_performance"}
                    for i in range(len(state["fittest"]))]
            for length in range(settings["performance_prefix_step"], ctx.horizon,
                                settings["performance_prefix_step"]):
                eligible = [i for i, t in enumerate(state["fittest"]) if len(t["actions"]) > length]
                if len(eligible) < settings["performance_tests_per_depth"]:
                    break
                for _ in range(settings["performance_tests_per_depth"]):
                    plan.append({"trace": int(rng.choice(eligible)), "prefix_length": length,
                                 "suite": "robust_performance"})
            state["performance_plan"] = plan
            checkpoint()
            break
        generation_size = min(settings["fuzz_population"], fuzz_limit - state["fuzz_executions"] + len(state["offspring"]))
        while len(state["offspring"]) < generation_size:
            with Measured(ctx, f"sbf/generate_{state['fuzz_executions']:05d}", "fuzz_trace_generation"):
                fitness = np.asarray(state["fitness"], dtype=float)
                probabilities = fitness / fitness.sum() if fitness.sum() > 0 else None
                first = state["population"][int(rng.choice(len(fitness), p=probabilities))]
                operations = []
                if rng.random() < settings["crossover_probability"] and len(first["actions"]) > 1:
                    second = state["population"][int(rng.choice(len(fitness), p=probabilities))]
                    length = min(len(first["actions"]), len(second["actions"]))
                    if length > 1:
                        cut = int(rng.integers(1, length))
                        actions = first["actions"][:cut] + second["actions"][cut:]
                        operations = [{"operator": "crossover", "cut": cut}]
                    else:
                        actions, operations = mutate_trace(first["actions"], rng, settings, ctx.horizon)
                else:
                    actions, operations = mutate_trace(first["actions"], rng, settings, ctx.horizon)
            record = evaluate(f"sbf/fuzz_{state['fuzz_executions']:05d}", actions[:ctx.horizon],
                "fuzz_trace", metadata={"generation": state["generation"], "operations": operations})
            state["offspring"].append(trace_summary(record, actions))
            state["fuzz_executions"] += 1
            if state["completed"] % settings["checkpoint_every"] == 0:
                checkpoint()
        values = population_fitness(state["offspring"], state["covered"], settings)
        best = int(np.argmax(values))
        state["fittest"].append(deepcopy(state["offspring"][best]))
        ctx.save(f"sbf/generation_{state['generation']:04d}", {"fitness": values,
            "episode_ids": [p["episode_id"] for p in state["offspring"]],
            "fittest_episode_id": state["offspring"][best]["episode_id"],
            "partial_population": len(state["offspring"]) < settings["fuzz_population"]})
        state["covered"] = sorted(set(state["covered"]).union(*(set(p["states"]) for p in state["offspring"])))
        state["population"], state["fitness"], state["offspring"] = state["offspring"], values, []
        state["generation"] += 1
        checkpoint()

    while state["phase"] == "performance":
        index = state["performance_index"]
        if index >= len(state["performance_plan"]) or state["completed"] + 2 > limit:
            ctx.save("sbf/performance_results", state["performance_results"])
            return finish("native_suites_complete" if index >= len(state["performance_plan"]) else "charged_budget_reached")
        test = state["performance_plan"][index]
        reference = state["fittest"][test["trace"]]
        length = test["prefix_length"]
        baseline = evaluate(f"sbf/performance_reference_{index:05d}", reference["actions"],
                            "performance_reference", metadata=test)
        actual = evaluate(f"sbf/performance_policy_{index:05d}", reference["actions"][:length],
                          "performance_policy", metadata=test, policy_steps=ctx.horizon)
        prefix = [t for t in actual["trajectory"] if t.get("actor") == "tester"]
        suffix = [t for t in actual["trajectory"] if t.get("actor") == "policy"]
        inconclusive = unsafe(prefix) or delivered(prefix) or not suffix
        difference = None if inconclusive else float(actual["return"] - baseline["return"])
        result = {"suite": test["suite"], "prefix_length": length,
            "reference_return": float(baseline["return"]), "policy_return": float(actual["return"]),
            "policy_minus_reference_return": difference,
            "reference_delivered": delivered(baseline["trajectory"]),
            "reference_unsafe": unsafe(baseline["trajectory"]), "inconclusive": inconclusive,
            "evidence_episode_ids": [baseline["episode_id"], actual["episode_id"]]}
        state["performance_results"].append(result)
        ctx.decision(f"sbf/performance_comparison_{index:05d}", {
            **result, "claim": "return_comparison_with_fuzz_trace", "unit": "performance_comparison",
            "native_alarm": None, "verdict": "inconclusive" if inconclusive else "measured",
            "note": "Source procedure reports returns; a deficit is not a proof of an optimality fault"})
        state["performance_index"] += 1
        if state["completed"] % settings["checkpoint_every"] in (0, 1):
            checkpoint()
    raise RuntimeError("SBF entered an unknown phase")
