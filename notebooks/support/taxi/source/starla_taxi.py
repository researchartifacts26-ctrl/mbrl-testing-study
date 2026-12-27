"""STARLA's Q abstraction, learned fault model, genetic search and replay.

Zolfagharian et al., TSE 2023, DOI 10.1109/TSE.2023.3269804, Sections IV.C--F.
The selected Taxi adaptation uses the real deterministic action distribution;
its certainty objective is therefore constant, explicitly reported as inactive.
Final crossover candidates must replay exactly in deterministic Taxi. No state
is forced during replay to manufacture a valid episode.
"""

from copy import deepcopy

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from search_support import (Measured, budget, diagnostic_metrics, history,
                            history_identity, native_failure, pack_array,
                            save_checkpoint, unpack_array)
from study_io import digest, stable_seed
from taxi_task import decode


VARIANT = "Q_abstraction_RF_MOSA_strict_Taxi_replay"


def default_settings():
    return {"variant": VARIANT, "initial_population": 300,
            "history_samples": 1500, "abstraction_level": 1.0,
            "forest_trees": 100, "forest_test_fraction": 0.33,
            "generations": 10, "crossover_probability": 0.75,
            "tournament_size": 10, "crossover_attempts": 50,
            "reward_threshold": 0.0, "fault_probability_threshold": 0.95,
            "certainty_threshold": 0.04, "checkpoint_every": 25}


def abstraction(q, level):
    if not np.isfinite(level) or level <= 0:
        raise ValueError("STARLA abstraction level must be positive")
    return [tuple(row) for row in np.ceil(np.asarray(q, float) / level).astype(np.int64).tolist()]


def individual(record, origin=None):
    trace = [{"state": int(t["state"]), "observation": int(t.get("observation", t["state"])),
              "action": int(t["action"]), "next_state": int(t["next_state"]),
              "reward": float(t["reward"]), "terminated": bool(t["terminated"]),
              "truncated": bool(t.get("truncated", False))}
             for t in record["trajectory"]]
    result = {"start": int(record["start_state"]), "trace": trace,
              "origins": list(origin or [record.get("episode_id", "learning_episode")]),
              "executed": True, "attack": deepcopy(record.get("attack"))}
    result["id"] = candidate_id(result)
    return result


def candidate_id(candidate):
    return digest({"start": candidate["start"], "trace": candidate["trace"],
                   "attack": candidate.get("attack")})


def features(candidates, state_classes, vocabulary):
    index = {tuple(value): i for i, value in enumerate(vocabulary)}
    result = np.zeros((len(candidates), len(index)), dtype=np.float32)
    for row, candidate in enumerate(candidates):
        for transition in candidate["trace"]:
            key = state_classes[transition.get("observation", transition["state"])]
            if key in index:
                result[row, index[key]] = 1
    return result


class SavedForest:
    """Inference from fitted sklearn trees stored as data, never loaded pickle."""
    def __init__(self, payload):
        self.features = int(payload["features"])
        self.classes = list(payload["classes"])
        self.trees = [{key: unpack_array(value) for key, value in tree.items()}
                      for tree in payload["trees"]]

    @staticmethod
    def export(model):
        trees = []
        for estimator in model.estimators_:
            tree = estimator.tree_
            values = tree.value[:, 0, :]
            values = values / values.sum(axis=1, keepdims=True)
            trees.append({"left": pack_array(tree.children_left),
                          "right": pack_array(tree.children_right),
                          "feature": pack_array(tree.feature),
                          "threshold": pack_array(tree.threshold),
                          "probability": pack_array(values)})
        return {"features": int(model.n_features_in_), "classes": model.classes_.tolist(), "trees": trees}

    def probability(self, inputs):
        inputs = np.asarray(inputs, dtype=np.float32)
        if inputs.ndim != 2 or inputs.shape[1] != self.features:
            raise ValueError("STARLA feature vocabulary changed")
        result = np.zeros(len(inputs))
        failure_index = self.classes.index(1)
        for tree in self.trees:
            nodes = np.zeros(len(inputs), dtype=np.int64)
            active = np.flatnonzero(tree["left"][nodes] != -1)
            while len(active):
                current = nodes[active]
                left = inputs[active, tree["feature"][current]] <= tree["threshold"][current]
                nodes[active] = np.where(left, tree["left"][current], tree["right"][current])
                active = active[tree["left"][nodes[active]] != -1]
            result += tree["probability"][nodes, failure_index]
        return result / len(self.trees)


def fit_forest(ctx, settings, initial_records, state_classes):
    saved = ctx.load("starla/fault_predictor")
    records = history(ctx)
    signature = history_identity(records)
    if saved is not None:
        if saved["history_sha256"] != signature:
            raise ValueError("STARLA learning history changed under this run identity")
        return SavedForest(saved["forest"]), [tuple(v) for v in saved["vocabulary"]]
    rng = np.random.default_rng(stable_seed(ctx.seed, "starla", "training_data"))
    n = min(settings["history_samples"], len(records))
    weights = np.arange(1, len(records) + 1, dtype=float)
    indices = rng.choice(len(records), size=n, replace=False, p=weights / weights.sum())
    selected = [records[i] for i in sorted(indices.tolist())] + initial_records
    candidates = [individual(r) for r in selected]
    labels = np.asarray([int(r["outcome"]["failure"]) for r in selected])
    if len(np.unique(labels)) != 2:
        raise ValueError("A real STARLA functional-fault classifier requires both observed classes")
    groups = np.asarray(sorted({c["start"] for c in candidates}))
    if len(groups) < 6:
        raise ValueError("STARLA needs multiple initial configurations for held-out diagnostics")
    rng.shuffle(groups)
    n_test = max(1, int(len(groups) * settings["forest_test_fraction"]))
    test = np.flatnonzero([c["start"] in set(groups[:n_test]) for c in candidates])
    train = np.flatnonzero([c["start"] not in set(groups[:n_test]) for c in candidates])
    if len(np.unique(labels[train])) != 2:
        raise ValueError("STARLA's training partition contains only one observed class")
    # Fit the vocabulary on the classifier's training partition; unknown abstract
    # states in diagnostic/search episodes remain absent rather than leaking data.
    vocabulary = sorted({state_classes[t.get("observation", t["state"])]
                         for i in train for t in candidates[i]["trace"]})
    x = features(candidates, state_classes, vocabulary)
    with Measured(ctx, "starla/fit_forest", "surrogate_fit"):
        model = RandomForestClassifier(n_estimators=settings["forest_trees"], class_weight="balanced",
            random_state=stable_seed(ctx.seed, "starla", "forest"), n_jobs=1)
        model.fit(x[train], labels[train])
    payload = SavedForest.export(model)
    restored = SavedForest(payload)
    if not np.allclose(restored.probability(x[test]), model.predict_proba(x[test])[:, 1], atol=1e-14):
        raise RuntimeError("Data-only Random Forest export changed prediction probabilities")
    result = {"forest": payload, "vocabulary": [list(v) for v in vocabulary],
              "history_sha256": signature, "history_indices": sorted(indices.tolist()),
              "late_history_sampling": "p(episode_i) proportional to i; paper Equation 6",
              "initial_population_episode_ids": [r["episode_id"] for r in initial_records],
              "split_unit": "initial_configuration", "train_indices": train.tolist(), "test_indices": test.tolist(),
              "train": diagnostic_metrics(labels[train], restored.probability(x[train])),
              "held_out": diagnostic_metrics(labels[test], restored.probability(x[test])),
              "training_data_provenance": getattr(ctx, "training_provenance", "recorded_DynaQ_learning_history"),
              "future_search_outcomes_used_for_training": False}
    ctx.save("starla/fault_predictor", result)
    return restored, vocabulary


def assign_fitness(population, predictor, state_classes, vocabulary, q):
    probabilities = predictor.probability(features(population, state_classes, vocabulary))
    for candidate, probability in zip(population, probabilities):
        trace = candidate["trace"]
        gaps = []
        for t in trace:
            # The real policy distribution is a point mass, not softmax(Q).
            greedy = int(np.argmax(q[t.get("observation", t["state"]) ]))
            gaps.append(1.0 if t["action"] == greedy else -1.0)
        candidate["fitness"] = [float(sum(t["reward"] for t in trace)),
                                  1 - float(probability), float(np.mean(gaps)) if gaps else 1.0]
        candidate["fault_probability"] = float(probability)


def nondominated_fronts(values):
    values = np.asarray(values, float)
    dominates = np.all(values[:, None, :] <= values[None, :, :], axis=2) & np.any(
        values[:, None, :] < values[None, :, :], axis=2)
    remaining = np.ones(len(values), bool)
    fronts = []
    while remaining.any():
        members = np.flatnonzero(remaining & ~(dominates[remaining].any(axis=0)))
        if not len(members):
            raise RuntimeError("A finite objective set must contain a nondominated front")
        fronts.append(members.tolist())
        remaining[members] = False
    return fronts


def crowding(population, indices, objectives):
    result = {i: 0.0 for i in indices}
    if len(indices) < 3:
        return {i: 1e100 for i in indices}
    for objective in objectives:
        order = sorted(indices, key=lambda i: population[i]["fitness"][objective])
        low, high = (population[order[j]]["fitness"][objective] for j in (0, -1))
        if high <= low:
            continue
        result[order[0]] = result[order[-1]] = 1e100
        for offset in range(1, len(order) - 1):
            result[order[offset]] += (population[order[offset + 1]]["fitness"][objective] -
                                      population[order[offset - 1]]["fitness"][objective]) / (high - low)
    return result


def mosa_select(population, size, objectives):
    """Preference front for each uncovered objective, then nondominated sorting."""
    if not population or not objectives:
        return deepcopy(population[:size])
    preferred = sorted({min(range(len(population)), key=lambda i: (
        population[i]["fitness"][objective], len(population[i]["trace"]), population[i]["id"]))
        for objective in objectives})
    others = [i for i in range(len(population)) if i not in preferred]
    fronts = [preferred]
    if others:
        values = [[population[i]["fitness"][j] for j in objectives] for i in others]
        fronts.extend([[others[j] for j in front] for front in nondominated_fronts(values)])
    selected = []
    for rank, front in enumerate(fronts):
        distances = crowding(population, front, objectives)
        for i in front:
            population[i]["rank"], population[i]["crowding"] = rank, distances[i]
        front = sorted(front, key=lambda i: (-distances[i], len(population[i]["trace"]), population[i]["id"]))
        selected.extend(front[:max(0, size - len(selected))])
        if len(selected) == size:
            break
    return [deepcopy(population[i]) for i in selected]


def tournament(population, rng, size):
    contenders = [population[int(i)] for i in rng.integers(len(population), size=size)]
    return min(contenders, key=lambda p: (p.get("rank", 0), -p.get("crowding", 0)))


def splice(first, second, cut_first, cut_second, horizon):
    trace = deepcopy((first["trace"][:cut_first] + second["trace"][cut_second:])[:horizon])
    overrides = {str(i): t["observation"] for i, t in enumerate(trace) if t["observation"] != t["state"]}
    candidate = {"start": first["start"], "trace": trace, "origins": first["origins"] + second["origins"],
                 "executed": False, "attack": {"kind": "observation_override", "overrides": overrides} if overrides else None}
    candidate["origins"] = sorted(set(candidate["origins"]))
    candidate["id"] = candidate_id(candidate)
    return candidate


def cross(population, rng, state_classes, settings, horizon):
    for _ in range(settings["crossover_attempts"]):
        first = tournament(population, rng, settings["tournament_size"])
        if len(first["trace"]) < 2:
            continue
        cut = int(rng.integers(1, len(first["trace"])))
        point = first["trace"][cut]
        key = state_classes[point["observation"]]
        matches = [(i, j) for i, p in enumerate(population) for j, t in enumerate(p["trace"])
                   if j > 0 and state_classes[t["observation"]] == key and t["action"] == point["action"]
                   and not (p["id"] == first["id"] and j == cut)]
        if matches:
            index, cut_other = matches[int(rng.integers(len(matches)))]
            second = population[index]
            return [splice(first, second, cut, cut_other, horizon),
                    splice(second, first, cut_other, cut, horizon)], True
    # A failed crossover is recorded as such. Retaining parents is genetic
    # reproduction, not a new test and not an invented policy execution.
    return [deepcopy(tournament(population, rng, settings["tournament_size"]))], False


def exact_replay(candidate, record):
    expected, observed = candidate["trace"], individual(record)["trace"]
    return len(expected) == len(observed) and all(a == b for a, b in zip(expected, observed))


def run_starla(ctx):
    settings = {**default_settings(), **ctx.settings}
    if settings["variant"] != VARIANT:
        raise ValueError("Unknown STARLA variant")
    limit = budget(ctx)
    if settings["initial_population"] < 2 or settings["initial_population"] >= limit:
        raise ValueError("STARLA needs an initial population plus budget for mutation/replay")
    state_classes = abstraction(ctx.q, settings["abstraction_level"])
    rng = np.random.default_rng(stable_seed(ctx.seed, "starla", "search"))
    state = ctx.load("starla/checkpoint")
    if state is not None:
        rng.bit_generator.state = deepcopy(state["rng"])
        if state["phase"] == "complete":
            return state["summary"]
    else:
        state = {"phase": "initialization", "initial_records": [], "population": [],
                 "archive": {}, "generation": 0, "physical_executions": 0,
                 "mutation_executions": 0, "crossover_attempts_failed": 0,
                 "replay_index": 0, "replay_valid": 0, "replay_faults": 0,
                 "uncovered": [0, 1], "rng": deepcopy(rng.bit_generator.state)}

    def checkpoint():
        state["rng"] = deepcopy(rng.bit_generator.state)
        save_checkpoint(ctx, "starla/checkpoint", state)

    ctx.save("starla/contract", {"variant": VARIANT,
        "state_abstraction": "per-action ceil(Q(s,a)/d), paper Equation 2",
        "classifier": "class-balanced Random Forest on abstract-state presence",
        "certainty_objective": "actual argmax policy probability gap; constant 1 on valid candidates",
        "active_search_objectives": ["low_return", "predicted_functional_fault"],
        "inactive_search_objectives": ["action_probability_uncertainty"],
        "certainty_degeneracy_reason": "Dyna-Q's identified greedy policy has a point-mass action distribution",
        "mutation": "one bounded row/column observation error at an actual policy step",
        "crossover": "shared abstract state plus selected-action agreement",
        "replay": "strict deterministic transition/observation/action/reward agreement; no forced simulator state",
        "predicted_fault_is_a_native_alarm": False})

    while state["phase"] == "initialization":
        index = len(state["initial_records"])
        if index >= settings["initial_population"]:
            state["phase"] = "search"
            checkpoint()
            break
        start = int(rng.choice(ctx.valid_states))
        record = ctx.evaluate(f"starla/initial_{index:05d}", start, role="initial_population",
                              metadata={"variant": VARIANT})
        state["initial_records"].append(record)
        state["population"].append(individual(record))
        state["physical_executions"] += 1
        native_failure(ctx, f"starla/initial_verdict_{index:05d}", record)
        if (index + 1) % settings["checkpoint_every"] == 0:
            checkpoint()

    predictor, vocabulary = fit_forest(ctx, settings, state["initial_records"], state_classes)

    def update_archive(population):
        for candidate in population:
            objectives = []
            if candidate["fitness"][0] <= settings["reward_threshold"]:
                objectives.append(0)
            if candidate["fault_probability"] >= settings["fault_probability_threshold"]:
                objectives.append(1)
            if objectives:
                state["archive"][candidate["id"]] = deepcopy(candidate)
                state["uncovered"] = [o for o in state["uncovered"] if o not in objectives]

    while state["phase"] == "search":
        with Measured(ctx, f"starla/fitness_{state['generation']:03d}", "search_fitness"):
            assign_fitness(state["population"], predictor, state_classes, vocabulary, ctx.q)
            update_archive(state["population"])
            state["population"] = mosa_select(state["population"], settings["initial_population"], state["uncovered"] or [0, 1])
        if (state["generation"] >= settings["generations"] or not state["uncovered"] or
                state["physical_executions"] >= limit):
            state["phase"] = "replay"
            state["replay_candidates"] = sorted(state["archive"].values(), key=lambda p: (p["fitness"][1], p["fitness"][0], p["id"]))
            checkpoint()
            break
        offspring = []
        generation = state["generation"]
        operation = 0
        while len(offspring) < settings["initial_population"]:
            with Measured(ctx, f"starla/operators_{generation:03d}_{operation:04d}", "genetic_operators"):
                if rng.random() < settings["crossover_probability"]:
                    children, crossed = cross(state["population"], rng, state_classes, settings, ctx.horizon)
                    state["crossover_attempts_failed"] += int(not crossed)
                else:
                    children = [deepcopy(tournament(state["population"], rng, settings["tournament_size"]))]
                mutation_requests = []
                for child in children:
                    request = None
                    if child["trace"] and rng.random() < 1 / len(child["trace"]):
                        step = int(rng.integers(len(child["trace"])))
                        field = int(rng.integers(2))
                        value = decode(child["trace"][step]["state"])[field]
                        directions = [-1, 1] if 0 < value < 4 else [1] if value == 0 else [-1]
                        request = {"kind": "observation_offset", "step": step,
                                   "field": field, "delta": int(rng.choice(directions))}
                    mutation_requests.append(request)
            for child_index, (child, request) in enumerate(zip(children, mutation_requests)):
                if len(offspring) >= settings["initial_population"]:
                    break
                if request is not None and state["physical_executions"] < limit:
                    key = f"starla/mutation_{generation:03d}_{operation:04d}_{child_index}"
                    record = ctx.evaluate(key, child["start"], role="genetic_mutation", attack=request,
                        metadata={"variant": VARIANT, "candidate_id": child["id"],
                                  "generation": generation, "mutation_is_observation_intervention": True})
                    state["physical_executions"] += 1
                    state["mutation_executions"] += 1
                    child = individual(record, origin=child["origins"] + [record["episode_id"]])
                    native_failure(ctx, key + "/verdict", record, claim="Taxi_requirement_under_declared_sensor_error")
                offspring.append(child)
            operation += 1
        with Measured(ctx, f"starla/selection_{generation:03d}", "search_fitness_and_selection"):
            assign_fitness(offspring, predictor, state_classes, vocabulary, ctx.q)
            update_archive(offspring)
            state["population"] = mosa_select(state["population"] + offspring,
                settings["initial_population"], state["uncovered"] or [0, 1])
        state["generation"] += 1
        ctx.save(f"starla/generation_{generation:03d}", {
            "population_ids": [c["id"] for c in state["population"]],
            "fitness": [c["fitness"] for c in state["population"]],
            "archive_size": len(state["archive"]), "uncovered_objectives": state["uncovered"],
            "physical_executions": state["physical_executions"],
            "synthetic_candidates_are_experimental_episodes": False})
        checkpoint()

    while state["phase"] == "replay":
        index = state["replay_index"]
        if index >= len(state["replay_candidates"]) or state["physical_executions"] >= limit:
            break
        candidate = state["replay_candidates"][index]
        record = ctx.evaluate(f"starla/archive_replay_{index:05d}", candidate["start"],
            role="archive_replay", attack=candidate.get("attack"),
            metadata={"variant": VARIANT, "candidate_id": candidate["id"],
                      "predicted_functional_fault_probability": candidate["fault_probability"]})
        state["physical_executions"] += 1
        valid = exact_replay(candidate, record)
        alarm = bool(record["outcome"].get("failure")) if valid else None
        state["replay_valid"] += int(valid)
        state["replay_faults"] += int(bool(alarm))
        ctx.decision(f"starla/archive_verdict_{index:05d}", {
            "claim": "valid_consistent_episode_exposes_functional_fault",
            "unit": "replayed_archive_candidate", "native_alarm": alarm,
            "verdict": "inconsistent_candidate" if not valid else "violation" if alarm else "satisfied",
            "evidence_episode_ids": [record["episode_id"]], "candidate_id": candidate["id"],
            "exact_replay": valid, "fault_probability": candidate["fault_probability"],
            "predicted_label_is_not_a_confirmed_failure": True})
        state["replay_index"] += 1
        if (index + 1) % settings["checkpoint_every"] == 0:
            checkpoint()
    summary = {"status": "complete", "variant": VARIANT,
        "physical_executions": state["physical_executions"], "initial_population": len(state["initial_records"]),
        "generations": state["generation"], "mutation_executions": state["mutation_executions"],
        "archive_candidates": len(state.get("replay_candidates", [])), "archive_replayed": state["replay_index"],
        "archive_valid": state["replay_valid"], "archive_faults": state["replay_faults"],
        "crossover_attempts_failed": state["crossover_attempts_failed"], "certainty_objective_inactive": True,
        "stop_reason": "charged_budget_reached" if state["physical_executions"] >= limit else "native_search_complete"}
    state["phase"], state["summary"] = "complete", summary
    checkpoint()
    return summary
