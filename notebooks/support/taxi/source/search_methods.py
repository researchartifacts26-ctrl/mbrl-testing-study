"""Taxi input generators with one explicit policy execution per requested case.

QD follows Mazouni et al. (AST 2024), Algorithm 1 and Section 5.
MDPFuzz follows Pang et al. (ISSTA 2022), Algorithms 1--3 and the
DynEM supplement, informed by Mazouni et al. (ISSTA 2024).
See docs/search_methods.md for the Taxi and budget adaptations.
"""

from copy import deepcopy
import math

import numpy as np


def decode_state(state):
    state = int(state)
    if not 0 <= state < 500:
        raise ValueError("Taxi state must be between 0 and 499")
    destination = state % 4
    state //= 4
    passenger = state % 5
    state //= 5
    return [state // 5, state % 5, passenger, destination]


def encode_state(values):
    row, column, passenger, destination = values
    return ((row * 5 + column) * 5 + passenger) * 4 + destination


def state_vector(state):
    """Position scaled to [0, 1]; passenger and destination are categorical."""
    row, column, passenger, destination = decode_state(state)
    vector = np.zeros(11, dtype=np.float64)
    vector[:2] = [row / 4.0, column / 4.0]
    vector[2 + passenger] = 1.0
    vector[7 + destination] = 1.0
    return vector


def mutation_neighbors(state, valid_states):
    """Local position changes or a different category; exactly one field changes."""
    values = decode_state(state)
    candidates = []
    for dimension, upper in enumerate([4, 4, 4, 3]):
        choices = ([values[dimension] - 1, values[dimension] + 1]
                   if dimension < 2 else range(upper + 1))
        for value in choices:
            if not 0 <= value <= upper or value == values[dimension]:
                continue
            changed = values.copy()
            changed[dimension] = value
            candidate = encode_state(changed)
            if candidate != state and candidate in valid_states:
                candidates.append(candidate)
    return sorted(set(candidates))


def positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


class InputSearch:
    name = "input_search_base"

    def __init__(self, seed, config, valid_states):
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.valid_states = sorted({int(s) for s in valid_states})
        if not self.valid_states:
            raise ValueError("The test domain is empty")
        for state in self.valid_states:
            row, column, passenger, destination = decode_state(state)
            if passenger == 4 or passenger == destination:
                raise ValueError("This comparison uses Taxi's 300 default reset states")
        self.valid_set = set(self.valid_states)
        self.settings = {
            "budget": positive_integer(config.get("budget", 1500), "budget"),
            "horizon": positive_integer(config.get("horizon", 200), "horizon"),
        }
        self.completed = 0
        self.pending = None

    def next_case(self):
        if self.pending is not None:
            return deepcopy(self.pending)
        if self.completed >= self.settings["budget"]:
            return None
        self.pending = self._choose_case()
        return deepcopy(self.pending)

    def _choose_case(self):
        return {
            "start_state": int(self.rng.choice(self.valid_states)),
            "role": "native_initialization",
            "metadata": {},
        }

    def _check_record(self, record):
        if self.pending is None:
            raise ValueError("observe() needs an outstanding next_case()")
        if record["start_state"] != self.pending["start_state"]:
            raise ValueError("The executed state differs from the requested state")
        if not math.isfinite(float(record["return"])):
            raise ValueError("Episode return is not finite")

    def observe(self, record):
        self._check_record(record)
        record["method_feedback"] = {}
        self.completed += 1
        self.pending = None

    def state_dict(self):
        return {
            "version": 1,
            "method": self.name,
            "seed": self.seed,
            "settings": deepcopy(self.settings),
            "valid_states": self.valid_states.copy(),
            "completed": self.completed,
            "pending": deepcopy(self.pending),
            "rng_state": deepcopy(self.rng.bit_generator.state),
        }

    def load_state(self, state):
        expected = (1, self.name, self.seed, self.settings, self.valid_states)
        actual = tuple(state.get(key) for key in
                       ["version", "method", "seed", "settings", "valid_states"])
        if actual != expected:
            raise ValueError("Method checkpoint does not match this run")
        if not 0 <= state["completed"] <= self.settings["budget"]:
            raise ValueError("Invalid completed-execution count")
        self.completed = int(state["completed"])
        self.pending = deepcopy(state["pending"])
        self.rng.bit_generator.state = deepcopy(state["rng_state"])

    def _mutate(self, state):
        candidates = mutation_neighbors(state, self.valid_set)
        if not candidates:
            raise ValueError("No nonzero valid local mutation exists for this input")
        return int(self.rng.choice(candidates))


class MapElites(InputSearch):
    name = "QD-Testing"

    def __init__(self, seed, config, valid_states):
        super().__init__(seed, config, valid_states)
        self.settings.update({
            "init_budget": positive_integer(config.get("init_budget", 300), "init_budget"),
            "bins": positive_integer(config.get("qd_bins", 50), "qd_bins"),
        })
        if self.settings["init_budget"] > self.settings["budget"]:
            raise ValueError("Initialization exceeds the total execution budget")
        self.archive = {}

    def _choose_case(self):
        if self.completed < self.settings["init_budget"]:
            return {
                "start_state": int(self.rng.choice(self.valid_states)),
                "role": "archive_initialization",
                "metadata": {},
            }
        key = str(self.rng.choice(sorted(self.archive)))
        elite = self.archive[key]
        return {
            "start_state": self._mutate(elite["start_state"]),
            "role": "archive_mutation",
            "metadata": {"parent_state": elite["start_state"],
                         "parent_episode_id": elite["episode_id"], "parent_niche": key},
        }

    def _bin(self, count):
        if count is None:
            return self.settings["bins"]
        if not 1 <= count <= self.settings["horizon"]:
            raise ValueError("Observed descriptor is outside the episode horizon")
        return min(self.settings["bins"] - 1,
                   (int(count) - 1) * self.settings["bins"] // self.settings["horizon"])

    def observe(self, record):
        self._check_record(record)
        pickup = record["pickup_step"]
        after_pickup = record["steps_after_pickup"] if record["delivered"] else None
        if record["delivered"] and (pickup is None or after_pickup is None):
            raise ValueError("A delivered default-state episode needs both descriptor counts")
        bins = [self._bin(pickup), self._bin(after_pickup)]
        key = ",".join(map(str, bins))
        old = self.archive.get(key)
        replace = old is None or record["return"] < old["return"]
        if replace:
            self.archive[key] = {
                "start_state": int(record["start_state"]),
                "return": float(record["return"]),
                "episode_id": record["episode_id"],
                "descriptor": [pickup, after_pickup],
                "source_qd_violation": bool(record["source_qd_violation"]),
                "common_failure": bool(record["failure"]),
            }
        record["method_feedback"] = {
            "descriptor": [pickup, after_pickup], "descriptor_bins": bins,
            "archive_replaced": bool(replace), "archive_size": len(self.archive),
            "source_qd_violation": bool(record["source_qd_violation"]),
        }
        self.completed += 1
        self.pending = None

    def state_dict(self):
        state = super().state_dict()
        state["archive"] = deepcopy(self.archive)
        return state

    def load_state(self, state):
        super().load_state(state)
        self.archive = deepcopy(state["archive"])


class OnlineGaussianMixture:
    """Online EM with normalized responsibilities and weighted sufficient statistics."""

    def __init__(self, means, gamma, covariance_floor):
        means = np.asarray(means, dtype=np.float64)
        if means.ndim != 2 or not np.isfinite(means).all():
            raise ValueError("Mixture means must be a finite matrix")
        self.gamma = float(gamma)
        self.covariance_floor = float(covariance_floor)
        if not 0 < self.gamma < 1 or not 0 < self.covariance_floor <= 1:
            raise ValueError("Invalid online-EM update rate or covariance floor")
        self.weights = np.full(len(means), 1.0 / len(means))
        self.first = self.weights[:, None] * means
        self.second = self.weights[:, None, None] * (
            np.einsum("ki,kj->kij", means, means) + np.eye(means.shape[1]))
        self.updates = 0
        self._refresh()

    def _refresh(self):
        if not np.isfinite(self.weights).all() or np.any(self.weights <= 0):
            raise ValueError("Mixture weights must be finite and strictly positive")
        self.means = self.first / self.weights[:, None]
        covariance = self.second / self.weights[:, None, None]
        covariance -= np.einsum("ki,kj->kij", self.means, self.means)
        covariance = (covariance + covariance.swapaxes(-1, -2)) / 2
        values, vectors = np.linalg.eigh(covariance)
        values = np.maximum(values, self.covariance_floor)
        self.precisions = np.einsum("kij,kj,klj->kil", vectors, 1.0 / values, vectors)
        self.log_normalizers = (-0.5 * (self.means.shape[1] * math.log(2 * math.pi)
                                       + np.log(values).sum(axis=1)))

    def log_components(self, points):
        points = np.atleast_2d(np.asarray(points, dtype=np.float64))
        if points.shape[1] != self.means.shape[1] or not np.isfinite(points).all():
            raise ValueError("Invalid input to mixture density")
        residual = points[:, None, :] - self.means[None, :, :]
        squared = np.einsum("nki,kij,nkj->nk", residual, self.precisions, residual)
        return np.log(self.weights)[None, :] + self.log_normalizers[None, :] - 0.5 * squared

    def log_density(self, points):
        components = self.log_components(points)
        maximum = components.max(axis=1)
        return maximum + np.log(np.exp(components - maximum[:, None]).sum(axis=1))

    def update(self, points):
        for point in np.asarray(points, dtype=np.float64):
            log_values = self.log_components(point)[0]
            responsibilities = np.exp(log_values - log_values.max())
            responsibilities /= responsibilities.sum()
            rate = self.gamma
            self.weights = (1 - rate) * self.weights + rate * responsibilities
            self.first = (1 - rate) * self.first + rate * responsibilities[:, None] * point
            self.second = ((1 - rate) * self.second
                           + rate * responsibilities[:, None, None] * np.outer(point, point))
            self.updates += 1
            self._refresh()

    def state_dict(self):
        return {
            "gamma": self.gamma, "covariance_floor": self.covariance_floor,
            "weights": self.weights.tolist(), "first": self.first.tolist(),
            "second": self.second.tolist(), "updates": self.updates,
        }

    def load_state(self, state):
        if (state["gamma"], state["covariance_floor"]) != (self.gamma, self.covariance_floor):
            raise ValueError("Mixture configuration changed")
        weights = np.asarray(state["weights"], dtype=np.float64)
        first = np.asarray(state["first"], dtype=np.float64)
        second = np.asarray(state["second"], dtype=np.float64)
        if (weights.shape, first.shape, second.shape) != (
                self.weights.shape, self.first.shape, self.second.shape):
            raise ValueError("Mixture checkpoint dimensions changed")
        if not np.isfinite(first).all() or not np.isfinite(second).all():
            raise ValueError("Mixture checkpoint has nonfinite sufficient statistics")
        if not math.isclose(float(weights.sum()), 1.0, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError("Mixture weights do not sum to one")
        self.weights, self.first, self.second = weights, first, second
        self.updates = int(state["updates"])
        self._refresh()


def sequence_log_density(states, single_model, pair_model):
    """log p(s0) + sum(log p(st,st+1) - log p(st)); densities are not capped at one."""
    states = np.asarray(states, dtype=np.float64)
    if len(states) < 2:
        raise ValueError("Trajectory density needs an initial state and at least one transition")
    pairs = np.concatenate([states[:-1], states[1:]], axis=1)
    single = single_model.log_density(states[:-1])
    joint = pair_model.log_density(pairs)
    value = float(single[0] + np.sum(joint - single))
    if not math.isfinite(value):
        raise ValueError("Trajectory log density is not finite")
    return value, pairs


class MDPFuzz(InputSearch):
    name = "MDPFuzz"

    def __init__(self, seed, config, valid_states):
        super().__init__(seed, config, valid_states)
        self.settings.update({
            "init_budget": positive_integer(config.get("init_budget", 300), "init_budget"),
            "components": positive_integer(config.get("mdpfuzz_components", 10), "components"),
            "gamma": float(config.get("mdpfuzz_gamma", 0.01)),
            "tau": float(config.get("mdpfuzz_tau", 0.01)),
            "covariance_floor": float(config.get("mdpfuzz_covariance_floor", 0.001)),
        })
        if self.settings["init_budget"] > self.settings["budget"] or self.settings["init_budget"] % 2:
            raise ValueError("MDPFuzz initialization requires an even charged budget within total budget")
        if not 0 < self.settings["tau"] < math.inf:
            raise ValueError("MDPFuzz coverage threshold must be finite and positive")
        k = self.settings["components"]
        initial_states = self.rng.choice(self.valid_states, size=k + 1)
        vectors = np.stack([state_vector(s) for s in initial_states])
        pair_vectors = np.concatenate([vectors[:-1], vectors[1:]], axis=1)
        self.single_model = OnlineGaussianMixture(
            vectors[:-1], self.settings["gamma"], self.settings["covariance_floor"])
        self.pair_model = OnlineGaussianMixture(
            pair_vectors, self.settings["gamma"], self.settings["covariance_floor"])
        self.corpus = {}
        self.probe_parent = None
        self.reported_crashes = []

    def _choose_case(self):
        if self.probe_parent is not None:
            parent = self.probe_parent
            return {
                "start_state": self._mutate(parent["start_state"]),
                "role": "sensitivity_probe",
                "metadata": {"reference_state": parent["start_state"],
                             "reference_episode_id": parent["episode_id"]},
            }
        if self.completed < self.settings["init_budget"]:
            return {
                "start_state": int(self.rng.choice(self.valid_states)),
                "role": "corpus_initialization",
                "metadata": {},
            }
        if not self.corpus:
            raise RuntimeError("MDPFuzz completed initialization without a seed corpus")
        keys = sorted(self.corpus)
        energies = np.array([self.corpus[k]["sensitivity"] for k in keys])
        probabilities = None if energies.sum() == 0 else energies / energies.sum()
        index = int(self.rng.choice(len(keys), p=probabilities))
        parent = self.corpus[keys[index]]
        return {
            "start_state": self._mutate(parent["start_state"]),
            "role": "corpus_mutation",
            "metadata": {"parent_state": parent["start_state"],
                         "parent_return": parent["return"],
                         "parent_episode_id": parent["episode_id"],
                         "parent_selection_probability": (1.0 / len(keys) if probabilities is None
                                                          else float(probabilities[index]))},
        }

    def observe(self, record):
        self._check_record(record)
        role = self.pending["role"]
        metadata = self.pending["metadata"]
        self.completed += 1
        if role == "sensitivity_probe":
            parent = self.probe_parent
            distance = float(np.linalg.norm(state_vector(record["start_state"])
                                           - state_vector(parent["start_state"])))
            if distance <= 0:
                raise ValueError("Sensitivity requires a nonzero mutation")
            sensitivity = abs(float(record["return"]) - parent["return"]) / distance
            entry = {key: value for key, value in parent.items() if key != "origin"}
            entry["sensitivity"] = sensitivity
            self.corpus[str(parent["start_state"])] = entry
            record["method_feedback"] = {
                "reference_episode_id": parent["episode_id"], "sensitivity": sensitivity,
                "perturbation_norm": distance, "retained_state": parent["start_state"],
                "corpus_size": len(self.corpus),
            }
            self.probe_parent = None
        else:
            ids = [record["start_state"]] + [t["next_state"] for t in record["trajectory"]]
            if len(record["trajectory"]) != record["steps"]:
                raise ValueError("The trajectory does not contain all executed transitions")
            states = np.stack([state_vector(s) for s in ids])
            log_density, pairs = sequence_log_density(states, self.single_model, self.pair_model)
            low_coverage = log_density < math.log(self.settings["tau"])
            if low_coverage:
                self.single_model.update(states)
                self.pair_model.update(pairs)
            lower_return = (role == "corpus_mutation"
                            and record["return"] < metadata["parent_return"])
            native_report = role == "corpus_mutation" and bool(record["failure"])
            if native_report:
                self.reported_crashes.append({
                    "episode_id": record["episode_id"], "start_state": int(record["start_state"]),
                    "scenario_id": record["scenario_id"], "oracle_version": record["oracle_version"],
                })
            eligible = (role == "corpus_initialization"
                        or (not record["failure"] and (lower_return or low_coverage)))
            can_probe = self.completed < self.settings["budget"]
            if eligible and can_probe:
                self.probe_parent = {
                    "start_state": int(record["start_state"]), "return": float(record["return"]),
                    "log_density": log_density, "episode_id": record["episode_id"], "origin": role,
                }
            record["method_feedback"] = {
                "log_density": log_density, "low_coverage": bool(low_coverage),
                "density_updated": bool(low_coverage), "lower_return": bool(lower_return),
                "eligible_for_corpus": bool(eligible),
                "sensitivity_pending": bool(eligible and can_probe),
                "unretained_at_budget": bool(eligible and not can_probe),
                "corpus_size": len(self.corpus),
                "native_crash_reported": bool(native_report),
            }
        self.pending = None

    def state_dict(self):
        state = super().state_dict()
        state.update({"corpus": deepcopy(self.corpus), "probe_parent": deepcopy(self.probe_parent),
                      "single_model": self.single_model.state_dict(),
                      "pair_model": self.pair_model.state_dict(),
                      "reported_crashes": deepcopy(self.reported_crashes)})
        return state

    def load_state(self, state):
        super().load_state(state)
        self.corpus = deepcopy(state["corpus"])
        self.probe_parent = deepcopy(state["probe_parent"])
        self.reported_crashes = deepcopy(state["reported_crashes"])
        self.single_model.load_state(state["single_model"])
        self.pair_model.load_state(state["pair_model"])


def make_method(name, seed, config, valid_states):
    methods = {"QD-Testing": MapElites, "MDPFuzz": MDPFuzz}
    if name not in methods:
        raise ValueError(f"No validated Taxi implementation is registered for {name!r}")
    return methods[name](seed, config, valid_states)
