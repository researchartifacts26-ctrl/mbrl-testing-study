"""Taxi adaptation of pi-Fuzz, ISSTA 2022, Algorithms 1 and 2.

This implementation keeps the walk/pool/oracle stages separate. Every walk and
every policy evaluation is returned to the shared runner as a charged request.
It supports the paper's Basic and Extended seed-bug oracles as separate variants.

The relation is restricted to the 300 default reset states of unmodified,
deterministic Taxi-v3, a frozen greedy policy, and a horizon of at least 50.
Every such state is safely solvable: each of two routes on the connected
25-position map needs at most 24 moves, plus pickup and dropoff. Thus these
states relax one another (paper Section 6.1). This proof uses no tested-policy
outcomes. It must not be reused for changed environment dynamics.
"""

from copy import deepcopy
import math

import numpy as np


def decode_state(state):
    row, remainder = divmod(int(state), 100)
    column, remainder = divmod(remainder, 20)
    passenger, destination = divmod(remainder, 4)
    return row, column, passenger, destination


def encode_state(row, column, passenger, destination):
    return ((int(row) * 5 + int(column)) * 5 + int(passenger)) * 4 + int(destination)


def state_features(state):
    """Position scaled to [0, 1], with categorical passenger/destination."""
    row, column, passenger, destination = decode_state(state)
    features = [row / 4.0, column / 4.0] + [0.0] * 9
    features[2 + passenger] = 1.0
    features[7 + destination] = 1.0
    return np.asarray(features, dtype=float)


class PiFuzz:
    """Stateful source-algorithm adapter; no simulator is hidden inside it.

    ``observe`` requires a real ``episode_id`` assigned by the shared runner.
    ``decisions`` contains only native decisions made by the most recent
    ``observe`` call. The caller journals those decisions with that execution.
    """

    name = "pi-Fuzz"

    def __init__(self, seed, valid_states, config):
        self.valid_states = sorted(int(s) for s in valid_states)
        expected = sorted(
            encode_state(r, c, p, d)
            for r in range(5) for c in range(5)
            for p in range(4) for d in range(4) if p != d
        )
        if self.valid_states != expected:
            raise ValueError("pi-Fuzz requires the common 300-state Taxi reset domain.")
        self.valid_set = set(self.valid_states)
        budget = int(config.get("budget", 1500))
        self.config = {
            "budget": budget,
            "horizon": int(config.get("horizon", 200)),
            "pool_walks": int(config.get("pool_walks", min(300, budget // 5))),
            "walk_length": int(config.get("walk_length", 5)),
            "increase_probability": float(config.get("increase_probability", 0.8)),
            "policy_probability": float(config.get("policy_probability", 0.2)),
            "distance_threshold": float(config.get("distance_threshold", 0.25)),
            "oracle_budget": int(config.get("oracle_budget", 500)),
            "variant": config.get("variant", "basic"),
        }
        if budget < 1 or not 50 <= self.config["horizon"] <= 200:
            raise ValueError("Use a positive budget and a Taxi horizon from 50 to 200.")
        if not 0 <= self.config["pool_walks"] < budget:
            raise ValueError("Pool walks must leave at least one policy execution.")
        if not 0 <= self.config["walk_length"] <= self.config["horizon"]:
            raise ValueError("Walk length must be between zero and the horizon.")
        for key in ("increase_probability", "policy_probability"):
            if not math.isfinite(self.config[key]) or not 0 <= self.config[key] <= 1:
                raise ValueError(f"Invalid {key}.")
        if not math.isfinite(self.config["distance_threshold"]) or self.config["distance_threshold"] < 0:
            raise ValueError("Distance threshold must be finite and nonnegative.")
        if self.config["oracle_budget"] < 1 or self.config["variant"] not in {"basic", "extended"}:
            raise ValueError("Use a positive oracle budget and basic or extended variant.")

        self.rng = np.random.default_rng(seed)
        self.pool = [int(self.rng.choice(self.valid_states))]
        self.completed = 0
        self.walks_completed = 0
        self.source_index = 0
        self.source = None
        self.followups_completed = 0
        self.pending = None
        self.stop_reason = None
        self.detected_states = set()
        self.decisions = []

    def _seed(self):
        return int(self.rng.integers(0, 2**32 - 1))

    def _neighbors(self, state):
        """One small configuration change, never a chain of mutations."""
        fields = list(decode_state(state))
        neighbors = []
        for field in range(4):
            values = (fields[field] - 1, fields[field] + 1) if field < 2 else range(4)
            for value in values:
                changed = fields.copy()
                changed[field] = int(value)
                if not (0 <= changed[0] < 5 and 0 <= changed[1] < 5):
                    continue
                candidate = encode_state(*changed)
                if candidate != state and candidate in self.valid_set:
                    neighbors.append((field, candidate))
        if not neighbors:
            raise RuntimeError("No valid one-component relaxation in the declared domain.")
        return neighbors

    def next_case(self, remaining_budget=None):
        if self.pending is not None:
            return deepcopy(self.pending)
        if self.stop_reason is not None or self.completed >= self.config["budget"]:
            return None
        if remaining_budget is not None and remaining_budget <= 0:
            return None
        self.decisions = []

        if self.walks_completed < self.config["pool_walks"]:
            from_pool = self.rng.random() < self.config["increase_probability"]
            starts = self.pool if from_pool else self.valid_states
            mode = "policy" if self.rng.random() < self.config["policy_probability"] else "random"
            case = {
                "start_state": int(self.rng.choice(starts)),
                "role": "pool_walk",
                "evaluation_kind": "auxiliary_walk",
                "action_mode": mode,
                "max_steps": int(self.rng.integers(0, self.config["walk_length"] + 1)),
                "environment_seed": self._seed(),
                "metadata": {"walk_index": self.walks_completed, "from_pool": bool(from_pool)},
            }
        elif self.source is None:
            if self.source_index >= len(self.pool):
                self.stop_reason = "pool_exhausted"
                return None
            case = {
                "start_state": int(self.pool[self.source_index]),
                "role": "oracle_source",
                "evaluation_kind": "policy_episode",
                "action_mode": "policy",
                "max_steps": self.config["horizon"],
                "environment_seed": self._seed(),
                "metadata": {"oracle_variant": self.config["variant"], "source_index": self.source_index},
            }
        else:
            neighbors = self._neighbors(self.source["state"])
            field, candidate = neighbors[int(self.rng.integers(len(neighbors)))]
            case = {
                "start_state": int(candidate),
                "role": "oracle_followup",
                "evaluation_kind": "policy_episode",
                "action_mode": "policy",
                "max_steps": self.config["horizon"],
                "environment_seed": self.source["environment_seed"],
                "metadata": {
                    "oracle_variant": self.config["variant"],
                    "source_index": self.source_index,
                    "source_episode_id": self.source["episode_id"],
                    "source_state": self.source["state"],
                    "followup_index": self.followups_completed,
                    "changed_field": ("row", "column", "passenger", "destination")[field],
                    "relation": "deterministic_solvable_taxi_states",
                },
            }
        self.pending = case
        return deepcopy(case)

    def _decision(self, alarm, reason, followup=None, complete=True):
        source = self.source
        basic = self.config["variant"] == "basic"
        suspect = source if basic else followup
        suspect_state = suspect["state"] if suspect is not None else None
        unique = bool(alarm and suspect_state not in self.detected_states)
        if alarm:
            self.detected_states.add(suspect_state)
        self.decisions.append({
            "framework": self.name,
            "oracle_variant": self.config["variant"],
            "source_episode_id": source["episode_id"],
            "source_state": source["state"],
            "followup_episode_id": followup["episode_id"] if followup else None,
            "followup_state": followup["state"] if followup else None,
            "suspect_episode_id": suspect["episode_id"] if suspect else None,
            "suspect_state": suspect_state,
            "native_alarm": alarm,
            "complete": bool(complete),
            "reason": reason,
            "relation": "deterministic_solvable_taxi_states",
            "environment_seed": source["environment_seed"],
            "followups_executed": self.followups_completed,
            "unique_bug_scenario": unique,
        })

    def _finish_source(self):
        self.source = None
        self.followups_completed = 0
        self.source_index += 1
        if self.source_index >= len(self.pool):
            self.stop_reason = "pool_exhausted"

    def observe(self, result):
        if self.pending is None:
            raise RuntimeError("observe requires a pending real execution.")
        if result.get("episode_id") is None:
            raise ValueError("The runner must assign a real episode_id before observe.")
        case = self.pending
        if int(result.get("start_state", -1)) != case["start_state"]:
            raise ValueError("The executed start state differs from the requested state.")
        if case["evaluation_kind"] == "auxiliary_walk":
            if result.get("failure") is not None:
                raise ValueError("A partial walk must not receive an episode-failure label.")
            end_state = int(result["end_state"])
        else:
            if result.get("failure") not in (True, False) or result.get("success") not in (True, False):
                raise ValueError("Policy executions need explicit success and failure labels.")
            if bool(result["failure"]) == bool(result["success"]):
                raise ValueError("Success and failure labels are inconsistent.")

        self.decisions = []
        self.completed += 1
        feedback = {"role": case["role"]}
        if case["role"] == "pool_walk":
            self.walks_completed += 1
            eligible = end_state in self.valid_set and not bool(result.get("terminated", False))
            distance = None
            accepted = False
            if eligible:
                distance = min(float(np.linalg.norm(state_features(end_state) - state_features(s))) for s in self.pool)
                accepted = distance > self.config["distance_threshold"]
                if accepted:
                    self.pool.append(end_state)
            feedback.update({"pool_eligible": bool(eligible), "pool_accepted": bool(accepted),
                             "nearest_pool_distance": distance, "pool_size": len(self.pool)})
        elif case["role"] == "oracle_source":
            self.source = {"state": case["start_state"], "episode_id": result["episode_id"],
                           "success": bool(result["success"]), "environment_seed": case["environment_seed"]}
            self.followups_completed = 0
            if self.config["variant"] == "basic" and self.source["success"]:
                self._decision(False, "source_succeeded")
                self._finish_source()
            elif self.config["variant"] == "extended" and not self.source["success"]:
                self._decision(None, "extended_oracle_requires_successful_source")
                self._finish_source()
        else:
            self.followups_completed += 1
            followup = {"state": case["start_state"], "episode_id": result["episode_id"],
                        "success": bool(result["success"])}
            if self.config["variant"] == "basic":
                if followup["success"]:
                    self._decision(True, "failed_source_with_successful_witness", followup)
                    self._finish_source()
                elif self.followups_completed >= self.config["oracle_budget"]:
                    self._decision(False, "no_successful_witness_within_oracle_budget", followup)
                    self._finish_source()
            else:
                self._decision(not followup["success"], "source_success_followup_comparison", followup)
                if self.followups_completed >= self.config["oracle_budget"]:
                    self._finish_source()

        self.pending = None
        if self.completed >= self.config["budget"]:
            if self.source is not None and self.config["variant"] == "basic":
                self._decision(None, "campaign_budget_exhausted_before_oracle_finished", complete=False)
            self.stop_reason = self.stop_reason or "budget_exhausted"
        feedback.update({"charged_executions": self.completed, "pool_size": len(self.pool),
                         "native_decisions": len(self.decisions), "stop_reason": self.stop_reason})
        result["method_feedback"] = deepcopy(feedback)
        return feedback

    def state_dict(self):
        return deepcopy({
            "schema_version": 1,
            "config": self.config,
            "valid_states": self.valid_states,
            "rng_state": self.rng.bit_generator.state,
            "pool": self.pool,
            "completed": self.completed,
            "walks_completed": self.walks_completed,
            "source_index": self.source_index,
            "source": self.source,
            "followups_completed": self.followups_completed,
            "pending": self.pending,
            "stop_reason": self.stop_reason,
            "detected_states": sorted(self.detected_states),
        })

    def load_state(self, state):
        if state.get("schema_version") != 1 or state.get("config") != self.config:
            raise ValueError("pi-Fuzz resume configuration differs from its checkpoint.")
        if state.get("valid_states") != self.valid_states:
            raise ValueError("pi-Fuzz resume domain differs from its checkpoint.")
        self.rng.bit_generator.state = deepcopy(state["rng_state"])
        for key in ("pool", "completed", "walks_completed", "source_index", "source",
                    "followups_completed", "pending", "stop_reason"):
            setattr(self, key, deepcopy(state[key]))
        self.detected_states = set(state["detected_states"])
        self.decisions = []
        return self


def create_pi_fuzz(seed, config, valid_states):
    return PiFuzz(seed, valid_states, config)
