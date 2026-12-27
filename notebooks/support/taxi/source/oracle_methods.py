"""Scoped oracle checks for the deterministic Taxi subject.

MDPMorph: Li et al., ISSRE 2025, Section III-B, MR4 and MR5.
FS: Varshosaz et al., PACMPL 2023, Sections 5.1 and 5.2.
The implementation scope and exclusions are in the applicability manifest.
"""

from copy import deepcopy

import numpy as np


class MDPMorphPairs:
    """Execute MR4/MR5 pairs from identical initial states.

    The paper allows a nonzero distance threshold for noisy environments.
    Here Taxi and the frozen greedy policy are deterministic, so both complete
    sequences must be exactly equal. The reported distance counts unequal
    positions, including a length mismatch; tolerance zero means distance <= 0.

    This subset checks repeatability. It cannot distinguish a consistently
    wrong deterministic policy from a correct deterministic policy. It is not
    the paper's complete nine-MR suite or its threshold-learning procedure.

    ``decisions`` contains verdicts from the most recent observe call. The
    runner must save them with that episode before requesting another case.
    """

    name = "MDPMorph"
    variant = "MR4_MR5_deterministic_Taxi"
    state_version = 1
    primary_eligible = False

    def __init__(self, states, seed=0):
        values = np.asarray(states)
        if values.ndim != 1 or not len(values):
            raise ValueError("states must be a nonempty one-dimensional list")
        if not np.issubdtype(values.dtype, np.integer):
            raise ValueError("Taxi states must be integers")
        if len(np.unique(values)) != len(values):
            raise ValueError("states must not contain duplicates")
        if np.any(values < 0) or np.any(values >= 500):
            raise ValueError("Taxi states must lie in [0, 499]")
        self.states = values.astype(int).tolist()
        self.rng = np.random.default_rng(seed)
        self.pair_index = 0
        self.source = None
        self.case = None
        self.decisions = []

    def next_case(self):
        """Return the pending case without changing it if called again."""
        if self.case is None:
            role = "source" if self.source is None else "follow_up"
            state = (
                int(self.rng.choice(self.states))
                if self.source is None else int(self.source["start_state"])
            )
            self.case = {
                "start_state": state,
                "role": role,
                "metadata": {
                    "pair_id": f"pair_{self.pair_index:06d}",
                    "pair_index": self.pair_index,
                    "mr_ids": ["MR4", "MR5"],
                    "variant": self.variant,
                },
            }
        return deepcopy(self.case)

    def observe(self, record):
        """Consume one real episode; create verdicts after the second member."""
        if self.case is None:
            raise RuntimeError("Call next_case before observe")
        if int(record["start_state"]) != self.case["start_state"]:
            raise ValueError("Executed state differs from the requested MR state")
        pair_id = record.get("metadata", {}).get("pair_id")
        if pair_id is not None and pair_id != self.case["metadata"]["pair_id"]:
            raise ValueError("The episode belongs to a different MR pair")
        if not record.get("episode_id"):
            raise ValueError("An MR verdict needs a unique evidence episode_id")
        trajectory = record["trajectory"]
        if not trajectory:
            raise ValueError("An MR verdict needs an executed trajectory")
        states = [int(record["start_state"])]
        rewards = []
        for step in trajectory:
            if int(step["state"]) != states[-1]:
                raise ValueError("Trajectory states are not consecutive")
            reward = float(step["reward"])
            if not np.isfinite(reward):
                raise ValueError("An MR verdict cannot use a nonfinite reward")
            states.append(int(step["next_state"]))
            rewards.append(reward)
        current = {
            "episode_id": str(record["episode_id"]),
            "start_state": int(record["start_state"]),
            "states": states,
            "rewards": rewards,
        }
        self.decisions = []
        if self.source is None:
            self.source = current
        else:
            if current["episode_id"] == self.source["episode_id"]:
                raise ValueError("The follow-up must be a second real execution")
            pair_id = self.case["metadata"]["pair_id"]
            for mr_id, sequence in (("MR4", "states"), ("MR5", "rewards")):
                left, right = self.source[sequence], current[sequence]
                distance = sum(x != y for x, y in zip(left, right))
                distance += abs(len(left) - len(right))
                self.decisions.append({
                    "decision_id": f"{pair_id}_{mr_id}",
                    "framework": self.name,
                    "variant": self.variant,
                    "pair_id": pair_id,
                    "mr_id": mr_id,
                    "evidence_episode_ids": [
                        self.source["episode_id"], current["episode_id"]
                    ],
                    "start_state": current["start_state"],
                    "claim": "identical_input_sequence_repeatability",
                    "verdict": "violation" if distance else "satisfied",
                    "native_alarm": bool(distance),
                    "distance": int(distance),
                    "reference_distance": 0,
                    "distance_metric": "unequal_positions_and_length_difference",
                    "threshold": 0,
                    "pass_operator": "distance <= threshold",
                    "source_length": len(left),
                    "follow_up_length": len(right),
                    "task_failure_claim": False,
                    "primary_eligible": False,
                    "limitation": "Deterministic policy defects may satisfy this MR.",
                })
            self.source = None
            self.pair_index += 1
        self.case = None
        return deepcopy(self.decisions)

    def state_dict(self):
        return {
            "state_version": self.state_version,
            "variant": self.variant,
            "states": list(self.states),
            "rng": deepcopy(self.rng.bit_generator.state),
            "pair_index": self.pair_index,
            "source": deepcopy(self.source),
            "case": deepcopy(self.case),
            "decisions": deepcopy(self.decisions),
        }

    def load_state(self, state):
        if state["state_version"] != self.state_version:
            raise ValueError("Incompatible MDPMorph saved state")
        if state["variant"] != self.variant or state["states"] != self.states:
            raise ValueError("The saved MDPMorph condition has changed")
        self.rng.bit_generator.state = deepcopy(state["rng"])
        self.pair_index = int(state["pair_index"])
        self.source = deepcopy(state["source"])
        self.case = deepcopy(state["case"])
        self.decisions = deepcopy(state["decisions"])


def create_mdpmorph(seed, config, valid_states):
    """Build the declared exact-repeatability subset; no threshold fitting."""
    if config.get("threshold", 0) != 0:
        raise ValueError("This deterministic MR variant requires tolerance zero")
    return MDPMorphPairs(valid_states, seed=seed)


def fs_problem_checks(env, q):
    """Check an explicitly selected FS problem-property subset for Taxi.

    These are preflight checks of the environment interface and frozen policy,
    not episode failures or a complete FS experiment. No training update is
    checked here. Equation numbers refer to the PACMPL 2023 paper.
    """
    base = env.unwrapped
    count = int(env.observation_space.n)
    actions = int(env.action_space.n)
    if count != 500 or actions != 6:
        raise ValueError("This property adapter is defined for Taxi-v3 only")
    results = []

    def add(property_id, source, tested, violations, scope):
        results.append({
            "framework": "FS",
            "variant": "Taxi_problem_properties_subset",
            "property_id": property_id,
            "source": source,
            "scope": scope,
            "status": "fail" if violations else "pass",
            "cases_checked": int(tested),
            "violation_count": len(violations),
            "violations": violations,
            "is_episode_failure_metric": False,
        })

    violations = []
    for state in range(count):
        parts = tuple(base.decode(state))
        encoded = int(base.encode(*parts))
        if encoded != state or not env.observation_space.contains(encoded):
            violations.append({"state": state, "roundtrip": encoded})
    add("observation_domain", "FS Section 5.1, Eq. 17", count,
        violations, "Taxi encode/decode observable-state domain")

    probabilities = np.asarray(base.initial_state_distrib, dtype=float)
    if probabilities.shape != (count,) or not np.all(np.isfinite(probabilities)):
        raise ValueError("Taxi initial-state distribution is malformed")
    starts = np.flatnonzero(probabilities > 0)
    violations = []
    for state in starts:
        if not env.observation_space.contains(int(state)):
            violations.append({"state": int(state)})
    add("initial_observation_domain", "FS Section 5.1, Eq. 18", len(starts),
        violations, "Every attainable default reset has a valid observation")

    violations = []
    for state in starts:
        row, col, passenger, destination = tuple(base.decode(int(state)))
        delivered_state = (
            passenger == destination
            and (row, col) == tuple(base.locs[destination])
        )
        if delivered_state:
            violations.append({"state": int(state)})
    add("initial_state_not_final", "FS Section 5.1, Eq. 19", len(starts),
        violations, "Default starts must not already be delivered at the destination")

    violations = []
    probability_violations = []
    transitions = 0
    for state in range(count):
        for action in range(actions):
            outcomes = base.P[state][action]
            weights = np.asarray([x[0] for x in outcomes], dtype=float)
            if (not np.all(np.isfinite(weights)) or np.any(weights < 0)
                    or not np.isclose(weights.sum(), 1.0, atol=1e-12, rtol=0)):
                probability_violations.append({"state": state, "action": action})
            for probability, next_state, reward, terminated in outcomes:
                if probability > 0:
                    transitions += 1
                    if not env.observation_space.contains(next_state):
                        violations.append({
                            "state": state, "action": action,
                            "next_state": str(next_state),
                        })
    add("transition_closure", "FS Section 5.1, Eq. 20", transitions,
        violations, "The declared environment kernel stays in the observation domain")
    add("transition_probability_distribution", "FS Section 4.1, MDP definition",
        count * actions, probability_violations,
        "Finite nonnegative transition probabilities sum to one")

    q = np.asarray(q)
    if q.shape != (count, actions) or not np.all(np.isfinite(q)):
        add("frozen_policy_domain", "FS Section 5.2, Eq. 29", 0,
            [{"reason": "Invalid or nonfinite Q-table"}],
            "Frozen argmax action selector; no claim about learning updates")
    else:
        violations = []
        for state in range(count):
            action = int(np.argmax(q[state]))
            if not env.action_space.contains(action):
                violations.append({"state": state, "action": action})
        add("frozen_policy_domain", "FS Section 5.2, Eq. 29", count,
            violations, "Frozen argmax action selector; no claim about learning updates")
    return results
