"""Local, uninstalled sequential planning candidates for engineering evidence.

No frozen source or notebook is modified. Bulk sampling is confined to a single
planning call, whose observed support does not change. Every Q update is applied
in original order. Record-producing and explicit-schedule calls use the original
implementation. This candidate is not a release or a historical implementation.
"""
from __future__ import annotations

import types
import numpy as np

from frozenlake_revision.env import _integer
from frozenlake_revision.learner import DynaQ

ORIGINAL_PLAN = DynaQ.plan


def extreme4(row, minimum):
    """Ordered scalar reduction, including rightmost zero ties and NaNs.

    Four-action float64 tables are part of the identified learner contract.
    The retained proof compares this operation to NumPy on finite extremes,
    signed zeros, infinities and NaNs before benchmarking it.
    """
    v0, v1, v2, v3 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
    if minimum:
        if v1 <= v0 or v1 != v1: v0 = v1
        if v2 <= v0 or v2 != v2: v0 = v2
        if v3 <= v0 or v3 != v3: v0 = v3
    else:
        if v1 >= v0 or v1 != v1: v0 = v1
        if v2 >= v0 or v2 != v2: v0 = v2
        if v3 >= v0 or v3 != v3: v0 = v3
    return v0


def make_plan(*, bulk_rng: bool, scalar_reduce: bool, python_indices: bool = False):
    def plan(self, steps, *, schedule=None, record=True):
        if record or schedule is not None:
            return ORIGINAL_PLAN(self, steps, schedule=schedule, record=record)
        steps = _integer(steps, "planning steps")
        if steps < 0:
            raise ValueError("planning steps cannot be negative")
        if steps == 0:
            return []
        if not self.observed_pairs:
            raise ValueError("planning requires observed model support")

        # Both supported samplers retain insertion order. The scalar fallback
        # handles incomplete / uneven per-state action support without changing
        # the alternating bounded RNG draws or their rejection behavior.
        samples = None
        pairs = self.observed_pairs
        states = self.observed_states
        actions = self.observed_actions
        if bulk_rng:
            if self.config.planning_sample == "uniform_observed_pairs":
                pair_indices = self.rng.integers(len(pairs), size=steps)
                if python_indices:
                    samples = (pairs[i] for i in pair_indices.tolist())
                else:
                    samples = (pairs[int(i)] for i in pair_indices)
            else:
                action_count = len(actions[states[0]])
                if all(len(actions[s]) == action_count for s in states):
                    indices = self.rng.integers(
                        [0, 0], [len(states), action_count], size=(steps, 2))
                    if python_indices:
                        samples = ((states[i], actions[states[i]][j]) for i, j in indices.tolist())
                    else:
                        samples = ((states[int(i)], actions[states[int(i)]][int(j)])
                                   for i, j in indices)
        if samples is None:
            samples = (self._sample_pair(self.rng) for _ in range(steps))

        q = self.q
        next_states = self.model_next
        rewards = self.model_reward
        terminal = self.model_terminated
        truncated = self.model_truncated
        reads = self.planning_read_counts
        observed = self.observed
        alpha = self.config.alpha
        gamma = self.config.gamma
        bootstrap = self.config.bootstrap_on_truncation
        minimum = self.planning_backup == "min"
        for s, a in samples:
            if not observed[s, a]:
                raise ValueError("cannot plan from an unobserved model entry")
            nxt = int(next_states[s, a])
            reward = float(rewards[s, a])
            if terminal[s, a] or (truncated[s, a] and not bootstrap):
                target = reward
            else:
                row = q[nxt]
                if scalar_reduce:
                    successor = extreme4(row, minimum)
                else:
                    successor = float(row.min() if minimum else row.max())
                target = reward + gamma * successor
            before = float(q[s, a])
            q[s, a] += alpha * (target - before)
            reads[s, a] += 1
            self.planning_updates += 1
        return []
    return plan


CANDIDATES = {
    "fused_scalar_rng_numpy_reduction": make_plan(bulk_rng=False, scalar_reduce=False),
    "fused_bulk_rng_numpy_reduction": make_plan(bulk_rng=True, scalar_reduce=False),
    "fused_bulk_rng_scalar_reduction": make_plan(bulk_rng=True, scalar_reduce=True),
    "fused_bulk_rng_python_indices_scalar_reduction": make_plan(
        bulk_rng=True, scalar_reduce=True, python_indices=True),
}


def install_for_benchmark(learner, candidate):
    learner.plan = types.MethodType(CANDIDATES[candidate], learner)
    return learner
