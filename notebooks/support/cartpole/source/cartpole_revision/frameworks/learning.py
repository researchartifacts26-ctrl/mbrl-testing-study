"""Source-defined learning/statistical mechanisms for MuZero CartPole.

Native learning/population decisions are separate from episode task failures.
The continued-learning subject is explicitly identified and never confused
with an exact historical training resumption. All public functions are runnable;
missing external data causes an explicit pending result, never fabricated data.
"""
from __future__ import annotations
from copy import deepcopy
from dataclasses import replace
from itertools import combinations, product
from hashlib import sha256
from pathlib import Path
import json
import math
import time

import numpy as np
from scipy.stats import fisher_exact, binomtest, norm, ncf, f as f_distribution, linregress

from ..native_learning import LearningSpec, NativeJobRunner, SessionBudgetReached, digest, atomic_json, jsonable

_VERIFIED_EVALUATION_CACHE = {}

def conditional_boundaries(cumulative_statistics, alpha, max_looks):
    """Equation (9), using strict rejection and conservative treatment of ties.

    Rows are complete permutation paths; column k is the statistic through k.
    A row survives only if it did not cross an earlier boundary. Probability
    mass is divided by the original number of paths, not the survivor count.
    This is what distinguishes the procedure from repeated permutation tests.
    The identity path is included by the caller. Unspent discrete alpha carries
    forward to subsequent looks, as in the source's q_k construction.
    """
    statistics = np.asarray(cumulative_statistics, dtype=float)
    if statistics.ndim != 2 or not np.isfinite(statistics).all():
        raise ValueError("Permutation statistics must be a finite B-by-k matrix")
    paths, looks = statistics.shape
    if paths < 2 or not 1 <= looks <= max_looks or not 0 < alpha < 1:
        raise ValueError("Invalid permutation count, looks or alpha")
    surviving = np.ones(paths, dtype=bool)
    spent = 0.0
    boundaries, expenditures, survivors = [], [], []
    for look in range(looks):
        available = max(0.0, alpha * (look + 1) / max_looks - spent)
        values = statistics[surviving, look]
        if not len(values):
            boundary = float("inf")
            crossing = np.zeros(paths, dtype=bool)
        else:
            unique, counts = np.unique(values, return_counts=True)
            # Strict upper tail makes tied outcomes conservative. A zero
            # boundary is permitted, but a zero statistic is never rejected.
            greater = len(values) - np.cumsum(counts)
            admissible = greater / paths <= available + 1e-15
            boundary = float(unique[np.flatnonzero(admissible)[0]])
            crossing = surviving & (statistics[:, look] > boundary)
        mass = float(np.count_nonzero(crossing) / paths)
        spent += mass
        surviving &= ~crossing
        boundaries.append(boundary)
        expenditures.append(mass)
        survivors.append(int(np.count_nonzero(surviving)))
    return {"boundaries": boundaries, "alpha_expenditure": expenditures,
            "surviving_paths": survivors, "total_spent": spent}


class SequentialPermutation:
    """The two-sided AdaStop statistic, with a general step-down family.

    All arms provide equally sized independent blocks. The Taxi assay uses a
    single pair. For multiple pairs the same data-independent permutations are
    used for each comparison as in the paper's sigma notation. Boundaries are
    recomputed for the remaining family during step-down, including earlier
    conditional constraints for that family.
    """

    def __init__(self, block_size, max_looks, permutations, alpha, seed,
                 arms=2, comparisons=None):
        for value in (block_size, max_looks, permutations, arms):
            if isinstance(value, bool) or int(value) != value or value <= 0:
                raise ValueError("Block, look, permutation and arm counts must be positive integers")
        if arms < 2 or permutations < 2 or not 0 < alpha < 1:
            raise ValueError("Require two arms, at least two permutations and 0 < alpha < 1")
        self.n, self.K, self.B = int(block_size), int(max_looks), int(permutations)
        self.alpha, self.seed, self.arms = float(alpha), int(seed), int(arms)
        self.comparisons = (list(comparisons) if comparisons is not None else
                            [(i, j) for i in range(arms) for j in range(i + 1, arms)])
        if not self.comparisons or any(not 0 <= i < j < arms for i, j in self.comparisons):
            raise ValueError("Invalid comparison family")
        self.rng = np.random.default_rng(self.seed)
        self.cumulative = np.zeros((self.B, len(self.comparisons)))
        self.paths = []
        self.observed = np.zeros(len(self.comparisons))
        self.active = list(range(len(self.comparisons)))
        self.decisions = ["continue"] * len(self.comparisons)
        self.look = 0

    def add_block(self, scores):
        block = np.asarray(scores, dtype=float)
        if block.shape != (self.arms, self.n) or not np.isfinite(block).all():
            raise ValueError("Scores must contain exactly n finite new scores for every arm")
        if self.look >= self.K or not self.active:
            raise ValueError("The sequential comparison is already finished")
        # Each row is a uniformly sampled balanced reallocation. Row zero is
        # the identity. Choosing permutations independently of scores is vital.
        signs = np.empty((self.B, 2 * self.n), dtype=np.int8)
        signs[0, :self.n], signs[0, self.n:] = 1, -1
        for b in range(1, self.B):
            signs[b] = -1
            signs[b, self.rng.permutation(2 * self.n)[:self.n]] = 1
        for index, (left, right) in enumerate(self.comparisons):
            pooled = np.concatenate((block[left], block[right]))
            self.cumulative[:, index] += signs @ pooled
            self.observed[index] += float(np.sum(block[left]) - np.sum(block[right]))
        self.paths.append(np.abs(self.cumulative.copy()))
        if not np.allclose(self.cumulative[0], self.observed, rtol=0, atol=1e-10):
            raise RuntimeError("The identity permutation differs from the observed statistic")
        self.look += 1
        histories = np.stack(self.paths, axis=1)
        stages = []
        while self.active:
            family_paths = np.max(histories[:, :, self.active], axis=2)
            calibration = conditional_boundaries(family_paths, self.alpha, self.K)
            current = max(self.active, key=lambda i: abs(self.observed[i]))
            boundary = calibration["boundaries"][-1]
            rejected = abs(self.observed[current]) > boundary
            stages.append({"family": [list(self.comparisons[i]) for i in self.active],
                           "comparison": list(self.comparisons[current]),
                           "statistic": float(abs(self.observed[current])),
                           "boundary": float(boundary) if np.isfinite(boundary) else None,
                           "rejected": bool(rejected), **calibration})
            if not rejected:
                break
            self.decisions[current] = "left_higher" if self.observed[current] > 0 else "left_lower"
            self.active.remove(current)
        if self.look == self.K:
            for current in self.active:
                self.decisions[current] = "no_difference_detected"
        return {"look": self.look, "scores_per_arm": self.look * self.n,
                "decisions": list(self.decisions), "stages": stages,
                "finished": not self.active or self.look == self.K}

    def state_dict(self):
        return {"version": 1, "n": self.n, "K": self.K, "B": self.B,
                "alpha": self.alpha, "seed": self.seed, "arms": self.arms,
                "comparisons": [list(c) for c in self.comparisons],
                "cumulative": self.cumulative.tolist(),
                "paths": [p.tolist() for p in self.paths],
                "observed": self.observed.tolist(), "active": list(self.active),
                "decisions": list(self.decisions), "look": self.look,
                "rng": deepcopy(self.rng.bit_generator.state)}

    def load_state(self, value):
        expected = (self.n, self.K, self.B, self.alpha, self.seed, self.arms,
                    [list(c) for c in self.comparisons])
        actual = tuple(value[k] for k in ("n", "K", "B", "alpha", "seed", "arms", "comparisons"))
        if value.get("version") != 1 or actual != expected:
            raise ValueError("AdaStop checkpoint settings differ")
        self.cumulative = np.asarray(value["cumulative"], dtype=float)
        self.paths = [np.asarray(p, dtype=float) for p in value["paths"]]
        self.observed = np.asarray(value["observed"], dtype=float)
        self.active, self.decisions, self.look = list(value["active"]), list(value["decisions"]), int(value["look"])
        self.rng.bit_generator.state = deepcopy(value["rng"])
        if self.cumulative.shape != (self.B, len(self.comparisons)) or len(self.paths) != self.look:
            raise ValueError("Malformed AdaStop checkpoint")



class AdaStopEngine:
    """AdaStop conditional on two identified fixed controllers/checkpoints.

    Independent reset scores for each arm. This estimates score-law differences
    conditional on these frozen subjects, not variance across independent base
    training runs. Clean/sham identical controllers provide a known null.
    """
    def __init__(self, settings=None, rng=None):
        self.settings = {"budget": 500, "block_size": 10, "permutations": 2000,
                         "alpha": 0.05, "start_low": [-.05] * 4, "start_high": [.05] * 4,
                         "subject_equals_control": False, **(settings or {})}
        self.rng = rng or np.random.default_rng(2026)
        n = int(self.settings["block_size"])
        self.tester = SequentialPermutation(n, int(self.settings["budget"]) // (2 * n),
            int(self.settings["permutations"]), float(self.settings["alpha"]), int(self.rng.integers(2**31)))
        self.pending = None
        self.results, self.score_ids = [], []

    @property
    def done(self):
        return not self.tester.active or self.tester.look >= self.tester.K

    def ask(self):
        if self.done:
            return []
        if self.pending is not None:
            return deepcopy(self.pending)
        self.pending = []
        for arm in range(2):
            for i in range(self.tester.n):
                self.pending.append({"start": self.rng.uniform(self.settings["start_low"], self.settings["start_high"]).tolist(),
                    "seed": int(self.rng.integers(2**31)), "role": "native_score",
                    "arm": "subject" if arm == 0 else "clean", "adastop_arm": arm,
                    "look": self.tester.look, "index": i, "native_unit": "independent_fixed_checkpoint_return"})
        return deepcopy(self.pending)

    def tell(self, rows):
        if self.pending is None or len(rows) != 2 * self.tester.n:
            raise ValueError("AdaStop requires its complete requested score block")
        scores = [[], []]
        for request, row in zip(self.pending, rows):
            if row.get("process_error") or row.get("return") is None:
                raise ValueError("Interrupted/invalid execution is not a statistical score")
            scores[request["adastop_arm"]].append(float(row["return"]))
            self.score_ids.append(row.get("episode_id", row.get("case_id")))
        self.results.append(self.tester.add_block(scores))
        self.pending = None

    def verdict(self):
        rejected = self.tester.decisions[0] in {"left_higher", "left_lower"}
        return {"framework": "AdaStop", "native_claim": "frozen_subject_return_distribution_difference",
                "native_unit": "sequential_comparison", "native_alarm": rejected if self.done else None,
                "truth": False if self.settings["subject_equals_control"] else None,
                "truth_reason": "identical controller/checkpoint null" if self.settings["subject_equals_control"] else "independent distribution truth unavailable",
                "status": "complete" if self.done else "pending", "decisions": self.tester.decisions,
                "looks": self.tester.look, "evidence_ids": self.score_ids, "results": self.results,
                "scope": "Independent episode resets conditional on two frozen subjects; no training-population inference"}

    def state_dict(self):
        return {"settings": self.settings, "rng": deepcopy(self.rng.bit_generator.state), "tester": self.tester.state_dict(),
                "pending": self.pending, "results": self.results, "score_ids": self.score_ids}

    def load_state_dict(self, state):
        if state["settings"] != self.settings:
            raise ValueError("AdaStop settings changed")
        self.rng.bit_generator.state = deepcopy(state["rng"])
        self.tester.load_state(state["tester"])
        self.pending, self.results, self.score_ids = deepcopy(state["pending"]), deepcopy(state["results"]), list(state["score_ids"])


def make_engine(name, settings=None, rng=None):
    if name != "AdaStop":
        raise ValueError(f"{name} requires execute_native, not an episode-only engine")
    return AdaStopEngine(settings, rng)


class FuzzyRewardPolicy:
    """F-Oracle Equations 3--8, continuous states/discrete actions.

    State distance is Euclidean after predeclared physical scaling. Reference
    states are fixed before training; delta/2 support and triangular membership
    prevent nearest-neighbor extrapolation being called fuzzy compliance.
    """
    def __init__(self, reference_states, intended_actions, scale=(2.4, 3.0, .20943951, 3.0)):
        self.states = np.asarray(reference_states, float)
        self.actions = np.asarray(intended_actions, int)
        self.scale = np.asarray(scale, float)
        if self.states.ndim != 2 or self.states.shape[1] != 4 or len(self.states) < 2 or self.actions.shape != (len(self.states),):
            raise ValueError("Fuzzy policy needs at least two four-dimensional reference states and actions")
        if np.any(self.scale <= 0) or np.any((self.actions < 0) | (self.actions > 1)) or not np.isfinite(self.states).all():
            raise ValueError("Invalid fuzzy reference domain")
        coordinates = self.states / self.scale
        distance = np.linalg.norm(coordinates[:, None] - coordinates[None], axis=-1)
        np.fill_diagonal(distance, np.inf)
        self.delta = float(distance.min())
        if not np.isfinite(self.delta) or self.delta <= 0:
            raise ValueError("Fuzzy policy reference states must be distinct")

    def membership(self, state, action):
        distance = np.linalg.norm((self.states - np.asarray(state)) / self.scale, axis=1)
        i = int(distance.argmin())
        state_mu = max(0.0, 1 - 2 * float(distance[i]) / self.delta)
        action_mu = float(int(action) == int(self.actions[i]))
        return state_mu, action_mu, state_mu * action_mu

    def __call__(self, state, action):
        # The source permits any increasing reward map. Identity is explicit.
        return self.membership(state, action)[2]

    def descriptor(self):
        return {"kind": "fuzzy_triangular_cartpole", "reference_states": self.states.tolist(),
                "intended_actions": self.actions.tolist(), "scale": self.scale.tolist(),
                "delta": self.delta, "reward_map": "identity_step_compliance", "state_threshold_filter": "paper_algorithm_2"}

    @classmethod
    def from_descriptor(cls, descriptor):
        return cls(descriptor["reference_states"], descriptor["intended_actions"], descriptor["scale"])


def fuzzy_compliance(episode, policy, threshold=.1):
    states, actions = np.asarray(episode["states"]), np.asarray(episode["actions"])
    values = [policy.membership(s, a) for s, a in zip(states[:-1], actions)]
    included = [v[2] for v in values if v[0] >= threshold]
    # Algorithm 2 explicitly uses state membership for inclusion (printed
    # Equation 9 differs). Retain empty-support evidence, not an invented pass.
    return {"value": float(np.mean(included)) if included else 0.0,
            "included_steps": len(included), "all_steps": len(actions),
            "zero_reference_support": not bool(included)}


def fuzzy_trend(series, window=5, tolerance=.01):
    values = np.asarray(series, float)
    if values.ndim != 1 or len(values) <= window or not np.isfinite(values).all():
        raise ValueError("F-Oracle requires enough genuine ordered learning epochs")
    slope = float(linregress(np.arange(len(values)), values).slope)
    convergence = next((i for i in range(len(values)-window+1) if np.ptp(values[i:i+window]) <= tolerance), None)
    lower, broke = None, None
    if convergence is not None:
        lower = float(values[convergence] - np.ptp(values[convergence:convergence+window]))
        consecutive = 0
        for j in range(convergence+1, len(values)):
            consecutive = consecutive+1 if values[j] < lower else 0
            if consecutive >= window:
                broke = j-window+1
                break
    return {"passes": bool(slope >= 0 and broke is None), "slope": slope,
            "convergence_epoch": convergence, "lower_bound": lower, "break_epoch": broke,
            "profile": "paper_algorithm_3_range_based_lower_bound"}


def polynomial_features(states, scale, degree=2):
    x = np.asarray(states, float) / np.asarray(scale, float)
    if x.ndim != 2 or x.shape[1] != 4 or not np.isfinite(x).all():
        raise ValueError("Four finite state coordinates required")
    pieces = [np.ones(len(x)), *[x[:, i] for i in range(4)]]
    if degree == 2:
        pieces.extend(x[:, i] * x[:, j] for i in range(4) for j in range(i, 4))
    elif degree != 1:
        raise ValueError("Prespecified sieve degree must be one or two")
    return np.column_stack(pieces)


def _action_basis(phi, actions):
    actions = np.asarray(actions, int)
    return np.concatenate([phi * (actions == a)[:, None] for a in range(2)], axis=1)


def fit_sieve_fqi(states, actions, rewards, successors, terminated, settings, deadline=None, initial_state=None, save_state=None):
    phi = polynomial_features(states, settings["state_scale"], settings["degree"])
    phi_next = polynomial_features(successors, settings["state_scale"], settings["degree"])
    design = _action_basis(phi, actions)
    n, d = design.shape
    gram = design.T @ design
    rank = int(np.linalg.matrix_rank(gram))
    condition = float(np.linalg.cond(gram))
    diagnostics = {"observations": n, "basis_dimension": d, "rank": rank,
                   "gram_condition": condition if np.isfinite(condition) else None,
                   "actions_observed": sorted(set(map(int, actions)))}
    if rank < d or not np.isfinite(condition) or condition > settings["max_condition"]:
        return {"identified": False, "reason": "singular_or_ill_conditioned_sieve_support", **diagnostics}
    beta = np.asarray(initial_state["beta"],float) if initial_state else np.zeros(d)
    if beta.shape!=(d,) or not np.isfinite(beta).all():raise ValueError("Invalid saved FQI coefficients")
    completed=int(initial_state.get("completed_iterations",0)) if initial_state else 0
    converged=bool(initial_state.get("converged",False)) if initial_state else False
    err=initial_state.get("last_update_norm") if initial_state else None
    nonterminal = ~np.asarray(terminated, bool)
    gamma = settings["gamma"]
    last_saved=time.monotonic()
    def persist():
        if save_state:
            save_state({"beta":beta.tolist(),"completed_iterations":completed,"converged":converged,"last_update_norm":err})
    for iteration in range(completed,settings["fqi_iterations"]):
        if converged:break
        if deadline is not None and time.monotonic()>=float(deadline):
            persist()
            raise SessionBudgetReached(boundary="committed_CUSUM_FQI_iteration",completed_iterations=completed)
        q_next = np.column_stack([phi_next @ beta[a*phi.shape[1]:(a+1)*phi.shape[1]] for a in range(2)])
        target = np.asarray(rewards) + gamma * nonterminal * q_next.max(1)
        updated = np.linalg.solve(gram, design.T @ target)
        if not np.isfinite(updated).all() or np.max(np.abs(updated)) > 1e12:
            return {"identified": False, "reason": "fitted_Q_diverged_or_nonfinite", "last_update_norm": None, **diagnostics}
        err = float(np.max(np.abs(updated-beta)))
        beta = updated
        completed=iteration+1
        converged=err<=settings["fqi_tolerance"]
        if converged or time.monotonic()-last_saved>=180:
            persist();last_saved=time.monotonic()
        if converged:break
    if not converged:
        persist()
        return {"identified": False, "reason": "fitted_Q_not_converged", "last_update_norm": err, **diagnostics}
    q_next = np.column_stack([phi_next @ beta[a*phi.shape[1]:(a+1)*phi.shape[1]] for a in range(2)])
    selected = _action_basis(phi_next, q_next.argmax(1))
    influence_hessian = design.T @ (design - gamma * nonterminal[:, None] * selected)
    wcond = float(np.linalg.cond(influence_hessian))
    if not np.isfinite(wcond) or wcond > settings["max_condition"]:
        return {"identified": False, "reason": "singular_or_ill_conditioned_influence_matrix", **diagnostics}
    residual = np.asarray(rewards) + gamma * nonterminal * q_next.max(1) - design @ beta
    influence = np.linalg.solve(influence_hessian, design.T * residual[None])
    ties = np.isclose(q_next[:, 0], q_next[:, 1], atol=settings["tie_tolerance"], rtol=0)
    return {"identified": True, **diagnostics, "beta": beta, "influence": influence,
            "residual_rms": float(np.sqrt(np.mean(residual**2))), "tie_fraction": float(ties.mean()),
            "iterations": completed, "last_update_norm": err}


def cusum_sieve(episodes, settings=None, seed=2026, bootstrap_state=None, save_bootstrap=None, deadline=None):
    """Li et al. Eqs. 7--14 with a polynomial action-indicator sieve.

    Splits occur between independent episodes. This episodic chronological
    adaptation preserves FQI and shared Gaussian influence multipliers; it does
    not automatically inherit a proof for equal-length continuing trajectories.
    The latter limitation is reported with every result, not hidden by a p-value.
    """
    cfg = {"state_scale": [2.4, 3.0, .20943951, 3.0], "degree": 2, "gamma": .99,
           "split_fractions": [.2, .35, .5, .65, .8], "fqi_iterations": 1000,
           "fqi_tolerance": 1e-6, "max_condition": 1e10, "tie_tolerance": 1e-7,
           "bootstrap_samples": 2000, "bootstrap_batch": 32, "alpha": .05,
           "td_zero_tolerance": 1e-8, "require_unique_optimum": True, **(settings or {})}
    if len(episodes) < 10:
        return {"framework": "CUSUM-RL", "status": "pending_dataset", "native_alarm": None,
                "reason": "Need at least ten chronological independent episodes"}
    states, actions, rewards, successors, terminal = [], [], [], [], []
    ends = [0]
    for ep in episodes:
        s, a = np.asarray(ep["states"], float), np.asarray(ep["actions"], int)
        r = np.asarray(ep["rewards"], float)
        t = ep.get("terminated", False)
        if np.isscalar(t):
            flags = np.zeros(len(a), bool)
            flags[-1] = bool(t)
        else:
            flags = np.asarray(t, bool)
        if s.shape != (len(a)+1, 4) or r.shape != (len(a),) or flags.shape != (len(a),):
            raise ValueError("Malformed actual CUSUM trajectory")
        states.extend(s[:-1]); successors.extend(s[1:]); actions.extend(a); rewards.extend(r); terminal.extend(flags)
        ends.append(len(actions))
    arrays = list(map(np.asarray, (states, actions, rewards, successors, terminal)))
    evaluation_basis = _action_basis(polynomial_features(arrays[0], cfg["state_scale"], cfg["degree"]), arrays[1])
    n = len(actions)
    splits = sorted({ends[int(len(episodes)*f)] for f in cfg["split_fractions"]})
    if any(not .1 < f < .9 for f in cfg["split_fractions"]) or any(s <= 0 or s >= n for s in splits):
        raise ValueError("CUSUM candidate splits must be prespecified interior episode boundaries")
    identity = digest({"settings": cfg, "episodes": jsonable(episodes), "seed": seed})
    rng = np.random.default_rng(seed)
    maxima=[]
    fit_states={}
    if bootstrap_state:
        if bootstrap_state["identity"]!=identity:raise ValueError("CUSUM checkpoint belongs to a different dataset")
        maxima=list(bootstrap_state.get("maxima",[]))
        fit_states=deepcopy(bootstrap_state.get("fit_states",{}))
        if bootstrap_state.get("rng") is not None:rng.bit_generator.state=deepcopy(bootstrap_state["rng"])
    def persist_all():
        if save_bootstrap:
            save_bootstrap({"identity":identity,"maxima":maxima,"rng":deepcopy(rng.bit_generator.state),"fit_states":fit_states})
    def fit_one(label,data):
        def save_fit(state):
            fit_states[label]=state
            persist_all()
        return fit_sieve_fqi(*data,cfg,deadline,fit_states.get(label),save_fit)
    fits, diagnostics = [], []
    for split in splits:
        if deadline is not None and time.monotonic()>=float(deadline):
            persist_all()
            raise SessionBudgetReached(boundary="committed_CUSUM_dataset_before_fit",next_split=split)
        left = fit_one(f"{split}:left",[x[:split] for x in arrays])
        right = fit_one(f"{split}:right",[x[split:] for x in arrays])
        diagnostics.append({"split": split, "left": {k:v for k,v in left.items() if k not in {"beta","influence"}},
                            "right": {k:v for k,v in right.items() if k not in {"beta","influence"}}})
        if left["identified"] and right["identified"]:
            scale = math.sqrt(split*(n-split))/n
            observed = float(scale*np.mean(np.abs(evaluation_basis @ (left["beta"]-right["beta"]))))
            fits.append((split, scale, left, right, observed))
    result = {"framework": "CUSUM-RL", "native_claim": "environment_optimal_Q_stationarity", "native_unit": "chronological_dataset",
              "native_alarm": None, "truth": None, "p_value": None, "settings": cfg, "split_diagnostics": diagnostics,
              "observations": n, "episodes": len(episodes), "primary_statistic": "empirical_L1",
              "adaptation": "chronological episode-boundary splits; polynomial action-indicator sieve; physical terminal mask",
              "assumption_note": "Finite episodic adaptation; source continuing-trajectory asymptotics are not asserted as proved for this task",
              "internal_component_fault_detection_eligible": False}
    if len(fits) != len(splits):
        return {**result, "status": "inconclusive_support_or_fitting", "reason": "Complete prespecified split family is not identified"}
    if all(max(l["residual_rms"],r["residual_rms"]) <= cfg["td_zero_tolerance"] for _,_,l,r,_ in fits):
        return {**result, "status": "inconclusive_degenerate_bootstrap"}
    observed = max(x[4] for x in fits)
    while len(maxima) < cfg["bootstrap_samples"]:
        if deadline is not None and time.monotonic()>=float(deadline):
            persist_all()
            raise SessionBudgetReached(boundary="committed_CUSUM_bootstrap_batch",completed_draws=len(maxima))
        b = min(cfg["bootstrap_batch"], cfg["bootstrap_samples"]-len(maxima))
        z = rng.normal(size=(n,b))
        top = np.zeros(b)
        for split, scale, left, right, _ in fits:
            delta = left["influence"] @ z[:split] - right["influence"] @ z[split:]
            # Chunking the fixed evaluation basis reduces peak memory, while
            # preserving precisely the same observations and multiplier draw.
            total = np.zeros(b)
            for begin in range(0,n,4096):
                total += np.abs(evaluation_basis[begin:begin+4096] @ delta).sum(0)
            top = np.maximum(top, scale*total/n)
        maxima.extend(top.tolist())
        persist_all()
    p = (1+sum(x >= observed for x in maxima))/(len(maxima)+1)
    ties = any(l["tie_fraction"]>0 or r["tie_fraction"]>0 for _,_,l,r,_ in fits)
    eligible = not(cfg["require_unique_optimum"] and ties)
    return {**result, "status": "computed_episodic_adaptation" if eligible else "inconclusive_optimal_action_ties",
            "statistic": observed, "p_value": float(p), "computed_algorithm_alarm": bool(p<cfg["alpha"]),
            "native_alarm": bool(p<cfg["alpha"]) if eligible else None, "inference_eligible": eligible,
            "bootstrap_draws": len(maxima), "optimal_action_ties_present": ties}


def source_gaussian_glm(left, right, alpha=.05, effect_threshold=.5, power_threshold=.8):
    """RLMutation's Gaussian GLM, Cohen d, and source power diagnostic."""
    left, right = np.asarray(left, float), np.asarray(right, float)
    if min(len(left),len(right))<2:
        return {"status":"pending_population", "native_killed":None, "p_value":None}
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("No missing/nonfinite scores in native mutation inference")
    nx,ny=len(left),len(right)
    pooled=((nx-1)*left.var(ddof=1)+(ny-1)*right.var(ddof=1))/(nx+ny-2)
    difference=float(left.mean()-right.mean())
    if pooled==0:
        return {"status":"identical_constant_populations" if difference==0 else "zero_variance_inconclusive",
                "native_killed":False if difference==0 else None, "p_value":1.0 if difference==0 else None,
                "cohen_d":0.0 if difference==0 else None, "power_artifact":None,"power_corrected":None}
    d=abs(difference)/math.sqrt(pooled)
    p=float(2*norm.sf(abs(difference)/(math.sqrt(pooled)*math.sqrt(1/nx+1/ny))))
    critical=float(f_distribution.isf(alpha,1,nx+ny-2))
    pa=float(1-ncf.cdf(critical,1,nx+ny-2,d*d*(nx+ny)))
    pc=float(1-ncf.cdf(critical,1,nx+ny-2,(d/2)**2*(nx+ny)))
    if not np.isfinite([pa,pc]).all():
        return {"status":"numerically_unresolved_source_power","native_killed":None,"p_value":p,"cohen_d":d,
                "power_artifact":None,"power_corrected":None,"reason":"Noncentral-F power evaluation was nonfinite; no verdict manufactured"}
    killed=bool(p<alpha and d>=effect_threshold) if pa>=power_threshold else None
    return {"status":"computed" if killed is not None else "inconclusive_source_power", "native_killed":killed,
            "p_value":p,"cohen_d":d,"power_artifact":pa,"power_corrected":pc,
            "power_note":"Source uses Cohen d where ANOVA expects f; both literal source and balanced f=d/2 retained",
            "independence_note":"Source independent-group GLM retained; matched-block sensitivity is separate"}


def exact_paired_mean(left,right):
    x=np.asarray(left,float)-np.asarray(right,float)
    if len(x)<1 or len(x)>20 or not np.isfinite(x).all():
        raise ValueError("One to twenty finite matched training blocks required")
    observed=abs(float(x.mean()))
    return sum(abs(float(np.dot(signs,x)/len(x)))>=observed-1e-12 for signs in product((-1,1),repeat=len(x)))/(2**len(x))


def muprl_pair(original_failures, mutant_failures, alpha=.05):
    o,m=np.asarray(original_failures,bool),np.asarray(mutant_failures,bool)
    if o.shape!=m.shape or o.ndim!=1 or not len(o):
        raise ValueError("μPRL needs matched nonempty original/mutant test sequences")
    counts=[[int((~o).sum()),int(o.sum())],[int((~m).sum()),int(m.sum())]]
    fisher=float(fisher_exact(counts,alternative="two-sided").pvalue)
    b,c=int((~o&m).sum()),int((o&~m).sum())
    mcnemar=float(binomtest(b,b+c,.5).pvalue) if b+c else 1.0
    weak=int(o.sum())>int(m.sum())
    return {"source_fisher_pvalue":fisher,"source_fisher_killed":bool(not weak and fisher<alpha),
            "paired_mcnemar_pvalue":mcnemar,"paired_mcnemar_killed":bool(not weak and mcnemar<alpha),
            "weaker_original_excluded":weak,"counts":counts,"original_success_mutant_failure":b,
            "mutant_failure_on_original_success":b/int((~o).sum()) if (~o).any() else None,
            "matched_cases":len(o)}


def muprl_population(pairs, required_pairs, alpha=.05, killing_threshold=.5, triviality_threshold=.9):
    if len(pairs)<required_pairs:
        return {"status":"pending_population","native_alarm":None,"pairs_available":len(pairs),"required_pairs":required_pairs}
    if len(pairs)!=required_pairs:
        raise ValueError("μPRL duplicate/overcomplete population")
    eligible=[p for p in pairs if not p["weaker_original_excluded"]]
    kr=sum(p["source_fisher_killed"] for p in eligible)/len(eligible) if eligible else None
    paired_kr=sum(p["paired_mcnemar_killed"] for p in eligible)/len(eligible) if eligible else None
    trivial_values=[p["mutant_failure_on_original_success"] for p in pairs if p["mutant_failure_on_original_success"] is not None]
    triviality=float(np.mean(trivial_values)) if trivial_values else None
    return {"status":"computed" if eligible else "inconclusive_all_originals_weaker", "native_alarm":None if kr is None else kr>=killing_threshold,
            "source_killing_rate":kr,"paired_sensitivity_killing_rate":paired_kr,
            "pairs":len(pairs),"eligible_pairs":len(eligible),"weaker_original_pairs":len(pairs)-len(eligible),
            "triviality_fraction":triviality,"trivial":None if triviality is None else triviality>triviality_threshold,
            "empty_original_success_pairs":len(pairs)-len(trivial_values)}


def mutation_relations(fom_kills, hom_kills):
    """Killing-set relations from RLMutation; empty HOM sets cannot subsume."""
    left,right=map(set,fom_kills)
    hom=set(hom_kills)
    intersection=left&right
    union=left|right
    return {"HOM_killing_set":sorted(hom),"constituent_intersection":sorted(intersection),
            "constituent_union":sorted(union),"strongly_subsuming":bool(hom and hom<=intersection),
            "weakly_subsuming":bool(hom and hom<=union),"strictly_harder_than_both":bool(hom and hom<left and hom<right),
            "empty_HOM_killing_set_is_not_subsumption_evidence":not bool(hom)}

NATIVE_DEFAULTS = {
    "F-Oracle": {"intended_policies": 10, "reference_points": 16, "window": 5,
                 "state_threshold": .1, "convergence_tolerance": .01, "oracle_threshold": .7},
    "CUSUM-RL": {"auxiliary_episodes": 100, "behavior_epsilon": .5, "bootstrap_samples": 2000},
    "AlphaTest": {"training_blocks": 3, "evaluation_episodes": 20, "adaptation_return_threshold": 350.0,
                  "regression_return_threshold": 350.0, "base_point": [1.0,.1], "upper_point": [10.0,4.0],
                  "max_search_points": 12, "frontier_epsilon": .05, "use_dominance": False,
                  "dominance_premise_declared": False},
    "RLMutation": {"training_blocks": 10, "evaluation_episodes": 30, "boundary_precision": .05,
                   "max_boundary_iterations": 8, "boundary_depth": 1, "max_HOM": 2,
                   "lower_point": [.1,.01], "upper_point": [10.0,4.0], "alpha": .05,
                   "operators": [{"name":"RN","std":.5,"probability":.5},{"name":"NDF"},
                                 {"name":"MTS"},{"name":"ILF"},{"name":"PAC"},{"name":"POC","optimizer":"SGD"}]},
    "μPRL": {"training_blocks": 10, "evaluation_episodes": 50, "alpha": .05,
             "operator_configurations": [{"name":"SDF","value":.95},{"name":"SDF","value":.8},
                                         {"name":"SDF","value":.5},{"name":"NEI","episode_fraction":.5},
                                         {"name":"NEI","episode_fraction":.25},{"name":"SLS","episode_fraction":.5}],
             "kill_rate_threshold":.5,"triviality_threshold":.9},
}


def default_settings(framework):
    return deepcopy(NATIVE_DEFAULTS[framework])


def _seed(seed, *parts):
    return int(digest([int(seed), *parts])[:8],16)


def _meta(adapter, name, default=None):
    value=getattr(adapter,name,default)
    if value is None:
        raise ValueError(f"Native adapter must expose {name}")
    return value


def base_spec(adapter, settings):
    learning = {"episodes":100,"updates_per_episode":10,"batch_size":32,"unroll_steps":5,
                "td_steps":10,"gamma":.99,"learning_rate":.001,"weight_decay":.0001,
                "replay_max_episodes":200,"min_replay_episodes":4, **settings.get("learning",{})}
    return LearningSpec(checkpoint_sha256=_meta(adapter,"checkpoint_sha256"), controller_id=_meta(adapter,"controller_id"),
                        source_hash=_meta(adapter,"source_hash"), support_size=int(_meta(adapter,"support_size",10)),
                        seed=int(settings.get("seed",20261112)), **learning)


def _mutation_configs(settings, episodes):
    values=[]
    for op in settings["operator_configurations"]:
        op=deepcopy(op)
        if "episode_fraction" in op:
            op["episodes"]=max(1,int(episodes*op.pop("episode_fraction")))
        values.append(op)
    return values


def native_workload_plan(framework, adapter, settings=None, mode="continue_campaign", first_block=1):
    cfg={**default_settings(framework), **(settings or {})}
    if mode=="validate_first" and framework in {"AlphaTest","RLMutation","μPRL"} and not 1 <= first_block <= int(cfg["training_blocks"]):
        raise ValueError("Requested native first block is outside the declared independent population")
    if framework=="CUSUM-RL":
        return {"framework":framework,"unique_learning_jobs":[],"auxiliary_episodes":cfg["auxiliary_episodes"],
                "fit":"separate polynomial FQI and Gaussian multiplier test", "base_agent_retraining":False}
    spec=base_spec(adapter,cfg)
    blocks=[first_block] if mode=="validate_first" else list(range(1,int(cfg.get("training_blocks",1))+1))
    jobs=[]
    def add(job,consumer):
        effective_episodes=NativeJobRunner._effective_episodes(job)
        exact_prefix=(len(job.operators)==1 and job.operators[0]["name"]=="NEI" and
                      effective_episodes in {max(1,job.episodes//4),max(1,job.episodes//2)})
        jobs.append({"training_id":job.training_id,"identity":job.identity,"consumer":consumer,"consumers":[consumer],
                     "steps_or_updates":"bounded episodes; updates per completed episode; real horizon preserved",
                     "max_updates":effective_episodes*job.updates_per_episode,"effective_episodes":effective_episodes,
                     "work_kind":"exact_saved_prefix_derivation" if exact_prefix else "bounded_continuation",
                     "new_learning_required_if_prerequisites_match":not exact_prefix,
                     "prefix_source_training_id":replace(job,operators=()).training_id if exact_prefix else None,
                     "measured_seconds":None,
                     "estimated_seconds":None,"cost_status":"unknown_until_actual_subject_profile"})
    if framework=="F-Oracle":
        indices=[first_block-1] if mode=="validate_first" else list(range(cfg["intended_policies"]))
        for p in indices:
            policy=_fuzzy_policy(_seed(spec.seed,"fuzzy_policy",p),cfg["reference_points"])
            add(replace(spec,seed=_seed(spec.seed,"fuzzy_training",p),reward_policy=policy.descriptor()),"F-Oracle")
        return {"framework":framework,"unique_learning_jobs":jobs,"remaining_policy_trials":cfg["intended_policies"]-len(indices),
                "population_verdict":"pending_until_all_reward_policies", "base_agent_retraining":False,
                "origin":"explicit_weights_only_reward_policy_continuation", "trial_budget":cfg["intended_policies"]}
    if framework in {"RLMutation","μPRL"}:
        ops=cfg["operators"] if framework=="RLMutation" else _mutation_configs(cfg,spec.episodes)
        for b in blocks:
            original=replace(spec,seed=_seed(spec.seed,"common_native_original",b))
            add(original,"shared_clean_continuation")
            for op in ops:
                add(replace(original,operators=(op,)),framework)
        return {"framework":framework,"unique_learning_jobs":jobs,"training_blocks":cfg["training_blocks"],
                "executed_blocks":blocks,"population_verdict":"pending_until_required_independent_blocks",
                "additional_HOM_upper_bound":cfg.get("max_HOM",0)*cfg["training_blocks"],
                "HOM_dependency":"only FOM with nonempty nonuniversal killing sets; explicit bounded continuation jobs",
                "base_agent_retraining":False,"origin":"conditional_on_one_base_checkpoint_with_independent_continuation_seeds",
                "score_episode_cap_per_model_environment":cfg["evaluation_episodes"],
                "native_training_and_native_replay_budgets_are_separate_from_common_500_cap":True}
    return {"framework":framework,"unique_learning_jobs":[],"dynamic_job_upper_bound":cfg["max_search_points"]*cfg["training_blocks"],
            "first_validation_new_training_jobs":1,"episodes_per_job":spec.episodes,
            "maximum_updates_per_job":spec.episodes*spec.updates_per_episode,
            "source_required_dependencies":"baseline performance; multiplier evaluations; independent continual adaptations; regression; frontier",
            "base_agent_retraining":False,"dominance_shortcut_enabled":cfg["use_dominance"],
            "time_estimate":None,"cost_status":"unknown_until_actual_subject_profile"}



def _native_deadline(adapter, boundary, **details):
    deadline=getattr(adapter,"deadline",None)
    if deadline is not None and time.monotonic()>=float(deadline):
        raise SessionBudgetReached(boundary=boundary, **details)


def _native_eval_cases(adapter, shared_root, key, identity, model, cases, explicit_cases, env_parameters):
    """Save each real native score episode before the next can begin.

    This preserves an unfinished population suite without changing its order,
    seeds, model, horizon or decision rule. Each immutable case is superseded
    by the final full-evidence artifact only after that artifact is committed.
    """
    directory=shared_root/"evaluations"/"in_progress"/key
    directory.mkdir(parents=True,exist_ok=True)
    progress_path=directory/"progress.json"
    before=time.perf_counter()
    if progress_path.exists():
        progress=json.loads(progress_path.read_text())
        if progress["identity"]!=identity: raise ValueError("Native partial evaluation identity conflict")
        preceding_wall=float(progress.get("observed_wall_seconds_lower_bound",0.))
        gap=bool(progress.get("timing_gap",False) or progress.get("status")=="running")
    else:
        progress={"identity":identity,"artifact_id":key,"cases":[],"status":"new"}
        preceding_wall=0.;gap=False
    rows=[]
    for i,entry in enumerate(progress["cases"]):
        path=directory/f"case_{i:05d}.json"
        raw=path.read_bytes()
        if sha256(raw).hexdigest()!=entry["sha256"]: raise ValueError("Native partial case checksum mismatch")
        rows.append(json.loads(raw))
    if len(rows)>len(cases):raise ValueError("Native partial suite exceeds its declared cases")
    progress.update(status="running",timing_gap=gap,planned_cases=len(cases))
    atomic_json(progress_path,progress)
    for i in range(len(rows),len(cases)):
        deadline=getattr(adapter,"deadline",None)
        if deadline is not None and time.monotonic()>=float(deadline):
            progress.update(status="paused_session_budget",observed_wall_seconds_lower_bound=preceding_wall+time.perf_counter()-before,
                            timing_gap=gap,completed_cases=len(rows))
            atomic_json(progress_path,progress)
            raise SessionBudgetReached(boundary="committed_native_evaluation_episode",artifact_id=key,
                completed_cases=len(rows),planned_cases=len(cases),progress_file=str(progress_path))
        produced=(adapter.evaluate_cases(model,[cases[i]],env_parameters) if explicit_cases else
                  adapter.evaluate(model,[cases[i]],env_parameters))
        if len(produced)!=1:raise ValueError("Native evaluator omitted a requested score episode")
        row=produced[0]
        if row.get("return") is None or row.get("failure") is None or row.get("process_error"):
            raise ValueError("Incomplete native score episode is not an agent failure")
        path=directory/f"case_{i:05d}.json"
        atomic_json(path,row)
        progress["cases"].append({"index":i,"sha256":sha256(path.read_bytes()).hexdigest()})
        rows.append(row)
        progress.update(status="running",completed_cases=len(rows),observed_wall_seconds_lower_bound=preceding_wall+time.perf_counter()-before)
        atomic_json(progress_path,progress)
    progress.update(status="complete",completed_cases=len(rows),observed_wall_seconds_lower_bound=preceding_wall+time.perf_counter()-before,
                    timing_gap=gap)
    atomic_json(progress_path,progress)
    return rows,progress,progress_path

def _cached_eval(adapter, root, model, model_id, seeds, env_parameters=None, role="native_evaluation"):
    explicit_cases=bool(seeds) and isinstance(seeds[0],dict)
    cases=jsonable(seeds) if explicit_cases else list(map(int,seeds))
    identity={"model_id":model_id,"controller_id":_meta(adapter,"controller_id"),"cases":cases,
              "case_format":"explicit_requests" if explicit_cases else "reset_seeds",
              "env_parameters":env_parameters or {},"oracle":"physical_failure_before_500_v1"}
    key=digest(identity)
    shared_root=Path(root).parent.parent if Path(root).parent.name=="assays" else Path(root)
    path=shared_root/"evaluations"/(key+".json")
    receipt_path=path.with_name(path.stem + ".cost.json")
    if path.exists() and receipt_path.exists():
        receipt=json.loads(receipt_path.read_text())
        if receipt["identity"]!=identity or receipt["artifact_id"]!=key:
            raise ValueError("Native evaluation identity conflict")
        st=path.stat()
        signature=(st.st_size,st.st_mtime_ns,receipt["evidence_sha256"])
        if _VERIFIED_EVALUATION_CACHE.get(str(path))!=signature:
            if sha256(path.read_bytes()).hexdigest()!=receipt["evidence_sha256"]:
                raise ValueError("Native evaluation evidence hash mismatch; preserve conflicting files")
            _VERIFIED_EVALUATION_CACHE[str(path)]=signature
        return [{**r,"evaluation_artifact_id":key,"evidence_reuse":True,"new_physical_executions":0} for r in receipt["rows"]]
    if path.exists() and not receipt_path.exists():
        # The evidence write finished but its commit receipt did not. Keep it
        # as uncommitted history and repeat this bounded native evaluation unit.
        from uuid import uuid4
        recovery=shared_root/"evaluations"/"recovery_uncommitted"
        recovery.mkdir(parents=True,exist_ok=True)
        target=recovery/(key+"_"+uuid4().hex+".json")
        path.rename(target)
        atomic_json(target.with_name(target.stem+".receipt.json"),{
            "reason":"evaluation evidence existed without its commit receipt; not reused",
            "evidence_file":str(target),"artifact_id":key,"timing_gap":True,"missing_active_seconds":None})
    rows,partial_progress,partial_path=_native_eval_cases(adapter,shared_root,key,identity,model,cases,explicit_cases,env_parameters or {})
    if len(rows)!=len(seeds):
        raise ValueError("Native evaluator omitted requested independent cases")
    for row in rows:
        if row.get("return") is None or row.get("failure") is None or row.get("process_error"):
            raise ValueError("Incomplete native policy evaluation; process failures are not task outcomes")
    wall=partial_progress["observed_wall_seconds_lower_bound"]
    rows=[{**r,"raw_episode_key":r.get("episode_id"),"episode_id":digest([model_id,r.get("episode_id"),i]),
           "evaluated_model_id":model_id,"evaluation_artifact_id":key,"evidence_reuse":False,
           "new_physical_executions":1,"base_subject_id":r.get("subject_id")} for i,r in enumerate(rows)]
    costs={"artifact_id":key,"exclusive_scope":"native_evaluation_batch_wall","wall_seconds":wall,
           "physical_executions":len(rows),"row_execution_seconds":(sum(float(r["cost"]["execution_wall_seconds"]) for r in rows) if all(r.get("cost",{}).get("execution_wall_seconds") is not None for r in rows) else None),
           "row_cost_missing":any(r.get("cost",{}).get("execution_wall_seconds") is None for r in rows),
           "hierarchy":"row execution timers are children of batch wall; do not add both",
           "first_consumer_role":role,"shared_across_consumers":True,
           "timing_gap":partial_progress["timing_gap"],"wall_is_lower_bound":partial_progress["timing_gap"]}
    atomic_json(path,{"artifact_id":key,"identity":identity,"rows":rows,"physical_executions":len(rows),
                      "exclusive_wall_seconds":wall,"native_cost_role":role,"cost":costs})
    summary_rows=[{**{k:r[k] for k in ("return","failure","episode_id","evaluated_model_id","evaluation_artifact_id","base_subject_id","new_physical_executions","evidence_reuse")},
                   "evidence_file":str(path),"evidence_row_index":i} for i,r in enumerate(rows)]
    evidence_sha=sha256(path.read_bytes()).hexdigest()
    atomic_json(receipt_path, {"artifact_id":key,"identity":identity,"rows":summary_rows,
                "physical_executions":len(rows),"exclusive_wall_seconds":wall,"native_cost_role":role,
                "cost":costs,"evidence_file":str(path),"evidence_sha256":evidence_sha,
                "evidence_bytes":path.stat().st_size})
    st=path.stat();_VERIFIED_EVALUATION_CACHE[str(path)]=(st.st_size,st.st_mtime_ns,evidence_sha)
    partial_progress.update(completed_artifact=str(path),completed_artifact_sha256=evidence_sha,status="superseded_by_committed_artifact")
    atomic_json(partial_path,partial_progress)
    for i in range(len(rows)):
        partial_path.with_name(f"case_{i:05d}.json").unlink(missing_ok=True)
    return rows


def _base_policy_id(adapter):
    return digest([_meta(adapter,"checkpoint_sha256"),_meta(adapter,"controller_id")])


def _fuzzy_policy(seed, count):
    # Small fixed physical reference grid has nonzero separation. Actions are
    # generated independently of observed framework outcomes as in the source.
    rng=np.random.default_rng(seed)
    corners=np.asarray(list(product((-1.0,1.0),repeat=4)))
    if count!=16:
        raise ValueError("This prespecified continuous fuzzy design has 16 reference points")
    # A separated reference design includes the reset origin and axial
    # states; placing only distant corners would give zero reward everywhere
    # near a normal CartPole reset. Geometry is fixed before any outcomes.
    coordinates=np.vstack([np.zeros((1,4)),np.eye(4),-np.eye(4),corners[:7]*.5])
    scale=np.array([.5,1.0,.1,1.0])
    states=coordinates*scale
    return FuzzyRewardPolicy(states,rng.integers(2,size=count),scale)


def _run_foracle(adapter, runner, root, cfg, mode, first_block):
    spec=base_spec(adapter,cfg)
    indices=[first_block-1] if mode=="validate_first" else list(range(cfg["intended_policies"]))
    if any(i<0 or i>=cfg["intended_policies"] for i in indices):
        raise ValueError("Requested F-Oracle first block outside intended policy trials")
    for i in indices:
        _native_deadline(adapter,"committed_FOracle_trial",next_trial=i)
        policy=_fuzzy_policy(_seed(spec.seed,"fuzzy_policy",i),cfg["reference_points"])
        job=replace(spec,seed=_seed(spec.seed,"fuzzy_training",i),reward_policy=policy.descriptor())
        trained=runner.run(job,policy)
        evidence=[]
        for raw in runner.traces(trained["training_id"]):
            evidence.append(fuzzy_compliance(raw["true"],policy,cfg["state_threshold"]))
        trend=fuzzy_trend([x["value"] for x in evidence],cfg["window"],cfg["convergence_tolerance"])
        result={"framework":"F-Oracle","trial":i,"training_id":job.training_id,"reward_policy_id":digest(policy.descriptor()),
                "compliance":evidence,"trend":trend,"native_alarm":not trend["passes"],
                "zero_support_epochs":sum(x["zero_reference_support"] for x in evidence),
                "claim":"heuristic_learning_compliance_under_reward_policy_continuation",
                "limitation":"A zero-support constant trace passes the printed trend rule but does not establish learning or correctness"}
        atomic_json(Path(root)/"foracle"/f"trial_{i:03d}.json",result)
    trials=[json.loads(p.read_text()) for p in sorted((Path(root)/"foracle").glob("trial_*.json"))]
    if len(trials)>cfg["intended_policies"]:
        raise ValueError("F-Oracle contains incompatible extra trials")
    complete=len(trials)==cfg["intended_policies"]
    fraction=float(np.mean([x["trend"]["passes"] for x in trials])) if trials else None
    return {"framework":"F-Oracle","native_unit":"reward_policy_program_suite","status":"complete" if complete else "pending_policy_trials",
            "native_alarm":bool(fraction<cfg["oracle_threshold"]) if complete else None,
            "passing_fraction":fraction,"completed_trials":len(trials),"required_trials":cfg["intended_policies"],"trials":trials,
            "truth":None,"truth_reason":"Source heuristic outcome has no independent program-correctness ground truth",
            "subject_origin":"weights_only_continuation; not historical training-log diagnosis"}


def _run_cusum(adapter, root, cfg):
    directory=Path(root)/"cusum"
    directory.mkdir(parents=True,exist_ok=True)
    rows=[]
    for i in range(cfg["auxiliary_episodes"]):
        path=directory/f"episode_{i:04d}.json"
        if path.exists():
            ep=json.loads(path.read_text())
        else:
            seed=_seed(cfg.get("seed",20261112),"cusum_auxiliary",i)
            _native_deadline(adapter,"committed_CUSUM_dataset_episode",completed_episodes=i,progress_directory=str(directory))
            ep=adapter.auxiliary_episode(seed,cfg["behavior_epsilon"])
            atomic_json(path,ep)
            atomic_json(path.with_name(path.stem + ".cost.json"), {"artifact_id":digest(["cusum",i,seed]),
                "physical_executions":1,"native_cost_role":"cusum_auxiliary_dataset",
                "exclusive_wall_seconds":ep.get("cost",{}).get("execution_wall_seconds"),
                "missing_timing":ep.get("cost",{}).get("execution_wall_seconds") is None,
                "evidence_file":str(path),"evidence_sha256":sha256(path.read_bytes()).hexdigest(),
                "evidence_bytes":path.stat().st_size})
        rows.append(ep)
    checkpoint=directory/"bootstrap.json"
    fit_started=time.perf_counter()
    result=cusum_sieve(rows,cfg,_seed(cfg.get("seed",20261112),"cusum_bootstrap"),
                       json.loads(checkpoint.read_text()) if checkpoint.exists() else None,
                       lambda state:atomic_json(checkpoint,state),getattr(adapter,"deadline",None))
    result["tester_fitting_seconds_this_invocation"]=time.perf_counter()-fit_started
    result["auxiliary_dataset_id"]=digest(rows)
    result["data_role"]="exploratory_environment_transition_dataset; no baseline agent retraining"
    return result


def _environment(point):
    x=list(map(float,point))
    if len(x)!=2 or min(x)<=0:
        raise ValueError("CartPole mass parameters must be positive")
    return {"masscart":x[0],"masspole":x[1]}


def _relative_distance(left,right):
    x,y=np.asarray(left,float),np.asarray(right,float)
    return float(np.mean(np.abs(x-y)/((np.abs(x)+np.abs(y))/2)))


def _run_alpha(adapter,runner,root,cfg,mode,first_block):
    if cfg["use_dominance"] and not cfg["dominance_premise_declared"]:
        raise ValueError("CartPole mass monotonicity is not established; dominance needs a declared justified premise")
    spec=base_spec(adapter,cfg)
    directory=Path(root)/"alpha"
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/"search.json"
    evaluation_seeds=[_seed(spec.seed,"alpha_validation",i) for i in range(cfg["evaluation_episodes"])]
    multiplier_seeds=[_seed(spec.seed,"alpha_multiplier",i) for i in range(cfg["evaluation_episodes"])]
    initial=_cached_eval(adapter,root,adapter.model,_base_policy_id(adapter),multiplier_seeds,{},"alpha_baseline_precondition")
    baseline=float(np.mean([r["return"] for r in initial]))
    if baseline<cfg["regression_return_threshold"]:
        return {"framework":"AlphaTest","native_unit":"continual_adaptation_frontier","status":"baseline_precondition_failed",
                "native_alarm":None,"baseline_mean_return":baseline,"required_return":cfg["regression_return_threshold"],
                "reason":"Source requires a pretrained baseline satisfying the original-environment criterion; no automatic retraining"}
    if path.exists():
        state=json.loads(path.read_text())
    else:
        base=np.asarray(cfg["base_point"],float)
        upper=np.asarray(cfg["upper_point"],float)
        multiplier=[]
        calibration=[]
        for d in range(2):
            value=base[d]
            while value<upper[d]:
                value=min(upper[d],value*2)
                point=base.copy();point[d]=value
                rows=_cached_eval(adapter,root,adapter.model,_base_policy_id(adapter),multiplier_seeds,_environment(point),"alpha_multiplier")
                mean=float(np.mean([r["return"] for r in rows]))
                calibration.append({"point":point.tolist(),"mean_return":mean,"role":"source_multiplier_evaluation_only"})
                if mean<cfg["adaptation_return_threshold"]:
                    break
            multiplier.append(value/base[d])
        axes=[]
        for d in range(2):
            values=[float(base[d])]
            while values[-1]<upper[d]:
                nxt=min(float(upper[d]),values[-1]*max(multiplier[d],2.0))
                if nxt==values[-1]: break
                values.append(nxt)
            axes.append(values)
        queue=[list(p) for p in product(*axes) if list(p)!=base.tolist()]
        rng=np.random.default_rng(_seed(spec.seed,"alpha_search_order"));rng.shuffle(queue)
        state={"points":[{"parameters":base.tolist(),"adaptation_probability":1.0,"regression_probability":0.0,
                          "origin":"verified_pretrained_baseline","training_ids":[]}],
               "queue":queue,"pending":None,"frontiers":[],"multipliers":multiplier,"multiplier_evidence":calibration}
        atomic_json(path,state)
    new_jobs=0
    while len(state["points"])-1<cfg["max_search_points"] and (state["pending"] or state["queue"]):
        _native_deadline(adapter,"committed_AlphaTest_search_point",search_state=str(path))
        if state["pending"] is None:
            candidate=state["queue"].pop(0)
            if any(np.array_equal(candidate,p["parameters"]) for p in state["points"]):
                continue
            state["pending"]={"parameters":candidate,"blocks":[]}
            atomic_json(path,state)
        point=state["pending"]
        if cfg["use_dominance"] and not point["blocks"]:
            p=np.asarray(point["parameters"])
            known=next((x for x in state["points"] if
                        (x["adaptation_probability"]<=.5 and np.all(p>=np.asarray(x["parameters"]))) or
                        (x["adaptation_probability"]>.5 and np.all(p<=np.asarray(x["parameters"])))),None)
            if known:
                point.update(adaptation_probability=known["adaptation_probability"],regression_probability=known["regression_probability"],
                             origin="source_dominance_inference_under_declared_premise",derived_from=known["parameters"])
                state["points"].append(point);state["pending"]=None;atomic_json(path,state)
                continue
        order=[first_block-1] if mode=="validate_first" else range(cfg["training_blocks"])
        for b in order:
            if any(x["block"]==b+1 for x in point["blocks"]):
                continue
            job=replace(spec,seed=_seed(spec.seed,"alpha_training",point["parameters"],b+1),env_parameters=_environment(point["parameters"]))
            trained=runner.run(job)
            adapted=_cached_eval(adapter,root,trained["model"],job.training_id,evaluation_seeds,job.env_parameters,"alpha_adaptation")
            mean=float(np.mean([r["return"] for r in adapted]))
            success=mean>=cfg["adaptation_return_threshold"]
            regression=None
            if success:
                original=_cached_eval(adapter,root,trained["model"],job.training_id,evaluation_seeds,{},"alpha_regression")
                regression=float(np.mean([r["return"] for r in original]))<cfg["regression_return_threshold"]
            point["blocks"].append({"training_id":job.training_id,"block":b+1,"adapted":success,
                                    "adaptation_mean_return":mean,"regressed":regression})
            atomic_json(path,state)
            new_jobs+=int(not trained["reused"])
            if mode=="validate_first":
                return {"framework":"AlphaTest","status":"pending_independent_adaptation_blocks","native_alarm":None,
                        "native_unit":"continual_adaptation_frontier","search":state,"required_blocks_per_point":cfg["training_blocks"]}
        if len(point["blocks"])<cfg["training_blocks"]:
            return {"framework":"AlphaTest","status":"pending_independent_adaptation_blocks","native_alarm":None,
                    "native_unit":"continual_adaptation_frontier","search":state,"required_blocks_per_point":cfg["training_blocks"]}
        pa=float(np.mean([x["adapted"] for x in point["blocks"]]))
        successful=[x for x in point["blocks"] if x["adapted"]]
        pr=float(np.mean([x["regressed"] for x in successful])) if successful and pa>.5 else None
        point.update(adaptation_probability=pa,regression_probability=pr,origin="measured_continual_adaptation")
        state["points"].append(point);state["pending"]=None
        # Native binary frontier refinement between actual successful/failing
        # points. Move one coordinate at a time, matching Algorithm 4.
        opposite=[x for x in state["points"][:-1] if (x["adaptation_probability"]>.5)!=(pa>.5)]
        if opposite:
            other=min(opposite,key=lambda x:_relative_distance(point["parameters"],x["parameters"]))
            distance=_relative_distance(point["parameters"],other["parameters"])
            if distance<=cfg["frontier_epsilon"]:
                state["frontiers"].append({"successful":point["parameters"] if pa>.5 else other["parameters"],
                                           "failing":other["parameters"] if pa>.5 else point["parameters"],"relative_distance":distance})
            else:
                x,y=np.asarray(point["parameters"]),np.asarray(other["parameters"])
                d=int(np.argmax(np.abs(x-y)/((x+y)/2)))
                candidate=x.copy();candidate[d]=(x[d]+y[d])/2
                if not any(np.array_equal(candidate,p["parameters"]) for p in state["points"]):
                    state["queue"].insert(0,candidate.tolist())
        atomic_json(path,state)
    return {"framework":"AlphaTest","status":"complete_declared_search_budget","native_unit":"continual_adaptation_frontier",
            "native_alarm":None,"search":state,"baseline_mean_return":baseline,
            "adaptation_points":len(state["points"])-1,"frontier_pairs":len(state["frontiers"]),
            "scope":"Finite explored masscart/masspole domain and specified continuation exposure; no universal plasticity claim"}


def _train_population(runner,spec,operators,blocks,root,framework,cfg):
    """Create each genuine original/mutant pair once, persist identities."""
    directory=Path(root)/"populations"
    directory.mkdir(parents=True,exist_ok=True)
    records=[]
    for b in blocks:
        _native_deadline(runner.adapter,"committed_mutation_training_block",next_block=b)
        original_spec=replace(spec,seed=_seed(spec.seed,"common_native_original",b))
        original=runner.run(original_spec)
        pairs=[]
        for op in operators:
            _native_deadline(runner.adapter,"committed_mutation_training_pair",block=b,next_operator=op)
            mutant_spec=replace(original_spec,operators=(op,))
            mutant=runner.run(mutant_spec)
            pair_id=digest([original_spec.training_id,mutant_spec.training_id])
            seeds=original["episode_seeds"]
            if mutant["episode_seeds"] != seeds[:len(mutant["episode_seeds"])]:
                raise ValueError("Original/mutant training reset streams are not matching prefixes")
            # Training-set replay is required for μPRL killability/triviality.
            # These scores cannot also be labelled fresh held-out evidence.
            o=_cached_eval(runner.adapter,root,original["model"],original_spec.training_id,seeds,{},"mutation_training_set_replay")
            m=_cached_eval(runner.adapter,root,mutant["model"],mutant_spec.training_id,seeds,{},"mutation_training_set_replay")
            pair={"block":b,"training_seed":original_spec.seed,"original_mutant_pair_id":pair_id,"operator":op,
                  "original_training_id":original_spec.training_id,"mutant_training_id":mutant_spec.training_id,
                  "training_seeds":seeds,"training_replay":muprl_pair([x["failure"] for x in o],[x["failure"] for x in m],cfg.get("alpha",.05)),
                  "original_training_scores":[r["return"] for r in o],"mutant_training_scores":[r["return"] for r in m],
                  "original_model":original["model"],"mutant_model":mutant["model"],
                  "origin":"matched_weights_only_continuation_pairs","reused_original":original["reused"],
                  "reused_mutant":mutant["reused"],"prefix_reuse":mutant.get("prefix_reuse")}
            atomic_json(directory/(pair_id+".json"),{k:v for k,v in pair.items() if not k.endswith("_model")})
            pairs.append(pair)
        records.append({"block":b,"original":original,"original_spec":original_spec,"pairs":pairs})
    return records


def _bounds_environments(adapter,root,population,cfg,seed):
    """RLMutation Algorithm 2: healthy-population boundary search/refinement.

    The primitive IsDifferent is an exact paired comparison of mean evaluation
    scores across genuinely matched independent continuation blocks. Source GLM
    diagnostics remain separately available. No episode-level pseudoreplication.
    """
    path=Path(root)/"rlmutation"/"bounds.json"
    identity={"original_training_ids":[x["original_spec"].training_id for x in population],
              "lower":cfg["lower_point"],"upper":cfg["upper_point"],"precision":cfg["boundary_precision"],
              "max_iterations":cfg["max_boundary_iterations"],"depth":cfg["boundary_depth"],
              "episodes":cfg["evaluation_episodes"],"alpha":cfg["alpha"],"seed":seed}
    if path.exists():
        old=json.loads(path.read_text())
        if old["identity"]!=identity: raise ValueError("RLMutation boundary identity changed")
        return old
    seeds=[_seed(seed,"mutation_boundary",i) for i in range(cfg["evaluation_episodes"])]
    observations={}
    def assess(point):
        key=digest(point)
        if key not in observations:
            scores=[]
            for block in population:
                rows=_cached_eval(adapter,root,block["original"]["model"],block["original_spec"].training_id,seeds,_environment(point),"rlmutation_boundary")
                scores.append(float(np.mean([r["return"] for r in rows])))
            observations[key]={"parameters":list(map(float,point)),"scores_by_training_block":scores}
        return observations[key]
    baseline=assess([1.0,.1])
    def different(point):
        actual=assess(point)
        p=exact_paired_mean(baseline["scores_by_training_block"],actual["scores_by_training_block"])
        actual["paired_p_value"]=p
        actual["source_glm"]=source_gaussian_glm(baseline["scores_by_training_block"],actual["scores_by_training_block"])
        return p<cfg["alpha"]
    def boundary(candidate):
        if not different(candidate): return list(candidate)
        same=np.array([1.0,.1]);changed=np.asarray(candidate,float)
        for _ in range(cfg["max_boundary_iterations"]):
            if _relative_distance(same,changed)<=cfg["boundary_precision"]: break
            mid=(same+changed)/2
            if different(mid.tolist()): changed=mid
            else: same=mid
        return same.tolist()
    points=[[1.0,.1]]
    for dim in range(2):
        for edge in (cfg["lower_point"][dim],cfg["upper_point"][dim]):
            candidate=[1.0,.1];candidate[dim]=float(edge)
            point=boundary(candidate)
            if point not in points: points.append(point)
    for depth in range(cfg["boundary_depth"]):
        added=[]
        # Source's neighbouring boundary midpoint refinement, not an exhaustive
        # cross-product of all parameter values or framework conditions.
        for left,right in zip(points[1:-1],points[2:]):
            point=boundary(((np.asarray(left)+np.asarray(right))/2).tolist())
            if point not in points and point not in added: added.append(point)
        points.extend(added)
    result={"identity":identity,"environments":points,"observations":list(observations.values()),
            "comparison_unit":"independent_continuation_block_mean_return","rule":"exact_matched_signflip"}
    atomic_json(path,result)
    return result


def _run_rlmutation(adapter,runner,root,cfg,mode,first_block):
    spec=base_spec(adapter,cfg)
    blocks=[first_block] if mode=="validate_first" else list(range(1,cfg["training_blocks"]+1))
    population=_train_population(runner,spec,cfg["operators"],blocks,root,"RLMutation",cfg)
    if mode=="validate_first":
        return {"framework":"RLMutation","status":"pending_training_population","native_unit":"mutation_program_population",
                "native_alarm":None,"completed_block":first_block,"required_blocks":cfg["training_blocks"],
                "pairs":[{k:v for k,v in pair.items() if not k.endswith("_model")} for pair in population[0]["pairs"]],
                "remaining_mechanics":"source/paired distribution killing; healthy-population boundary search; nontrivial FOM selection; bounded HOM"}
    bounds=_bounds_environments(adapter,root,population,cfg,spec.seed)
    seeds=[_seed(spec.seed,"mutation_heldout",i) for i in range(cfg["evaluation_episodes"])]
    results=[]
    kill_sets={digest(op):[] for op in cfg["operators"]}
    for ei,point in enumerate(bounds["environments"]):
        for oi,op in enumerate(cfg["operators"]):
            originals,mutants=[],[]
            for block in population:
                pair=block["pairs"][oi]
                o=_cached_eval(adapter,root,pair["original_model"],pair["original_training_id"],seeds,_environment(point),"rlmutation_native_testing")
                m=_cached_eval(adapter,root,pair["mutant_model"],pair["mutant_training_id"],seeds,_environment(point),"rlmutation_native_testing")
                originals.append(float(np.mean([r["return"] for r in o])))
                mutants.append(float(np.mean([r["return"] for r in m])))
            glm=source_gaussian_glm(originals,mutants,cfg["alpha"])
            ratios=[m/o if o!=0 else None for o,m in zip(originals,mutants)]
            valid_ratios=[r for r in ratios if r is not None]
            ratio_killed=(sum(r<.9 for r in valid_ratios)/len(valid_ratios)>=.8) if len(valid_ratios)==len(ratios) else None
            paired=exact_paired_mean(originals,mutants)
            # Keep every source rule separate. The primary source GLM may be
            # inconclusive for a degenerate saturated return population.
            row={"operator":op,"environment_index":ei,"environment":point,"original_block_scores":originals,
                 "mutant_block_scores":mutants,"source_glm":glm,"source_ratio_killed":ratio_killed,
                 "ratios":ratios,"paired_sensitivity_pvalue":paired,"native_alarm":glm["native_killed"],
                 "claim":"source_distribution_rule_on_continuation_populations"}
            results.append(row)
            if glm["native_killed"] is True: kill_sets[digest(op)].append(ei)
    nontrivial=[op for op in cfg["operators"] if 0<len(kill_sets[digest(op)])<len(bounds["environments"])]
    hom_results=[]
    for left,right in list(combinations(nontrivial,2))[:cfg["max_HOM"]]:
        hom_models=[]
        for block in population:
            job=replace(block["original_spec"],operators=(left,right))
            hom_models.append((job,runner.run(job)))
        hom_kills=[]
        comparisons=[]
        for ei,point in enumerate(bounds["environments"]):
            originals,mutants=[],[]
            for block,(job,trained) in zip(population,hom_models):
                o=_cached_eval(adapter,root,block["original"]["model"],block["original_spec"].training_id,seeds,_environment(point),"rlmutation_native_testing")
                m=_cached_eval(adapter,root,trained["model"],job.training_id,seeds,_environment(point),"rlmutation_native_testing")
                originals.append(float(np.mean([r["return"] for r in o])))
                mutants.append(float(np.mean([r["return"] for r in m])))
            verdict=source_gaussian_glm(originals,mutants,cfg["alpha"])
            comparisons.append({"environment_index":ei,"source_glm":verdict,
                                "paired_sensitivity_pvalue":exact_paired_mean(originals,mutants)})
            if verdict["native_killed"] is True: hom_kills.append(ei)
        hom_results.append({"operators":[left,right],"training_ids":[j.training_id for j,_ in hom_models],"comparisons":comparisons,
                            "relations":mutation_relations([kill_sets[digest(left)],kill_sets[digest(right)]],hom_kills)})
    return {"framework":"RLMutation","status":"complete_declared_continuation_population","native_unit":"mutation_program_population",
            "native_alarm":None,"training_blocks":cfg["training_blocks"],"FOM_results":results,"bounds":bounds,
            "nontrivial_FOM":nontrivial,"HOM_results":hom_results,"HOM_limit":cfg["max_HOM"],
            "scope":"Native mutation procedures on explicitly identified continuation programs; not full historical-training mutants",
            "source_killing_rules":"Gaussian GLM+effect+power and population ratio rule retained separately",
            "paired_block_sensitivity":"reported separately because shared initialization/reset seeds induce pairing"}


def _run_muprl(adapter,runner,root,cfg,mode,first_block):
    spec=base_spec(adapter,cfg)
    operators=_mutation_configs(cfg,spec.episodes)
    blocks=[first_block] if mode=="validate_first" else list(range(1,cfg["training_blocks"]+1))
    population=_train_population(runner,spec,operators,blocks,root,"μPRL",cfg)
    if mode=="validate_first":
        return {"framework":"μPRL","status":"pending_training_population","native_unit":"mutation_program_population",
                "native_alarm":None,"completed_block":first_block,"required_blocks":cfg["training_blocks"],
                "pairs":[{k:v for k,v in pair.items() if not k.endswith("_model")} for pair in population[0]["pairs"]]}
    # A source-native fixed suite is permitted; it is not a nineteenth benchmark.
    # Any compatible generated suite can be supplied without retraining pairs.
    suites=cfg.get("test_suites") or {"native_fixed_reset_suite":[_seed(spec.seed,"muprl_heldout",i) for i in range(cfg["evaluation_episodes"])]}
    configurations=[]
    for oi,op in enumerate(operators):
        _native_deadline(adapter,"committed_muPRL_configuration",next_configuration=oi)
        training_pairs=[block["pairs"][oi]["training_replay"] for block in population]
        filtering=muprl_population(training_pairs,cfg["training_blocks"],cfg["alpha"],cfg["kill_rate_threshold"],cfg["triviality_threshold"])
        killable=filtering["native_alarm"]
        eligible=killable is True and filtering["trivial"] is False
        suite_results=[]
        if eligible:
            for suite_name,suite_seeds in suites.items():
                measured=[]
                for block in population:
                    pair=block["pairs"][oi]
                    o=_cached_eval(adapter,root,pair["original_model"],pair["original_training_id"],suite_seeds,{},"muprl_test_suite")
                    m=_cached_eval(adapter,root,pair["mutant_model"],pair["mutant_training_id"],suite_seeds,{},"muprl_test_suite")
                    measured.append(muprl_pair([r["failure"] for r in o],[r["failure"] for r in m],cfg["alpha"]))
                outcome=muprl_population(measured,cfg["training_blocks"],cfg["alpha"],cfg["kill_rate_threshold"],cfg["triviality_threshold"])
                suite_results.append({"suite":suite_name,"suite_id":digest(list(suite_seeds)),"result":outcome,"pair_results":measured})
        configurations.append({"operator":op,"training_filter":filtering,"killable":killable,
                               "likely_equivalent":False if killable is True else True if killable is False else None,
                               "eligible_after_filtering":eligible,"suite_results":suite_results,
                               "exclusion_reason":None if eligible else "trivial" if filtering["trivial"] is True else "likely_equivalent" if killable is False else "inconclusive_filter"})
    scores=[]
    for suite in suites:
        per_operator={}
        for config in configurations:
            for outcome in config["suite_results"]:
                if outcome["suite"]==suite:
                    per_operator.setdefault(config["operator"]["name"],[]).append(outcome["result"]["source_killing_rate"])
        operator_scores={k:float(np.mean(v)) for k,v in per_operator.items() if v and all(x is not None for x in v)}
        scores.append({"suite":suite,"mutation_score":float(np.mean(list(operator_scores.values()))) if operator_scores else None,
                       "operator_scores":operator_scores,"undefined_reason":None if operator_scores else "no_killable_nontrivial_operator_configuration"})
    return {"framework":"μPRL","status":"complete_declared_continuation_population","native_unit":"mutation_program_population",
            "native_alarm":None,"training_blocks":cfg["training_blocks"],"configurations":configurations,"test_suite_mutation_scores":scores,
            "source_pair_rule":"two-sided Fisher exact, exclude weaker originals, killed if killing rate >= 0.5",
            "triviality_rule":"mean mutant failures on original-success training configurations > 0.9",
            "scope":"Matched independent continuation pairs conditional on one identified pretrained checkpoint"}


def execute_native(framework,adapter,artifact_root,settings=None,mode="continue_campaign",first_block=1):
    """Execute a complete supported native flow with explicit bounded jobs.

    For learning consumers set allow_native_learning=True only after inspecting
    the saved workload/profile. This operational switch does not change a
    method or manufacture a native result when learning has not been run.
    CUSUM fitting does not train the expensive base subject and needs no switch.
    """
    if framework not in NATIVE_DEFAULTS:
        raise ValueError(f"Unknown native framework {framework}")
    if mode not in {"preflight","profile","validate_first","continue_campaign","analyze_only"}:
        raise ValueError("Unsupported native mode")
    cfg={**default_settings(framework),**(settings or {})}
    root=Path(artifact_root)
    identity={"framework":framework,"checkpoint_sha256":_meta(adapter,"checkpoint_sha256"),
              "controller_id":_meta(adapter,"controller_id"),"source_hash":_meta(adapter,"source_hash"),
              "settings":{k:v for k,v in cfg.items() if k not in {"allow_native_learning","allow_HOM_learning"}}}
    # The analysis path is strictly read-only: even creating directories or
    # rewriting the plan would violate the separate analysis contract.
    protocol=digest(identity)
    report_path=root/"native_reports"/(framework.replace("/","_")+"_"+protocol[:16]+".json")
    if mode=="analyze_only":
        return json.loads(report_path.read_text()) if report_path.exists() else {
            "framework":framework,"status":"not_executed","native_alarm":None,"protocol_id":protocol}
    if mode in {"validate_first","continue_campaign"} and report_path.exists():
        existing=json.loads(report_path.read_text())
        if existing.get("protocol_id")!=protocol:
            raise ValueError("Native report identity conflict")
        status=existing.get("status","")
        if status.startswith("complete") or (framework=="CUSUM-RL" and status.startswith(("computed","inconclusive"))):
            return {**existing,"reused_native_report":True,"new_physical_executions":0}
    root.mkdir(parents=True,exist_ok=True)
    plan=native_workload_plan(framework,adapter,cfg,mode,first_block)
    atomic_json(root/"native_plans"/(framework+"_"+protocol[:16]+".json"),{"protocol_id":protocol,"identity":identity,"plan":plan})
    if mode=="preflight":
        return {"framework":framework,"status":"planned","protocol_id":protocol,"plan":plan}
    if mode=="profile":
        # Profiling is an explicit separate clone with a tiny bounded program.
        # It cannot write production artifacts or count as an independent block.
        if framework=="CUSUM-RL":
            development={**cfg,"auxiliary_episodes":10,"bootstrap_samples":64}
            return _run_cusum(adapter,root/"development_profile",development)
        spec=replace(base_spec(adapter,cfg),episodes=2,min_replay_episodes=1,updates_per_episode=2,batch_size=4)
        runner=NativeJobRunner(adapter,root/"development_profile"/"training",getattr(adapter,"progress",None))
        before=time.perf_counter();result=runner.run(spec)
        return {"framework":framework,"status":"development_profile_complete","production":False,
                "training_id":spec.training_id,"wall_seconds":time.perf_counter()-before,
                "environment_steps":result["environment_steps"],"updates":result["completed_updates"],
                "extrapolation_note":"Two-episode probe; longer episodes/replay growth make linear extrapolation uncertain"}
    if framework!="CUSUM-RL" and not cfg.get("allow_native_learning",False):
        return {"framework":framework,"status":"native_learning_not_launched","native_alarm":None,"protocol_id":protocol,
                "reason":"Declared finite continuation plan must be selected after actual-subject profiling","plan":plan}
    # Protocol-scoped assay state prevents stale settings from mixing. Shared
    # content-identified learner artifacts still live above this assay scope.
    assay=root/"assays"/protocol
    assay.mkdir(parents=True,exist_ok=True)
    runner=NativeJobRunner(adapter,root/"training",getattr(adapter,"progress",None))
    fn={"F-Oracle":_run_foracle,"AlphaTest":_run_alpha,"RLMutation":_run_rlmutation,"μPRL":_run_muprl}
    if framework=="CUSUM-RL":
        result=_run_cusum(adapter,assay,cfg)
    else:
        result=fn[framework](adapter,runner,assay,cfg,mode,first_block)
    if framework=="AlphaTest" and result.get("search"):
        result["heatmap"]=alpha_heatmap(result["search"],cfg["base_point"],cfg["upper_point"])
    result.update(protocol_id=protocol,subject_id="muzero_cartpole",controller_id=_meta(adapter,"controller_id"),
                  independent_unit="dataset" if framework=="CUSUM-RL" else "native_learning_block_or_program_population",
                  tester_repetitions_do_not_create_new_training_pairs=True)
    atomic_json(report_path,result)
    return result


def alpha_heatmap(search, lower=(1.0,.1), upper=(10.0,4.0), grid_size=40):
    """AlphaTest section 3.4 simultaneous-neighbour interpolation.

    Observed cells and interpolated cells remain distinguishable. These are
    method-defined estimates over the declared two-parameter domain, not new
    executed environments or confidence bounds.
    """
    low,high=np.asarray(lower,float),np.asarray(upper,float)
    if grid_size<2 or np.any(high<=low): raise ValueError("Invalid AlphaTest interpolation domain")
    maps=[np.full((grid_size,grid_size),np.nan),np.full((grid_size,grid_size),np.nan)]
    bins=[{},{}]
    for p in search["points"]:
        if p.get("adaptation_probability") is None: continue
        index=tuple(np.clip(np.rint((np.asarray(p["parameters"])-low)/(high-low)*(grid_size-1)).astype(int),0,grid_size-1))
        bins[0].setdefault(index,[]).append(p["adaptation_probability"])
        if p.get("regression_probability") is not None: bins[1].setdefault(index,[]).append(p["regression_probability"])
    observed=[]
    for grid,known in zip(maps,bins):
        for index,values in known.items():grid[index]=np.mean(values)
        observed.append(np.isfinite(grid).copy())
        if not np.isfinite(grid).any():continue
        while np.isnan(grid).any():
            previous=grid.copy();sums=np.zeros_like(grid);counts=np.zeros_like(grid)
            for dx,dy in product((-1,0,1),repeat=2):
                if dx==dy==0:continue
                src=(slice(max(0,dx),min(grid_size,grid_size+dx)),slice(max(0,dy),min(grid_size,grid_size+dy)))
                dst=(slice(max(0,-dx),min(grid_size,grid_size-dx)),slice(max(0,-dy),min(grid_size,grid_size-dy)))
                values=previous[src];valid=np.isfinite(values)
                sums[dst]+=np.where(valid,values,0);counts[dst]+=valid
            fill=np.isnan(previous)&(counts>0)
            if not fill.any():break
            grid[fill]=sums[fill]/counts[fill]
    finite=np.isfinite(maps[0]);adapted=finite&(maps[0]>.5)
    def clean(a):return [[float(v) if np.isfinite(v) else None for v in row] for row in a]
    return {"adaptation_probability":clean(maps[0]),"regression_probability":clean(maps[1]),
            "adaptation_observed":observed[0].tolist(),"regression_observed":observed[1].tolist(),
            "lower":low.tolist(),"upper":high.tolist(),"grid_size":grid_size,
            "adaptation_volume_estimate":float(adapted.mean()) if finite.all() else None,
            "anti_regression_volume_estimate":float((adapted&(maps[1]<=.5)).mean()) if np.isfinite(maps[1]).all() else None,
            "interpretation":"source interpolation estimator, not additional executed points; exploratory finite search only"}
