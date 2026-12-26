"""Audited native statistical mechanisms for PETS-Pendulum.

AdaStop: supplied paper Equations 7--9 / Algorithm 3. Core sequential
permutation implementation adapted from the supplied Taxi reference after
checking paper semantics; fixed-checkpoint score populations are declared by
its caller. Other mechanisms are implemented directly from the cited papers.
"""
from __future__ import annotations
from copy import deepcopy
import hashlib
import json
import math
import numpy as np
from scipy import stats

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


def stable_id(value, prefix="id"):
    blob = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return prefix + "_" + hashlib.sha256(blob).hexdigest()[:24]


def seed_for(*parts):
    return int(stable_id(parts).split("_")[-1][:8], 16)


def physical_distance(left, right):
    """Declared continuous cylinder metric, without rounded observation hashes."""
    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    difference = left - right
    angle = (difference[..., 0] + np.pi) % (2 * np.pi) - np.pi
    return np.sqrt((angle / np.pi) ** 2 + (difference[..., 1] / 8.0) ** 2)


def fuzzy_membership(physical_states, actions, recipe):
    """F-Oracle Eqs 3--7, including half-minimum-separation support.

    The paper permits application-defined metrics and decreasing membership
    functions. Angular wrapping preserves the Pendulum state's topology.
    """
    states = np.asarray(physical_states, dtype=float)
    acts = np.asarray(actions, dtype=float).reshape(-1)
    anchors = np.asarray(recipe["anchors"], dtype=float)
    intended = np.asarray(recipe["actions"], dtype=float)
    if states.ndim != 2 or states.shape[1] != 2 or len(acts) != len(states):
        raise ValueError("Fuzzy compliance needs physical states [T,2] and scalar actions")
    if len(anchors) < 2 or intended.shape != (len(anchors),):
        raise ValueError("At least two distinct intended-policy anchors are required")
    distances = physical_distance(states[:, None, :], anchors[None, :, :])
    closest = distances.argmin(axis=1)
    distance = distances[np.arange(len(states)), closest]
    radius = float(recipe["state_radius"])
    if not radius > 0:
        raise ValueError("Intended-policy anchor separation must be positive")
    mu_state = np.where(distance <= radius, np.exp(-distance / radius), 0.0)
    scale = float(recipe.get("action_scale", 4.0))
    if scale <= 0:
        raise ValueError("Action membership scale must be positive")
    mu_action = np.maximum(1.0 - np.abs(acts - intended[closest]) / scale, 0.0)
    return mu_state, mu_action, mu_state * mu_action


def fuzzy_reward(physical_states, actions, recipe):
    product = fuzzy_membership(physical_states, actions, recipe)[2]
    return float(recipe.get("reward_scale", 1.0)) * product + float(recipe.get("reward_offset", -1.0))


def fuzzy_compliance(epoch_traces, recipe, state_threshold=0.1):
    """Algorithm 2 state-membership filter, rather than contradictory Eq.9.

    The source returns 0 when no eligible step was visited. Keep that exact
    source value alongside the support count; callers must not mistake a flat
    unsupported series for positive independent validation of a program.
    """
    series, counts = [], []
    for trace in epoch_traces:
        states = trace.get("physical_states")
        if states is None:
            obs = np.asarray(trace["observations"], dtype=float)
            states = np.column_stack((np.arctan2(obs[:, 1], obs[:, 0]), obs[:, 2]))
        actions = np.asarray(trace["actions"], dtype=float).reshape(-1)
        states = np.asarray(states, dtype=float)[:len(actions)]
        ms, _, product = fuzzy_membership(states, actions, recipe)
        selected = ms >= state_threshold
        count = int(np.count_nonzero(selected))
        counts.append(count)
        series.append(float(product[selected].mean()) if count else 0.0)
    return {"series": series, "eligible_step_counts": counts,
            "filter": "mu_state >= theta (Algorithm 2)",
            "zero_support_epochs": int(np.count_nonzero(np.asarray(counts) == 0))}


def fuzzy_trend(series, window=5, epsilon=0.01):
    """F-Oracle Algorithm 3, with its declared finite-window convergence rule."""
    x = np.asarray(series, dtype=float)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all():
        return {"native_pass": None, "reason": "fewer_than_two_finite_epochs",
                "slope": None, "convergence_index": None}
    if not 1 <= window < len(x) or epsilon <= 0:
        raise ValueError("Trend window must be smaller than the epoch count")
    slope = float(stats.linregress(np.arange(len(x)), x).slope)
    convergence = next((i for i in range(len(x) - window + 1)
                        if np.ptp(x[i:i + window]) <= epsilon), None)
    result = {"slope": slope, "convergence_index": convergence,
              "window": int(window), "epsilon": float(epsilon), "lower_bound": None}
    if slope < 0:
        return {**result, "native_pass": False, "reason": "negative_global_learning_trend"}
    if convergence is None:
        return {**result, "native_pass": True, "reason": "nonnegative_trend_not_yet_converged"}
    lower = float(x[convergence] - np.ptp(x[convergence:convergence + window]))
    consecutive = 0
    for value in x[convergence + 1:]:
        consecutive = consecutive + 1 if value < lower else 0
        if consecutive >= window:
            return {**result, "lower_bound": lower, "native_pass": False,
                    "reason": "consecutive_post_convergence_violations"}
    return {**result, "lower_bound": lower, "native_pass": True,
            "reason": "nonnegative_trend_no_post_convergence_violation"}


def pendulum_sieve(states, angular_order=2, velocity_order=2):
    """Fourier-in-angle x Legendre-in-velocity sieve from source allowed bases.

    The basis dimension is (1+2*angular_order)*(velocity_order+1). No action
    discretization occurs here; finite action indicators are explicit below.
    """
    x = np.asarray(states, dtype=float)
    if x.shape[-1] == 3:
        theta, omega = np.arctan2(x[..., 1], x[..., 0]), x[..., 2]
    elif x.shape[-1] == 2:
        theta, omega = x[..., 0], x[..., 1]
    else:
        raise ValueError("CUSUM states must be legitimate physical or cosine/sine states")
    angular = [np.ones_like(theta)]
    for k in range(1, int(angular_order) + 1):
        angular.extend([np.sin(k * theta), np.cos(k * theta)])
    velocity = np.polynomial.legendre.legvander(omega / 8.0, int(velocity_order))
    return (np.stack(angular, axis=-1)[..., :, None] * velocity[..., None, :]).reshape(*theta.shape, -1)


def action_basis(phi, action_indices, actions):
    phi = np.asarray(phi, dtype=float)
    idx = np.asarray(action_indices, dtype=int)
    eye = np.eye(actions, dtype=float)[idx]
    return (eye[..., :, None] * phi[..., None, :]).reshape(*idx.shape, -1)


def fitted_q_iteration(states, next_states, action_indices, rewards, action_count,
                       gamma=0.95, angular_order=2, velocity_order=2,
                       max_iterations=2000, tolerance=1e-7, heartbeat=None):
    """Source Eq.5/10/11 sieve FQI, unregularized for native inference.

    Time-limit truncation is an observation-window boundary, not an absorbing
    state. The source infinite-horizon null uses the observed next state even
    at the end of each 200-step sample. No fabricated terminal mask is used.
    """
    phi = pendulum_sieve(states, angular_order, velocity_order)
    next_phi = pendulum_sieve(next_states, angular_order, velocity_order)
    index = np.asarray(action_indices, dtype=int).reshape(-1)
    reward = np.asarray(rewards, dtype=float).reshape(-1)
    x = action_basis(phi, index, action_count)
    n, dimension = x.shape
    if not (0 < gamma < 1) or n != len(reward) or not np.isfinite(x).all():
        raise ValueError("Invalid FQI inputs")
    counts = np.bincount(index, minlength=action_count)
    rank = int(np.linalg.matrix_rank(x))
    if rank < dimension or np.any(counts < phi.shape[-1] + 2):
        return {"eligible": False, "reason": "insufficient_action_basis_support",
                "rank": rank, "dimension": dimension, "action_counts": counts.tolist()}
    gram = x.T @ x
    eigenvalues = np.linalg.eigvalsh(gram / n)
    condition = float(np.linalg.cond(gram))
    if eigenvalues[0] <= 1e-10 or condition > 1e12:
        return {"eligible": False, "reason": "ill_conditioned_design",
                "condition_number": condition, "min_eigenvalue": float(eigenvalues[0])}
    inverse = np.linalg.inv(gram)
    beta = np.zeros(dimension)
    converged = False
    for iteration in range(int(max_iterations)):
        q_next = next_phi @ beta.reshape(action_count, -1).T
        target = reward + gamma * np.max(q_next, axis=1)
        new_beta = inverse @ (x.T @ target)
        if not np.isfinite(new_beta).all() or np.max(np.abs(new_beta)) > 1e12:
            return {"eligible": False, "reason": "divergent_fqi", "iterations": iteration + 1}
        change = float(np.max(np.abs(x @ (new_beta - beta))))
        beta = new_beta
        if heartbeat is not None and iteration % 20 == 0:
            heartbeat(fqi_iteration=iteration + 1, fqi_prediction_change=change)
        if change <= tolerance:
            converged = True
            break
    if not converged:
        return {"eligible": False, "reason": "fqi_not_converged",
                "iterations": int(max_iterations), "prediction_change": change}
    q_next = next_phi @ beta.reshape(action_count, -1).T
    best = np.argmax(q_next, axis=1)
    sorted_q = np.sort(q_next, axis=1)
    action_gaps = sorted_q[:, -1] - sorted_q[:, -2]
    greedy_x = action_basis(next_phi, best, action_count)
    td = reward + gamma * q_next[np.arange(n), best] - x @ beta
    w = x.T @ (x - gamma * greedy_x) / n
    w_rank = int(np.linalg.matrix_rank(w))
    w_condition = float(np.linalg.cond(w))
    if w_rank < dimension or w_condition > 1e12:
        return {"eligible": False, "reason": "singular_bellman_influence_matrix",
                "rank": w_rank, "dimension": dimension, "condition_number": w_condition}
    residual_rms = float(np.sqrt(np.mean(td ** 2)))
    if residual_rms <= 1e-8:
        return {"eligible": False, "reason": "degenerate_zero_td_multiplier",
                "td_rms": residual_rms}
    if np.any(action_gaps <= 1e-8):
        return {"eligible": False, "reason": "estimated_optimal_action_not_unique",
                "min_action_gap": float(np.min(action_gaps))}
    influence = (x * td[:, None]) @ np.linalg.inv(w).T / n
    return {"eligible": True, "beta": beta, "influence": influence,
            "rank": rank, "dimension": dimension, "iterations": iteration + 1,
            "condition_number": condition, "bellman_condition_number": w_condition,
            "td_rms": residual_rms, "min_action_gap": float(np.min(action_gaps)),
            "action_counts": counts.tolist(), "n": int(n)}


def cusum_l1_test(trajectories, grid, seed=0, splits=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8),
                  gamma=0.95, angular_order=2, velocity_order=2,
                  bootstrap_samples=2000, bootstrap_batch=32,
                  max_iterations=2000, tolerance=1e-7, heartbeat=None):
    """CUSUM-RL Eq.7 with FQI and common Gaussian multipliers, Eqs.12--14.

    Each input trace is an independent, equally long trajectory. Segmentation
    uses *within-trajectory physical time*, not a concatenated bag of episodes.
    Action-grid restriction is part of the separate auxiliary-MDP identity.
    Returns an inconclusive decision when observable inference premises fail.
    """
    if len(trajectories) < 2:
        return {"status": "inconclusive", "reason": "fewer_than_two_independent_trajectories", "p_value": None}
    grid = np.asarray(grid, dtype=float)
    if len(grid) < 2 or np.any(np.diff(grid) <= 0) or grid[0] < -2 or grid[-1] > 2:
        raise ValueError("Declare a sorted, unique physical torque grid inside [-2,2]")
    lengths = [len(t["actions"]) for t in trajectories]
    if len(set(lengths)) != 1:
        return {"status": "inconclusive", "reason": "unequal_observation_window_lengths", "p_value": None}
    T, N = lengths[0], len(trajectories)
    states = np.stack([np.asarray(t["observations"], float)[:-1] for t in trajectories])
    next_states = np.stack([np.asarray(t["observations"], float)[1:] for t in trajectories])
    actions = np.stack([np.asarray(t["actions"], float).reshape(-1) for t in trajectories])
    rewards = np.stack([np.asarray(t["rewards"], float) for t in trajectories])
    index = np.argmin(abs(actions[..., None] - grid), axis=-1)
    projection_error = abs(actions - grid[index])
    if np.max(projection_error) > 1e-7:
        return {"status": "inconclusive", "reason": "dataset_actions_not_on_declared_grid",
                "max_grid_error": float(projection_error.max()), "p_value": None}
    phi = pendulum_sieve(states.reshape(-1, 3), angular_order, velocity_order)
    domain = action_basis(phi, index.reshape(-1), len(grid))
    split_times = sorted(set(int(float(f) * T) for f in splits))
    if not split_times or any(u <= 0 or u >= T for u in split_times):
        raise ValueError("CUSUM split fractions must be strictly interior")
    fits, diagnostics, observed_by_split = [], [], []
    for u in split_times:
        pair, diag = [], {"split_time": u}
        for tag, sl in (("before", slice(0, u)), ("after", slice(u, T))):
            fit = fitted_q_iteration(states[:, sl].reshape(-1, 3), next_states[:, sl].reshape(-1, 3),
                                     index[:, sl].reshape(-1), rewards[:, sl].reshape(-1), len(grid),
                                     gamma, angular_order, velocity_order, max_iterations, tolerance, heartbeat)
            diag[tag] = {k: v for k, v in fit.items() if k not in {"beta", "influence"}}
            if not fit["eligible"]:
                diagnostics.append(diag)
                return {"status": "inconclusive", "reason": fit["reason"], "p_value": None,
                        "split_diagnostics": diagnostics, "statistic": None,
                        "dataset_trajectories": N, "window_steps": T}
            pair.append(fit)
        tau = math.sqrt(u * (T - u)) / T
        value = tau * float(np.mean(np.abs(domain @ (pair[0]["beta"] - pair[1]["beta"]))))
        observed_by_split.append(value)
        fits.append((u, tau, pair))
        diagnostics.append(diag)
    observed = max(observed_by_split)
    rng = np.random.default_rng(seed)
    boot = []
    # Reuse each multiplier draw for every candidate split. Independent draws
    # per split would miscalibrate the maximum over the scan.
    for start in range(0, int(bootstrap_samples), int(bootstrap_batch)):
        B = min(int(bootstrap_batch), int(bootstrap_samples) - start)
        noise = rng.standard_normal((B, N, T))
        maxima = np.zeros(B)
        for u, tau, pair in fits:
            difference = noise[:, :, :u].reshape(B, -1) @ pair[0]["influence"]
            difference -= noise[:, :, u:].reshape(B, -1) @ pair[1]["influence"]
            # Chunk the empirical-domain average without subsampling it.
            accum = np.zeros(B)
            for j in range(0, len(domain), 2048):
                accum += np.abs(difference @ domain[j:j + 2048].T).sum(axis=1)
            maxima = np.maximum(maxima, tau * accum / len(domain))
        boot.extend(maxima.tolist())
        if heartbeat is not None:
            heartbeat(bootstrap_completed=len(boot), bootstrap_total=int(bootstrap_samples))
    boot = np.asarray(boot)
    p_source = float(np.mean(boot > observed))
    # Source Eq.14 is kept; plus-one is a labelled finite-bootstrap diagnostic.
    p_plus = float((1 + np.count_nonzero(boot >= observed)) / (len(boot) + 1))
    return {"status": "conditional_asymptotic_decision", "statistic": float(observed),
            "statistic_type": "source_Eq7_empirical_L1", "p_value": p_source,
            "p_value_plus_one": p_plus, "source_reject_alpha_0_05": bool(p_source < 0.05),
            "split_times": split_times, "observed_by_split": observed_by_split,
            "split_diagnostics": diagnostics, "bootstrap_samples": len(boot),
            "bootstrap_quantiles": {str(q): float(np.quantile(boot, q)) for q in (0.5, 0.9, 0.95, 0.99)},
            "estimated_change_time": split_times[int(np.argmax(observed_by_split))],
            "dataset_trajectories": N, "window_steps": T,
            "premises_not_empirically_proved": ["sieve approximation rate", "asymptotic sample adequacy",
                                               "global unique optimal policy", "mixing and smoothness"],
            "native_continuous_action_subject_claim": False}


def rlmutation_source_test(original_scores, mutant_scores, alpha=0.05,
                           effect_threshold=0.5, minimum_power=0.8):
    """RLMutation source Gaussian-GLM + |Cohen d|; no fabricated zero variance.

    Retains the author's d-as-FTestAnovaPower effect convention separately from
    a corrected two-group d/2 power diagnostic. This does not average p-values.
    """
    x, y = np.asarray(original_scores, float), np.asarray(mutant_scores, float)
    n, m = len(x), len(y)
    if n < 2 or m < 2 or not np.isfinite(x).all() or not np.isfinite(y).all():
        return {"status": "pending_population", "native_killed": None, "p_value": None,
                "reason": "at_least_two_finite_independent_training_scores_per_group", "n_original": n, "n_mutant": m}
    pooled_var = ((n - 1) * np.var(x, ddof=1) + (m - 1) * np.var(y, ddof=1)) / (n + m - 2)
    if pooled_var <= 1e-20:
        return {"status": "inconclusive", "native_killed": None, "p_value": None,
                "reason": "undefined_Gaussian_GLM_variance_and_Cohen_d", "n_original": n, "n_mutant": m}
    d = abs(float(x.mean() - y.mean())) / math.sqrt(pooled_var)
    z = float(y.mean() - x.mean()) / math.sqrt(pooled_var * (1 / n + 1 / m))
    p = float(2 * stats.norm.sf(abs(z)))
    # Analytic two-group noncentral F power, equal to FTestAnovaPower with
    # k_groups=2. Avoid importing an entire GLM stack to fit a binary predictor
    # whose Gaussian model has this closed-form coefficient and covariance.
    critical = stats.f.isf(alpha, 1, n + m - 2)
    def power_for_f(effect):
        noncentrality = (n + m) * effect * effect
        value = (stats.f.sf(critical, 1, n + m - 2) if noncentrality == 0 else
                 stats.ncf.sf(critical, 1, n + m - 2, noncentrality))
        return float(value) if np.isfinite(value) and 0 <= value <= 1 else None
    source_power = power_for_f(d)
    corrected_power = power_for_f(d / 2)
    killed = bool(p < alpha and d >= effect_threshold)
    ratio = None
    ratio_reason = "negative_Pendulum_returns_make_the_source_ratio_threshold_direction_uninterpretable"
    if np.all(x > 0) and np.all(y >= 0) and n == m:
        ratio = float(np.mean(y / x < 0.9))
        ratio_reason = None
    return {"status": "complete", "native_killed": killed, "p_value": p, "cohen_d": d,
            "source_gaussian_glm_statistic": z, "source_power_d_as_f": source_power,
            "source_power_eligible": bool(source_power >= minimum_power) if source_power is not None else None,
            "corrected_two_group_power_d_over_2": corrected_power,
            "native_killed_after_source_power_filter": killed if source_power is not None and source_power >= minimum_power else None,
            "mean_original": float(x.mean()), "mean_mutant": float(y.mean()),
            "n_original": n, "n_mutant": m, "ratio_rule_proportion": ratio,
            "ratio_rule_undefined_reason": ratio_reason,
            "direction": "mutant_lower" if y.mean() < x.mean() else "mutant_higher_or_equal"}


def muprl_pair_test(original_failures, mutant_failures, alpha=0.05):
    """Source Fisher killing and an additional paired-input diagnostic.

    Primary output preserves μPRL's published Fisher test; exact McNemar is
    explicitly a supplementary dependence-aware test for the paired suite.
    """
    original = np.asarray(original_failures, dtype=bool)
    mutant = np.asarray(mutant_failures, dtype=bool)
    if original.shape != mutant.shape or original.ndim != 1 or not len(original):
        raise ValueError("μPRL pair needs equal, nonempty matched evaluation suites")
    fo, fm = int(original.sum()), int(mutant.sum())
    table = [[len(original) - fo, fo], [len(mutant) - fm, fm]]
    p_fisher = float(stats.fisher_exact(table, alternative="two-sided").pvalue)
    new_failure = int(np.count_nonzero(~original & mutant))
    repaired = int(np.count_nonzero(original & ~mutant))
    discordant = new_failure + repaired
    p_mcnemar = float(stats.binomtest(new_failure, discordant, 0.5).pvalue) if discordant else 1.0
    weaker = fo > fm
    successes = int(np.count_nonzero(~original))
    trivial_fraction = new_failure / successes if successes else None
    return {"n": len(original), "original_failures": fo, "mutant_failures": fm,
            "fisher_p_value": p_fisher, "native_killed": bool(p_fisher < alpha and not weaker),
            "original_weaker": weaker, "paired_mcnemar_p_value": p_mcnemar,
            "paired_killed_diagnostic": bool(p_mcnemar < alpha and not weaker),
            "mutant_failure_given_original_success": trivial_fraction,
            "original_success_denominator": successes,
            "triviality_undefined_reason": "original_never_succeeded" if not successes else None,
            "contingency": table, "discordant_new_failure": new_failure, "discordant_repaired": repaired}


def muprl_population(pair_results, required_pairs=10, kill_rate_threshold=0.5, triviality_threshold=0.9):
    if len(pair_results) < required_pairs:
        return {"status": "pending_population", "required_pairs": int(required_pairs),
                "observed_pairs": len(pair_results), "kill_rate": None,
                "killable": None, "trivial": None, "likely_equivalent": None}
    if len(pair_results) != required_pairs:
        raise ValueError("Unexpected number of independent training pairs")
    valid = [p for p in pair_results if not p["original_weaker"]]
    fractions = [p["mutant_failure_given_original_success"] for p in pair_results]
    if not valid:
        return {"status": "inconclusive", "reason": "all_originals_weaker_than_mutants",
                "kill_rate": None, "killable": None, "trivial": None, "likely_equivalent": None}
    rate = float(np.mean([p["native_killed"] for p in valid]))
    all_triviality_known = all(v is not None for v in fractions)
    mean_triviality = float(np.mean(fractions)) if all_triviality_known else None
    return {"status": "complete" if all_triviality_known else "inconclusive_triviality",
            "observed_pairs": len(pair_results), "eligible_pairs": len(valid),
            "weaker_original_pairs_excluded": len(pair_results) - len(valid),
            "kill_rate": rate, "killable": bool(rate >= kill_rate_threshold),
            "likely_equivalent": bool(rate < kill_rate_threshold),
            "kill_rate_threshold": float(kill_rate_threshold), "triviality_threshold": float(triviality_threshold),
            "triviality_fraction": mean_triviality,
            "trivial": bool(mean_triviality > triviality_threshold) if mean_triviality is not None else None,
            "triviality_reason": None if all_triviality_known else "original_success_denominator_missing_in_some_pairs"}

