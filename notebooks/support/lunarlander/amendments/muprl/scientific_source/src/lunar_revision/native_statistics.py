"""AdaStop's sequential permutation test on fixed LunarLander policy score laws.

The statistical mechanism follows AdaStop, Equations (7)--(9), Algorithm 3.
Here a score is an independently reset episode return from a fixed policy.
This conditional use does not infer performance over independent training runs.
The module does not call a failure oracle a permutation-test rejection.
"""

from copy import deepcopy
from time import perf_counter, process_time

import numpy as np

from .native_learning import seed_for


def default_settings():
    return {"score_budget": 1500, "scores_per_arm_per_look": 10,
            "permutations": 10000, "alpha": 0.05,
            "score": "undiscounted_episode_return",
            "population": "independent_resets_conditional_on_two_frozen_checkpoints"}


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

    All arms provide equally sized independent blocks. The default assay uses a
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


def fuzzy_trend(series, window=3, epsilon=0.01):
    """F-Oracle Algorithm 3, including the zero-slope/no-convergence branches.

    Algorithm 2 tests state membership while Eq. 9 tests step membership.
    The caller explicitly records its chosen Algorithm-2 interpretation.
    """
    y = np.asarray(series, float)
    if y.ndim != 1 or not np.isfinite(y).all() or len(y) < max(2, int(window)):
        return {"native_pass": None, "status": "insufficient_finite_training_epochs"}
    slope = float(np.polyfit(np.arange(len(y)), y, 1)[0])
    convergence = next((i for i in range(len(y)-window+1)
                        if np.ptp(y[i:i+window]) <= epsilon), None)
    if slope < -1e-12:
        return {"native_pass": False, "status": "negative_compliance_slope", "slope": slope,
                "convergence_index": convergence}
    if convergence is None:
        return {"native_pass": True, "status": "nonnegative_trend_without_convergence", "slope": slope,
                "convergence_index": None}
    lower = float(y[convergence] - np.ptp(y[convergence:convergence+window]))
    consecutive = 0
    for i in range(convergence+1, len(y)):
        consecutive = consecutive + 1 if y[i] < lower else 0
        if consecutive >= window:
            return {"native_pass": False, "status": "post_convergence_abnormality", "slope": slope,
                    "convergence_index": convergence, "lower_bound": lower, "violation_epoch": i}
    return {"native_pass": True, "status": "nonnegative_stable_trend", "slope": slope,
            "convergence_index": convergence, "lower_bound": lower}


def paired_binary_evidence(original_failures, mutant_failures, alpha=0.05):
    from scipy.stats import fisher_exact, binomtest
    x, y = np.asarray(original_failures, bool), np.asarray(mutant_failures, bool)
    if x.ndim != 1 or x.shape != y.shape or not len(x):
        raise ValueError("μPRL requires nonempty matched failure vectors")
    b, c = int(np.sum(~x & y)), int(np.sum(x & ~y))
    fisher = float(fisher_exact([[int(x.sum()), int((~x).sum())],
                                [int(y.sum()), int((~y).sum())]], alternative="two-sided").pvalue)
    paired = float(binomtest(b, b+c, 0.5).pvalue) if b+c else 1.0
    weaker_original = int(x.sum()) > int(y.sum())
    return {"original_failures": int(x.sum()), "mutant_failures": int(y.sum()),
            "tested_inputs": len(x), "fisher_p_value": fisher,
            "native_pair_killed": bool(not weaker_original and fisher < alpha),
            "excluded_original_weaker": weaker_original,
            "discordant_original_success_mutant_failure": b,
            "discordant_original_failure_mutant_success": c,
            "paired_mcnemar_p_value": paired,
            "paired_sensitivity_killed": bool(b > c and paired < alpha),
            "source_test_warning": "Fisher treats the two margins as independent; matched-input dependence is separately assessed by exact McNemar"}


def rlmutation_distribution(original, mutant, alpha=0.05, effect_threshold=0.5, power_threshold=0.8):
    """Native Gaussian GLM/Cohen-d killing plus correctly labelled power.

    Scores must be one summary per independently trained instance. Within-agent
    episodes are never promoted to independent training population members.
    """
    from scipy.stats import norm, f, ncf
    x, y = np.asarray(original, float), np.asarray(mutant, float)
    if min(len(x), len(y)) < 2 or not np.isfinite(x).all() or not np.isfinite(y).all():
        return {"native_killed": None, "status": "insufficient_independent_training_instances"}
    n, m = len(x), len(y)
    var = ((n-1)*x.var(ddof=1)+(m-1)*y.var(ddof=1))/(n+m-2)
    diff = float(x.mean()-y.mean())
    if var <= 0:
        return {"native_killed": False if diff == 0 else None,
                "status": "zero_within_population_variance", "mean_difference": diff,
                "p_value": 1.0 if diff == 0 else None, "cohen_d": 0.0 if diff == 0 else None}
    d = abs(diff)/np.sqrt(var)
    p = float(2*norm.sf(abs(diff)/np.sqrt(var*(1/n+1/m))))
    critical = float(f.isf(alpha, 1, n+m-2))
    corrected_power = float(1-ncf.cdf(critical, 1, n+m-2, d*d*n*m/(n+m)))
    artifact_power = float(1-ncf.cdf(critical, 1, n+m-2, d*d*(n+m)))
    native = None if artifact_power < power_threshold else bool(p < alpha and d >= effect_threshold)
    ratios = y/x if x.shape == y.shape and np.all(x > 0) else None
    return {"status": "computed" if native is not None else "inconclusive_source_power_rule",
            "native_killed": native, "p_value": p, "cohen_d": float(d),
            "mean_difference": diff, "source_artifact_power": artifact_power,
            "corrected_two_group_power": corrected_power,
            "source_ratio_kill_fraction": float(np.mean(ratios < 0.9)) if ratios is not None else None,
            "source_ratio_killed": bool(np.mean(ratios < 0.9) >= 0.8) if ratios is not None else None,
            "ratio_undefined_reason": None if ratios is not None else "Original mean returns are not all positive or groups are unmatched",
            "score_unit": "one held-out mean return per independently trained continuation branch"}


def exact_paired_mean(original, mutant):
    from itertools import product
    x, y = np.asarray(original, float), np.asarray(mutant, float)
    if x.shape != y.shape or len(x) == 0 or len(x) > 20 or not np.isfinite(x-y).all():
        raise ValueError("Exact paired sign-flip requires 1..20 finite independent matched blocks")
    diff = x-y
    observed = abs(float(diff.mean()))
    return sum(abs(float(np.dot(signs, diff)/len(diff))) >= observed-1e-12
               for signs in product([-1, 1], repeat=len(diff))) / (2**len(diff))


def _design(states, actions=None):
    states = np.asarray(states, float)
    base = np.concatenate([np.ones((*states.shape[:-1], 1)), states], axis=-1)
    if actions is None:
        return np.stack([np.concatenate([base if j == a else np.zeros_like(base) for j in range(4)], -1)
                         for a in range(4)], axis=-2)
    return np.concatenate([base*(np.asarray(actions)[..., None] == a) for a in range(4)], -1)


def _fit_linear_fqi(states, actions, rewards, next_states, terminal, settings):
    """Unregularized sieve FQI with Bellman derivative and TD influences."""
    X = _design(states, actions).reshape(-1, 36)
    Xnext = _design(next_states).reshape(-1, 4, 36)
    rewards, terminal = np.asarray(rewards).ravel(), np.asarray(terminal).ravel()
    rank = int(np.linalg.matrix_rank(X))
    condition = float(np.linalg.cond(X))
    diagnostics = {"observations": len(X), "basis_dimension": 36, "rank": rank,
                   "design_condition_number": condition,
                   "action_counts": np.bincount(np.asarray(actions).ravel(), minlength=4).tolist()}
    if rank < 36 or condition > float(settings.get("maximum_design_condition", 1e8)):
        return {"identified": False, "reason": "insufficient_action_state_design_support", **diagnostics}
    # A fixed training-calibration normalization determines the feature basis.
    # No ridge/pseudoinverse silently creates identification in missing support.
    gram = X.T@X
    projector = np.linalg.solve(gram, X.T)
    beta = np.zeros(36)
    gamma = float(settings.get("gamma", 0.99))
    tolerance = float(settings.get("fqi_tolerance", 1e-6))
    converged = False
    for iteration in range(int(settings.get("fqi_max_iterations", 500))):
        qnext = np.einsum("nad,d->na", Xnext, beta)
        target = rewards+gamma*(~terminal)*qnext.max(axis=1)
        candidate = projector@target
        error = float(np.max(np.abs(candidate-beta)))
        beta = candidate
        if not np.isfinite(beta).all() or np.max(np.abs(beta)) > float(settings.get("maximum_coefficient", 1e8)):
            return {"identified": False, "reason": "FQI_diverged", **diagnostics}
        if error <= tolerance:
            converged = True
            break
    if not converged:
        return {"identified": False, "reason": "FQI_did_not_converge", "last_error": error, **diagnostics}
    qnext = np.einsum("nad,d->na", Xnext, beta)
    greedy = np.argmax(qnext, axis=1)
    chosen = Xnext[np.arange(len(Xnext)), greedy]
    H = X.T@(X-gamma*(~terminal)[:, None]*chosen)
    hcond = float(np.linalg.cond(H))
    if np.linalg.matrix_rank(H) < 36 or hcond > float(settings.get("maximum_design_condition", 1e8)):
        return {"identified": False, "reason": "Bellman_derivative_not_identified", **diagnostics}
    residual = rewards+gamma*(~terminal)*qnext.max(axis=1)-X@beta
    influence = np.linalg.solve(H, X.T*residual[None, :])
    tied = np.sum(np.sum(np.isclose(qnext, qnext.max(axis=1, keepdims=True), rtol=0,
                                   atol=float(settings.get("greedy_tie_tolerance", 1e-8))), axis=1) > 1)
    return {"identified": True, "beta": beta, "influence": influence,
            "td_residual_rms": float(np.sqrt(np.mean(residual**2))),
            "greedy_ties": int(tied), "iterations": iteration+1,
            "Bellman_condition_number": hcond, **diagnostics}


def linear_fqi_cusum(trajectories, settings, seed, bootstrap_state=None, checkpoint=None):
    """CUSUM-RL FQI statistic and shared Gaussian multiplier bootstrap.

    Uses a predeclared common prefix window from fully executed episodes. Every
    supplied trajectory must contain that window. Short trajectories remain
    evidence and cause an inconclusive assay rather than survivorship deletion.
    The finite-dimensional additive sieve is a declared LunarLander adaptation.
    """
    window = int(settings.get("window_steps", 64))
    N = len(trajectories)
    result = {"framework": "CUSUM-RL", "claim": "environment_optimal_Q_stationarity",
              "unit": "independent_trajectory_dataset", "native_alarm": None,
              "inference_eligible": False, "p_value": None,
              "trajectories": N, "window_steps": window,
              "basis": "action_interacted_affine_observation_basis_dimension_36",
              "task_horizon_unchanged": True,
              "condition_note": "A stationary component defect alone is not a positive control for this environmental stationarity claim"}
    if N < 2:
        return {**result, "status": "inconclusive_insufficient_trajectories"}
    lengths = [len(t["actions"]) for t in trajectories]
    if min(lengths) < window:
        return {**result, "status": "inconclusive_short_trajectory", "trajectory_lengths": lengths,
                "reason": "No survivor-only filtering or padded synthetic transitions"}
    S = np.array([np.asarray(t["observations"]).reshape(-1, 8)[:window] for t in trajectories])
    SP = np.array([np.asarray(t["observations"]).reshape(-1, 8)[1:window+1] for t in trajectories])
    A = np.array([t["actions"][:window] for t in trajectories], int)
    R = np.array([t["rewards"][:window] for t in trajectories], float)
    if not all(np.isfinite(x).all() for x in [S, SP, R]) or np.any((A<0)|(A>3)):
        return {**result, "status": "inconclusive_invalid_transition_data"}
    # Fixed physical observation scales, declared before either segment is fit.
    scale = np.asarray(settings.get("observation_scales", [1, 1, 2, 2, 3.141592653589793, 2, 1, 1]), float)
    S, SP = S/scale, SP/scale
    terminal = np.zeros((N, window), bool)
    for i, t in enumerate(trajectories):
        if len(t["actions"]) == window and t.get("terminated", False):
            terminal[i, -1] = True
    fractions = settings.get("split_fractions", [0.25, 0.5, 0.75])
    splits = sorted(set(int(window*float(x)) for x in fractions))
    if any(t <= 0 or t >= window for t in splits):
        raise ValueError("CUSUM splits must lie strictly within its observation window")
    evaluation = _design(S).reshape(-1, 36)
    fits, diagnostics, statistics = [], [], []
    for split in splits:
        left = _fit_linear_fqi(S[:, :split], A[:, :split], R[:, :split], SP[:, :split], terminal[:, :split], settings)
        right = _fit_linear_fqi(S[:, split:], A[:, split:], R[:, split:], SP[:, split:], terminal[:, split:], settings)
        diagnostics.append({"split": split, "before": {k:v for k,v in left.items() if k not in {"beta", "influence"}},
                            "after": {k:v for k,v in right.items() if k not in {"beta", "influence"}}})
        if left["identified"] and right["identified"]:
            weight = np.sqrt(split*(window-split))/window
            statistics.append(float(weight*np.abs(evaluation@(left["beta"]-right["beta"])).max()))
            fits.append((split, weight, left, right))
    result["split_diagnostics"] = diagnostics
    if len(fits) != len(splits):
        return {**result, "status": "inconclusive_FQI_or_support", "identified_splits": len(fits),
                "reason": "Full prespecified split family required; no selected-family p-value"}
    observed = max(statistics)
    if max(max(l["td_residual_rms"],r["td_residual_rms"]) for _,_,l,r in fits) < 1e-12:
        return {**result, "status": "inconclusive_degenerate_TD_residuals", "statistic": observed}
    B = int(settings.get("bootstrap_samples", 1999))
    if B < 99:
        raise ValueError("CUSUM profile requires at least 99 multiplier draws")
    rng = np.random.default_rng(seed)
    maxima = []
    if bootstrap_state:
        maxima = list(bootstrap_state["maxima"])
        rng.bit_generator.state = bootstrap_state["rng"]
    while len(maxima) < B:
        batch = min(16, B-len(maxima))
        noise = rng.standard_normal((N, window, batch))
        maximum = np.zeros(batch)
        for split, weight, left, right in fits:
            dl = left["influence"]@noise[:, :split].reshape(-1, batch)
            dr = right["influence"]@noise[:, split:].reshape(-1, batch)
            maximum = np.maximum(maximum, weight*np.abs(evaluation@(dl-dr)).max(axis=0))
        maxima.extend(maximum.tolist())
        if checkpoint:
            checkpoint({"maxima": maxima, "rng": rng.bit_generator.state})
    p = (1+int(np.sum(np.asarray(maxima)>=observed)))/(B+1)
    ties = any(l["greedy_ties"] or r["greedy_ties"] for _,_,l,r in fits)
    eligible = not ties or not settings.get("require_unique_optimum", True)
    return {**result, "status": "computed" if eligible else "inconclusive_greedy_ties",
            "inference_eligible": eligible, "native_alarm": bool(p<float(settings.get("alpha",0.05))) if eligible else None,
            "p_value": float(p), "statistic": observed, "bootstrap_samples": B,
            "estimated_change_step": fits[int(np.argmax(statistics))][0],
            "assumption_limit": "Sieve approximation, common support and finite-sample calibration require empirical assessment; the affine 36-dimensional basis is not a universal nonlinear Q model"}


