"""Source-defined native statistical procedures, independent of Dreamer runtime.

AdaStop: paper equations 7--9 / Algorithm 3; F-Oracle: Algorithm 3.
Mutation procedures retain source and paired-design decisions separately.
No task-failure result is inferred from a native statistical rejection.
"""
from copy import deepcopy
from itertools import product
import numpy as np
from scipy.stats import binomtest, fisher_exact, ncf, f as f_distribution, norm, linregress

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


def exact_paired_mean(left, right):
    """Two-sided, exhaustive sign-flip test on independent training blocks."""
    left, right = np.asarray(left, float), np.asarray(right, float)
    if left.ndim != 1 or left.shape != right.shape or not len(left):
        raise ValueError("Matched scores must be equally sized finite one-dimensional arrays")
    difference = left - right
    if not np.isfinite(difference).all():
        raise ValueError("Matched scores must be equally sized finite one-dimensional arrays")
    if len(difference) > 20:
        raise ValueError("Exact enumeration is restricted to at most 20 independent pairs")
    observed = abs(float(difference.mean()))
    if observed == 0:
        return 1.0
    exceed = 0
    for signs in product((-1.0, 1.0), repeat=len(difference)):
        value = abs(float(np.dot(signs, difference) / len(difference)))
        exceed += value >= observed - 1e-12
    return exceed / (2 ** len(difference))


def paired_binary_evidence(original_failures, mutant_failures, alpha=0.05):
    """Source Fisher counts plus exact matched-input McNemar evidence."""
    original = np.asarray(original_failures, dtype=bool)
    mutant = np.asarray(mutant_failures, dtype=bool)
    if original.ndim != 1 or original.shape != mutant.shape or not len(original):
        raise ValueError("Mutation killing needs equally sized, paired outcome vectors")
    b = int(np.sum(~original & mutant))
    c = int(np.sum(original & ~mutant))
    table = [[int((~original).sum()), int(original.sum())],
             [int((~mutant).sum()), int(mutant.sum())]]
    source_p = float(fisher_exact(table, alternative="two-sided").pvalue)
    paired_p = float(binomtest(b, b + c, p=0.5, alternative="two-sided").pvalue) if b + c else 1.0
    weaker_original = int(original.sum()) > int(mutant.sum())
    original_successes = int((~original).sum())
    return {
        "cases": len(original), "original_successes": table[0][0], "original_failures": table[0][1],
        "mutant_successes": table[1][0], "mutant_failures": table[1][1],
        "original_success_mutant_failure": b, "original_failure_mutant_success": c,
        "both_success": int(np.sum(~original & ~mutant)), "both_failure": int(np.sum(original & mutant)),
        "source_fisher_pvalue": source_p, "paired_mcnemar_pvalue": paired_p,
        "source_fisher_killed": bool(not weaker_original and source_p < alpha),
        "paired_mcnemar_killed": bool(not weaker_original and paired_p < alpha),
        "original_weaker_excluded": bool(weaker_original),
        "mutant_failure_fraction_on_original_successes": b / original_successes if original_successes else None,
    }


def source_gaussian_glm(left, right, alpha=0.05, effect_threshold=0.5, power_threshold=0.8):
    """Closed form of the source's Gaussian identity-link two-group GLM.

    Source code feeds Cohen's d into an ANOVA function expecting Cohen's f.
    Both the literal artifact diagnostic and the corrected balanced f=d/2
    power are retained. Observed power is never the study's uncertainty test.
    """
    left, right = np.asarray(left, float), np.asarray(right, float)
    if len(left) < 2 or len(right) < 2:
        return {"pvalue": None, "cohen_d": None, "power_corrected": None,
                "power_artifact": None, "native_killed": None,
                "source_artifact_verdict": "inconclusive", "status": "insufficient_population"}
    nx, ny = len(left), len(right)
    pooled = float(((nx - 1) * left.var(ddof=1) + (ny - 1) * right.var(ddof=1)) / (nx + ny - 2))
    difference = float(left.mean() - right.mean())
    if pooled == 0:
        # Avoid reporting infinite effect sizes/undefined regression standard
        # errors as ordinary finite estimates. The paired test remains valid.
        return {"pvalue": 1.0 if difference == 0 else None, "cohen_d": 0.0 if difference == 0 else None,
                "power_corrected": None, "power_artifact": None,
                "native_killed": False if difference == 0 else None,
                "source_artifact_verdict": "not_killed" if difference == 0 else "inconclusive",
                "status": "identical_constant_populations" if difference == 0 else "zero_within_group_variance"}
    standard = float(np.sqrt(pooled))
    d = abs(difference) / standard
    se = standard * np.sqrt(1 / nx + 1 / ny)
    p = float(2 * norm.sf(abs(difference) / se))
    n = nx + ny
    critical = float(f_distribution.isf(alpha, 1, n - 2))
    # scipy's noncentral-F survival function has returned a negative value at
    # zero noncentrality in some versions. The CDF complement has the correct
    # central-F limit: power equals alpha when the effect is zero.
    corrected_power = float(np.clip(1 - ncf.cdf(critical, 1, n - 2, (d / 2) ** 2 * n), 0, 1))
    artifact_power = float(np.clip(1 - ncf.cdf(critical, 1, n - 2, d ** 2 * n), 0, 1))
    p_effect_killed = bool(p < alpha and d >= effect_threshold)
    source_verdict = ("not_killed" if np.array_equal(left, right) else
                      "inconclusive" if artifact_power < power_threshold else
                      "killed" if p_effect_killed else "not_killed")
    return {"pvalue": p, "cohen_d": d, "power_corrected": corrected_power,
            "power_artifact": artifact_power, "source_p_effect_killed": p_effect_killed,
            "source_artifact_verdict": source_verdict, "source_power_threshold": power_threshold,
            "native_killed": None if source_verdict == "inconclusive" else source_verdict == "killed",
            "status": "estimated", "model": "Gaussian identity-link GLM; two independent groups"}


def relative_distance(left, right):
    left, right = np.asarray(left, float), np.asarray(right, float)
    denominator = (np.abs(left) + np.abs(right)) / 2
    terms = np.divide(np.abs(left - right), denominator,
                      out=np.zeros_like(left), where=denominator > 0)
    return float(terms.mean())


def exponential_values(start, boundary, multiplier):
    if start <= 0 or boundary <= 0 or multiplier <= 0 or multiplier == 1:
        raise ValueError("AlphaTest uses positive values and a nonunit multiplier")
    decreasing = boundary < start
    if (decreasing and multiplier >= 1) or (not decreasing and multiplier <= 1):
        raise ValueError("Multiplier points away from its declared boundary")
    values = [float(start)]
    while values[-1] != boundary:
        candidate = values[-1] * multiplier
        candidate = max(boundary, candidate) if decreasing else min(boundary, candidate)
        candidate = float(candidate)
        if candidate == values[-1]:
            break
        values.append(candidate)
    return values


def interpolate_neighbors(grid):
    """Source Section 3.4: simultaneous means of the eight adjacent cells."""
    result = np.asarray(grid, float).copy()
    if result.ndim != 2 or not np.isfinite(result).any():
        raise ValueError("Grid interpolation needs a two-dimensional grid with observed points")
    rows, columns = result.shape
    while np.isnan(result).any():
        old = result.copy()
        sums, counts = np.zeros_like(old), np.zeros_like(old)
        for dr, dc in product((-1, 0, 1), repeat=2):
            if dr == dc == 0:
                continue
            src_r = slice(max(0, dr), min(rows, rows + dr))
            src_c = slice(max(0, dc), min(columns, columns + dc))
            dst_r = slice(max(0, -dr), min(rows, rows - dr))
            dst_c = slice(max(0, -dc), min(columns, columns - dc))
            values = old[src_r, src_c]
            present = np.isfinite(values)
            sums[dst_r, dst_c] += np.where(present, values, 0)
            counts[dst_r, dst_c] += present
        fill = np.isnan(old) & (counts > 0)
        if not fill.any():
            raise RuntimeError("The search grid has an unreachable interpolation component")
        result[fill] = sums[fill] / counts[fill]
    return result


def fuzzy_membership(states, actions, policy):
    """F-Oracle equations 3--7 with a declared Euclidean feature metric.

    Reference points must be unique. State membership has compact support at
    half their minimum separation. Action IDs are categorical: their numerical
    difference is never interpreted as an action distance. The triangular
    membership inside that radius is one allowed nonincreasing source choice.
    """
    x = np.asarray(states, dtype=float)
    a = np.asarray(actions, dtype=int)
    refs = np.asarray(policy["reference_states"], dtype=float)
    intended = np.asarray(policy["intended_actions"], dtype=int)
    scale = np.asarray(policy["feature_scale"], dtype=float)
    if x.ndim != 2 or refs.ndim != 2 or x.shape[1] != refs.shape[1]:
        raise ValueError("F-Oracle states must use the declared feature coordinates")
    if len(refs) < 2 or len(intended) != len(refs) or np.any(scale <= 0):
        raise ValueError("F-Oracle needs at least two distinct reference points")
    if not np.isfinite(x).all() or not np.isfinite(refs).all():
        raise ValueError("F-Oracle state features must be finite")
    distances = np.linalg.norm((x[:, None, :] - refs[None, :, :]) / scale, axis=2)
    closest = np.argmin(distances, axis=1)
    radius = float(policy["minimum_reference_separation"]) / 2.0
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Reference separation must be positive")
    state_mu = np.maximum(0.0, 1.0 - distances[np.arange(len(x)), closest] / radius)
    action_mu = (a == intended[closest]).astype(float)
    return state_mu, action_mu, state_mu * action_mu


def compliance_series(epochs, policy, state_threshold=0.1):
    """F-Oracle Algorithm 2; filter on state membership, not successful action."""
    if not 0 <= float(state_threshold) <= 1:
        raise ValueError("State-membership threshold must be in [0,1]")
    series, diagnostics = [], []
    for epoch in epochs:
        states, actions = epoch["states"], epoch["actions"]
        if len(states) != len(actions) or not len(states):
            raise ValueError("Each learning epoch needs complete actual state/action traces")
        state_mu, action_mu, step_mu = fuzzy_membership(states, actions, policy)
        selected = state_mu >= state_threshold
        series.append(float(np.mean(step_mu[selected])) if selected.any() else 0.0)
        diagnostics.append({"steps": int(len(states)), "selected_steps": int(selected.sum()),
                            "state_support_fraction": float(selected.mean()),
                            "mean_state_membership": float(state_mu.mean()),
                            "intended_action_fraction": float(action_mu.mean())})
    return series, diagnostics


def _action_design(features, actions, n_actions):
    x = np.asarray(features, float)
    a = np.asarray(actions, int)
    if x.ndim != 2 or len(x) != len(a) or np.any(a < 0) or np.any(a >= n_actions):
        raise ValueError("Malformed FQI features/actions")
    result = np.zeros((len(x), x.shape[1] * n_actions), dtype=float)
    columns = a[:, None] * x.shape[1] + np.arange(x.shape[1])[None, :]
    result[np.arange(len(x))[:, None], columns] = x
    return result


def fit_linear_fqi(data, indices, *, gamma=0.99, tolerance=1e-7,
                   max_iterations=500, max_condition_number=1e10,
                   state=None, progress=None):
    """CUSUM-RL linear sieve FQI and the fitted-TD influence equation.

    No ridge or pseudo-inverse fills unsupported action-feature directions.
    Rank, Bellman-matrix conditioning, convergence and unique-greedy diagnostics
    are returned explicitly. Basis/normalization must be fixed independently
    of the tested sequence by the caller.
    """
    idx = np.asarray(indices, int)
    x = np.asarray(data["features"], float)[idx]
    nx = np.asarray(data["next_features"], float)[idx]
    actions = np.asarray(data["actions"], int)[idx]
    reward = np.asarray(data["rewards"], float)[idx]
    terminal = np.asarray(data["terminated"], bool)[idx]
    n_actions = int(data["n_actions"])
    if not len(idx) or x.shape != nx.shape or not np.isfinite(x).all() or not np.isfinite(nx).all():
        raise ValueError("FQI needs finite matching current/next feature matrices")
    design = _action_design(x, actions, n_actions)
    dimension = design.shape[1]
    counts = np.bincount(actions, minlength=n_actions)
    rank = int(np.linalg.matrix_rank(design))
    coverage = {"observations": len(idx), "basis_dimension": dimension,
                "design_rank": rank, "action_counts": counts.tolist(),
                "minimum_action_count": int(counts.min())}
    if rank < dimension:
        return {"identified": False, "reason": "unidentified_action_feature_support", "coverage": coverage}
    gram = design.T @ design
    condition = float(np.linalg.cond(gram))
    if not np.isfinite(condition) or condition > max_condition_number:
        return {"identified": False, "reason": "ill_conditioned_sieve_design", "coverage": coverage,
                "design_condition_number": condition if np.isfinite(condition) else None}
    # QR avoids repeated normal-equation solves while retaining the exact
    # least-squares estimand. A full rank check occurs above.
    qmat, rmat = np.linalg.qr(design, mode="reduced")
    coefficients = np.zeros((n_actions, x.shape[1]))
    start_iteration = 0
    if state:
        coefficients = np.asarray(state["coefficients"], float)
        start_iteration = int(state["iteration"])
        if coefficients.shape != (n_actions, x.shape[1]) or not np.isfinite(coefficients).all():
            raise ValueError("Incompatible saved FQI iterate")
    converged = False
    delta = None
    iteration = start_iteration - 1
    for iteration in range(start_iteration, int(max_iterations)):
        next_q = nx @ coefficients.T
        target = reward + gamma * (~terminal) * np.max(next_q, axis=1)
        updated = np.linalg.solve(rmat, qmat.T @ target).reshape(coefficients.shape)
        delta = float(np.max(np.abs(updated - coefficients)))
        coefficients = updated
        if not np.isfinite(coefficients).all():
            return {"identified": False, "reason": "nonfinite_FQI", "coverage": coverage}
        if delta <= tolerance:
            converged = True
            break
        if progress and (iteration + 1) % 25 == 0:
            progress({"coefficients": coefficients.tolist(), "iteration": iteration + 1})
    if not converged:
        return {"identified": False, "reason": "FQI_not_converged", "coverage": coverage,
                "iterations": int(iteration + 1), "last_delta": delta}
    next_q = nx @ coefficients.T
    greedy = np.argmax(next_q, axis=1)
    successor_design = _action_design(nx, greedy, n_actions) * (~terminal)[:, None]
    hessian = design.T @ (design - gamma * successor_design)
    hcond = float(np.linalg.cond(hessian))
    if not np.isfinite(hcond) or hcond > max_condition_number:
        return {"identified": False, "reason": "singular_TD_influence_matrix", "coverage": coverage,
                "TD_condition_number": hcond if np.isfinite(hcond) else None}
    residual = reward + gamma * (~terminal) * np.max(next_q, axis=1) - design @ coefficients.ravel()
    influence = np.linalg.solve(hessian, design.T * residual[None, :])
    top = np.sort(next_q, axis=1)[:, -2:]
    ties = int(np.sum((top[:, 1] - top[:, 0] <= tolerance * 10) & ~terminal))
    return {"identified": True, "coverage": coverage, "coefficients": coefficients,
            "influence": influence, "indices": idx,
            "iterations": int(iteration + 1), "last_delta": delta,
            "nonunique_greedy_observations": ties,
            "rms_TD_residual": float(np.sqrt(np.mean(residual ** 2))),
            "maximum_absolute_TD_residual": float(np.max(np.abs(residual))),
            "design_condition_number": condition, "TD_condition_number": hcond}


def linear_cusum(data, settings, seed, *, checkpoint=None, heartbeat=None,
                 fit_provider=None, save_bootstrap=None):
    """Max-over-splits CUSUM and common Gaussian-multiplier calibration.

    FQI is tester fitting, never Dreamer retraining. Inferential validity still
    requires a declared Markov representation and source support conditions;
    computing a bootstrap distribution cannot establish those assumptions.
    """
    total = len(data["actions"])
    time = np.asarray(data.get("time_index", np.arange(total)), int)
    unique_times = np.unique(time)
    fractions = settings.get("split_fractions", [0.25, 0.5, 0.75])
    if len(unique_times) < 4:
        return {"status": "inconclusive", "native_alarm": None, "p_value": None,
                "reason": "too_few_chronological_units"}
    eval_features = np.asarray(data["evaluation_features"], float)
    if eval_features.ndim != 2 or not len(eval_features):
        raise ValueError("CUSUM needs an independently fixed evaluation feature grid")
    n_actions = int(data["n_actions"])
    grid = np.concatenate([_action_design(eval_features, np.full(len(eval_features), a), n_actions)
                           for a in range(n_actions)], axis=0)
    fits, diagnostics, statistics = [], [], []
    for fraction in fractions:
        if not 0.1 < float(fraction) < 0.9:
            raise ValueError("CUSUM split lies outside the prespecified interior")
        cut = unique_times[min(len(unique_times) - 1, max(1, int(len(unique_times) * fraction)))]
        indices = [np.flatnonzero(time < cut), np.flatnonzero(time >= cut)]
        pair = [fit_provider(int(cut), side, ind) if fit_provider else
                fit_linear_fqi(data, ind, gamma=float(settings.get("gamma", 0.99)),
                               tolerance=float(settings.get("fqi_tolerance", 1e-7)),
                               max_iterations=int(settings.get("fqi_max_iterations", 500)))
                for side, ind in enumerate(indices)]
        diag = {"split_time": int(cut), "fraction": float(fraction)}
        for label, fit in zip(("before", "after"), pair):
            diag[label] = {k: v for k, v in fit.items()
                           if k not in {"coefficients", "influence", "indices"}}
        if all(f["identified"] for f in pair):
            # sqrt(u(T-u))/T, after replacing the period by actual pooled
            # observations; sample-size factors also appear in H inverse.
            scale = float(np.sqrt(len(indices[0]) * len(indices[1])) / total)
            difference = np.abs(grid @ (pair[0]["coefficients"].ravel() - pair[1]["coefficients"].ravel()))
            statistic = scale * float(difference.max())
            statistics.append(statistic)
            fits.append((scale, *pair))
            diag["maximum_statistic"] = statistic
        diagnostics.append(diag)
        if heartbeat:
            heartbeat(phase="CUSUM_FQI", fitted_splits=len(diagnostics), required_splits=len(fractions))
    result = {"claim": "optimal_Q_stationarity_in_declared_state_representation",
              "unit": "chronological_trajectory_dataset", "native_alarm": None, "p_value": None,
              "split_diagnostics": diagnostics, "observations": total,
              "source_assumptions_verified": bool(data.get("markov_state_verified", False)),
              "primary_statistic": "sieve_Q_grid_maximum", "bootstrap_samples_computed": 0}
    if len(fits) != len(fractions):
        return {**result, "status": "inconclusive", "reason": "prespecified_split_family_not_identified"}
    statistic = max(statistics)
    result["statistic"] = statistic
    if all(max(l["maximum_absolute_TD_residual"], r["maximum_absolute_TD_residual"]) < 1e-10
           for _, l, r in fits):
        return {**result, "status": "inconclusive", "reason": "degenerate_multiplier_distribution"}
    draws = int(settings.get("bootstrap_samples", 2000))
    if draws < 99:
        raise ValueError("At least 99 multiplier draws are required by this study profile")
    rng = np.random.default_rng(seed)
    maxima = []
    bootstrap_identity = {"observations": total,
                          "split_times": [item["split_time"] for item in diagnostics],
                          "seed": int(seed), "draws": draws}
    if checkpoint:
        if checkpoint.get("identity") != bootstrap_identity:
            raise ValueError("CUSUM bootstrap checkpoint belongs to another dataset/split/seed profile")
        maxima = list(checkpoint.get("maxima", []))
        if checkpoint.get("rng"):
            rng.bit_generator.state = checkpoint["rng"]
    while len(maxima) < draws:
        count = min(16, draws - len(maxima))
        multipliers = rng.standard_normal((total, count))
        values = np.zeros(count)
        for scale, left, right in fits:
            influence = left["influence"] @ multipliers[left["indices"]] - right["influence"] @ multipliers[right["indices"]]
            values = np.maximum(values, scale * np.max(np.abs(grid @ influence), axis=0))
        maxima.extend(values.tolist())
        if save_bootstrap and (len(maxima) % 64 == 0 or len(maxima) == draws):
            save_bootstrap({"maxima": maxima, "rng": deepcopy(rng.bit_generator.state),
                            "identity": bootstrap_identity})
        if heartbeat:
            heartbeat(phase="CUSUM_bootstrap", bootstrap_draws=len(maxima), bootstrap_target=draws)
    p = float((1 + np.count_nonzero(np.asarray(maxima) >= statistic)) / (draws + 1))
    reasons = []
    if not data.get("markov_state_verified", False):
        reasons.append("Markov_state_representation_not_established")
    if settings.get("require_unique_optimum", True) and any(
            l["nonunique_greedy_observations"] or r["nonunique_greedy_observations"] for _, l, r in fits):
        reasons.append("nonunique_fitted_greedy_actions")
    result.update(bootstrap_samples_computed=draws, computed_algorithm_pvalue=p,
                  computed_algorithm_alarm=bool(p < settings.get("alpha", .05)),
                  bootstrap_state={"maxima": maxima, "rng": deepcopy(rng.bit_generator.state),
                                   "identity": bootstrap_identity})
    if reasons:
        return {**result, "status": "inconclusive", "reason": ";".join(reasons)}
    return {**result, "status": "completed", "p_value": p,
            "native_alarm": bool(p < settings.get("alpha", .05)), "reason": None}


