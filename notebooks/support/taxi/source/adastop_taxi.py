"""AdaStop's sequential permutation test on fixed Taxi policy score laws.

The statistical mechanism follows AdaStop, Equations (7)--(9), Algorithm 3.
Here a score is an independently reset episode return from a fixed policy.
This conditional use does not infer performance over independent training runs.
The module does not call a failure oracle a permutation-test rejection.
"""

from copy import deepcopy
from time import perf_counter, process_time

import numpy as np

from study_io import stable_seed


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


def run_adastop(ctx):
    settings = {**default_settings(), **ctx.settings}
    for key in ("score_budget", "scores_per_arm_per_look", "permutations"):
        if isinstance(settings[key], bool) or int(settings[key]) != settings[key] or settings[key] <= 0:
            raise ValueError(f"AdaStop {key} must be a positive integer")
    if settings["score"] != "undiscounted_episode_return" or settings["population"] != default_settings()["population"]:
        raise ValueError("This AdaStop adapter has a fixed episode-return population contract")
    n = int(settings["scores_per_arm_per_look"])
    looks = int(settings["score_budget"]) // (2 * n)
    if looks < 1:
        raise ValueError("AdaStop's score budget must permit a complete independent block")
    tester = SequentialPermutation(n, looks, int(settings["permutations"]),
                                  float(settings["alpha"]), stable_seed(ctx.seed, "AdaStop", "permutations"))
    results, evidence, scores = [], [], [[], []]
    # Rebuilding inexpensive score-generation state uses independent streams
    # for the two arms. The same initial states are not paired across arms.
    generators = [np.random.default_rng(stable_seed(ctx.seed, "AdaStop", "scores", arm))
                  for arm in range(2)]
    started, cpu_started = perf_counter(), process_time()
    compute_seconds = compute_cpu = 0.0
    checkpoint = ctx.load("adastop/progress")
    if checkpoint is not None:
        tester.load_state(checkpoint["tester"])
        results, evidence, scores = checkpoint["results"], checkpoint["evidence"], checkpoint["scores"]
        for generator, state in zip(generators, checkpoint["score_rngs"]):
            generator.bit_generator.state = deepcopy(state)
        compute_seconds, compute_cpu = checkpoint["compute_seconds"], checkpoint["compute_cpu"]
    for look in range(tester.look, looks):
        if not tester.active:
            break
        new = [[], []]
        block_evidence = []
        for arm, q in enumerate((ctx.q, ctx.reference_q)):
            for index in range(n):
                state = int(generators[arm].choice(ctx.valid_states))
                record = ctx.evaluate(f"adastop/look_{look:03d}/arm_{arm}/score_{index:03d}", state,
                                      q=q, role="native_score",
                                      policy_origin="primary_subject" if arm == 0 else "reference_policy",
                                      metadata={"framework": "AdaStop", "look": look + 1,
                                                "arm": "subject" if arm == 0 else "reference",
                                                "score_unit": "independent_episode_return"})
                new[arm].append(float(record["return"]))
                scores[arm].append(float(record["return"]))
                block_evidence.append(record["episode_id"])
        before, cpu_before = perf_counter(), process_time()
        result = tester.add_block(new)
        wall, cpu = perf_counter() - before, process_time() - cpu_before
        compute_seconds += wall
        compute_cpu += cpu
        ctx.note_cost(f"adastop/interim_{look:03d}", "native_statistical_analysis", wall, cpu,
                      {"look": look + 1, "permutations": settings["permutations"]})
        results.append(result)
        evidence.extend(block_evidence)
        ctx.save(f"adastop/interim_{look:03d}", {"native_result": result, "new_scores": new,
                                                "evidence_episode_ids": block_evidence})
        ctx.save("adastop/progress", {"tester": tester.state_dict(), "results": results,
                                      "evidence": evidence, "scores": scores,
                                      "score_rngs": [deepcopy(g.bit_generator.state) for g in generators],
                                      "compute_seconds": compute_seconds, "compute_cpu": compute_cpu})
        ctx.flush()
        if result["finished"]:
            break
    rejected = tester.decisions[0] in {"left_higher", "left_lower"}
    equal = np.array_equal(ctx.q, ctx.reference_q)
    truth = False if equal else None
    truth_reason = ("The two frozen Q tables are identical; independent resets have the same score law."
                    if equal else "Different Q tables need an independent full-domain return-distribution reference.")
    reference_truth = getattr(ctx, "reference_truth", {}) or {}
    if "return_distribution_equal" in reference_truth:
        truth = not bool(reference_truth["return_distribution_equal"])
        truth_reason = "Independent exhaustive reset-domain return-distribution comparison."
    ctx.decision("adastop/final", {
        "framework": "AdaStop", "variant": "native_GST_fixed_policy_score_population",
        "claim": "frozen_policy_return_distributions_differ", "unit": "sequential_population_comparison",
        "native_alarm": rejected, "verdict": tester.decisions[0], "truth": truth,
        "truth_reason": truth_reason, "evidence_episode_ids": evidence,
        "looks": len(results), "maximum_looks": looks, "alpha": settings["alpha"],
        "permutations": settings["permutations"], "identity_permutation_included": True,
        "sample_sizes": [len(x) for x in scores], "mean_scores": [float(np.mean(x)) for x in scores],
        "score_population": settings["population"], "task_failure_claim": False,
        "nonrejection_is_equivalence": False, "training_population_inference": False,
        "final_interim": results[-1],
    })
    return {"framework": "AdaStop", "native_comparisons": 1, "interims": len(results),
            "physical_executions": sum(len(x) for x in scores), "native_alarm": rejected,
            "elapsed_seconds": perf_counter() - started, "cpu_seconds": process_time() - cpu_started}
