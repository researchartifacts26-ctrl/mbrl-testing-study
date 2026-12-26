"""Numerical correction for RLMutation's supplementary Gaussian-GLM report.

The exact paired test, boundary search and executed policy cases are unchanged.
Undefined diagnostics remain None; strict JSON serialization stays enabled.
"""

import numpy as np
from scipy.stats import f as f_distribution, ncf, norm


def source_gaussian_glm(left, right, alpha=0.05, effect_threshold=0.5, power_threshold=0.8):
    """Return the source GLM diagnostics without inventing missing estimates."""
    left, right = np.asarray(left, float), np.asarray(right, float)
    if (left.ndim != 1 or right.ndim != 1
            or not np.isfinite(left).all() or not np.isfinite(right).all()):
        raise ValueError("GLM scores must be finite one-dimensional arrays")
    if len(left) < 2 or len(right) < 2:
        return {"pvalue": None, "cohen_d": None, "power_corrected": None,
                "power_artifact": None, "native_killed": None,
                "source_artifact_verdict": "inconclusive", "status": "insufficient_population"}

    # Even an exactly constant decimal vector can acquire a tiny variance
    # when its computed mean is rounded. Detect constancy from observations.
    left_constant = bool(np.all(left == left[0]))
    right_constant = bool(np.all(right == right[0]))
    left_mean = float(left[0]) if left_constant else float(left.mean())
    right_mean = float(right[0]) if right_constant else float(right.mean())
    left_variance = 0.0 if left_constant else float(left.var(ddof=1))
    right_variance = 0.0 if right_constant else float(right.var(ddof=1))
    nx, ny = len(left), len(right)
    pooled = ((nx - 1) * left_variance + (ny - 1) * right_variance) / (nx + ny - 2)
    difference = left_mean - right_mean
    if not np.isfinite(pooled) or pooled < 0 or not np.isfinite(difference):
        return {"pvalue": None, "cohen_d": None, "power_corrected": None,
                "power_artifact": None, "native_killed": None,
                "source_artifact_verdict": "inconclusive", "status": "nonfinite_population_moments"}
    if pooled == 0:
        return {"pvalue": 1.0 if difference == 0 else None, "cohen_d": 0.0 if difference == 0 else None,
                "power_corrected": None, "power_artifact": None,
                "native_killed": False if difference == 0 else None,
                "source_artifact_verdict": "not_killed" if difference == 0 else "inconclusive",
                "status": "identical_constant_populations" if difference == 0 else "zero_within_group_variance"}

    standard = float(np.sqrt(pooled))
    d = abs(difference) / standard
    se = standard * np.sqrt(1 / nx + 1 / ny)
    p = float(2 * norm.sf(abs(difference) / se))
    if not np.isfinite(d) or not np.isfinite(p):
        return {"pvalue": None, "cohen_d": None, "power_corrected": None,
                "power_artifact": None, "native_killed": None,
                "source_artifact_verdict": "inconclusive", "status": "nonfinite_standardized_estimate"}
    n = nx + ny
    critical = float(f_distribution.isf(alpha, 1, n - 2))
    power_diagnostics = {}

    def estimate_power(effect, label):
        with np.errstate(over="ignore", invalid="ignore"):
            noncentrality = float(np.square(np.float64(effect)) * n)
        if not np.isfinite(critical) or not np.isfinite(noncentrality):
            power_diagnostics[label] = "nonfinite_noncentral_f_parameter"
            return None
        cdf = float(ncf.cdf(critical, 1, n - 2, noncentrality))
        if not np.isfinite(cdf):
            power_diagnostics[label] = "nonfinite_noncentral_f_cdf"
            return None
        if not 0 <= cdf <= 1:
            power_diagnostics[label] = "out_of_range_noncentral_f_cdf"
            return None
        return float(1 - cdf)

    # The corrected balanced f=d/2 and the source artifact's literal f=d
    # remain separate. Neither is the study's primary uncertainty test.
    corrected_power = estimate_power(d / 2, "power_corrected")
    artifact_power = estimate_power(d, "power_artifact")
    p_effect_killed = bool(p < alpha and d >= effect_threshold)
    source_verdict = ("not_killed" if np.array_equal(left, right) else
                      "inconclusive" if artifact_power is None or artifact_power < power_threshold else
                      "killed" if p_effect_killed else "not_killed")
    result = {"pvalue": p, "cohen_d": d, "power_corrected": corrected_power,
              "power_artifact": artifact_power, "source_p_effect_killed": p_effect_killed,
              "source_artifact_verdict": source_verdict, "source_power_threshold": power_threshold,
              "native_killed": None if source_verdict == "inconclusive" else source_verdict == "killed",
              "status": "estimated", "model": "Gaussian identity-link GLM; two independent groups"}
    if power_diagnostics:
        result["status"] = "power_estimation_unavailable"
        result["power_diagnostics"] = power_diagnostics
    return result
