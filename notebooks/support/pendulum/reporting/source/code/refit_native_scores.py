"""Portable source-convention GLM refit from frozen native episode score vectors.

This performs no RL execution or training. It does not replace saved native
decisions, validate GLM assumptions, expand the342common-FRcomparison family,
or infer unavailable imported-origin vectors from aggregate test statistics.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import platform

import numpy as np
import scipy
from scipy import stats

DEFAULT_INPUT = Path(__file__).with_name("FROZEN_NATIVE_SCORE_VECTORS.json")
INPUT_SHA256 = "a7145afe40a9bff23a3f5f91f0c3115bc4334a381256e72f556da17599d1c742"


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def cache_key(configuration, environment):
    return "native_scores_" + hashlib.sha256(canonical([configuration, environment])).hexdigest()[:24]


def score_vectors(data):
    vectors, ids, requests = defaultdict(dict), set(), set()
    starts, subjects = {}, {}
    for suite in data["score_suites"]:
        key, block = suite["native_score_key"], suite["training_block"]
        require(key == cache_key(suite["configuration"], suite["environment"]), "Unbound score suite")
        require(block not in vectors[key] and 1 <= block <= 10, "Duplicate or invalid block")
        rows = suite["episodes"]
        require([r["episode_index"] for r in rows] == list(range(20)), "Incomplete/duplicate20-episode suite")
        values = np.array([r["episode_return"] for r in rows], dtype=float)
        require(np.isfinite(values).all(), "Nonfinite score vector")
        start_ids = [r["start_sha256"] for r in rows]
        require(block not in starts or starts[block] == start_ids, "Unmatched block starts")
        starts[block] = start_ids
        subject_key = (suite["subject_id"], suite["model_id"])
        require(all((r["subject_id"], r["model_id"]) == subject_key for r in rows), "Suite subject mismatch")
        k = (suite["configuration"], block)
        require(k not in subjects or subjects[k] == subject_key, "Configuration/block subject mismatch")
        subjects[k] = subject_key
        for r in rows:
            require(r["episode_id"] not in ids and r["request_id"] not in requests, "Duplicate saved episode")
            ids.add(r["episode_id"]); requests.add(r["request_id"])
        vectors[key][block] = float(np.mean(values))
    require(len(ids) == 21600 and len(vectors) == 108, "Unexpected native score coverage")
    for key, v in vectors.items():
        require(sorted(v) == list(range(1, 11)), "Incomplete10-block score vector")
        vectors[key] = [v[b] for b in range(1, 11)]
    return dict(vectors)


def native_refit(x, y, alpha=.05, effect_threshold=.5, minimum_source_power=.8):
    """Independent implementation of the frozen binary-predictor Gaussian GLM.

    Source-normal z inference is retained even though training blocks are
    seed-matched; paired sign-flip is recomputed as a separate diagnostic.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    require(x.shape == y.shape == (10,) and np.isfinite(x).all() and np.isfinite(y).all(),
            "Ten finite matched training-block mean scores required")
    n, m = len(x), len(y)
    pooled = ((n-1)*np.var(x, ddof=1) + (m-1)*np.var(y, ddof=1))/(n+m-2)
    require(pooled > 1e-20, "Native source variance undefined; do not fabricate a decision")
    delta = float(y.mean()-x.mean())
    d = abs(delta)/math.sqrt(pooled)
    z = delta/math.sqrt(pooled*(1/n+1/m))
    p = float(2*stats.norm.sf(abs(z)))
    critical = stats.f.isf(alpha, 1, n+m-2)
    def power(effect):
        ncp = (n+m)*effect**2
        return float(stats.f.sf(critical, 1, n+m-2) if ncp == 0
                     else stats.ncf.sf(critical, 1, n+m-2, ncp))
    source_power, corrected_power = power(d), power(d/2)
    signs = np.asarray(list(product((-1, 1), repeat=n)))
    differences = x-y
    paired_p = float(np.mean(np.abs(signs @ differences) >= abs(differences.sum())-1e-12))
    killed = bool(p < alpha and d >= effect_threshold)
    return dict(mean_original=float(x.mean()), mean_mutant=float(y.mean()),
                pooled_sample_variance=float(pooled), n_original=n, n_mutant=m,
                cohen_d=float(d), source_gaussian_glm_statistic=float(z),
                p_value=p, native_killed=killed,
                source_power_d_as_f=source_power,
                corrected_two_group_power_d_over_2=corrected_power,
                source_power_eligible=bool(source_power >= minimum_source_power),
                native_killed_after_source_power_filter=killed if source_power >= minimum_source_power else None,
                paired_exact_signflip_p_value=paired_p,
                direction="mutant_lower" if delta < 0 else "mutant_higher_or_equal")


def comparison(actual, saved):
    mismatches = []
    for key, value in actual.items():
        if key == "pooled_sample_variance":
            continue
        expected = saved[key]
        if isinstance(value, (bool, type(None), str)):
            equal = value == expected
        elif key == "p_value":
            # Do not let an absolute tolerance collapse tiny positive p-values to0.
            equal = (value == expected if value == 0 or expected == 0 else
                     math.isclose(value, expected, rel_tol=2e-10, abs_tol=0))
        else:
            equal = math.isclose(value, expected, rel_tol=2e-10, abs_tol=1e-12)
        if not equal:
            mismatches.append(dict(field=key, refit=value, saved=expected))
    return mismatches


def recompute(data):
    vectors = score_vectors(data)
    rows, held = [], []
    params = data["parameters"]
    for configuration, tests in sorted(data["saved_first_order_tests"].items()):
        for saved in tests:
            env = saved["environment"]
            left, right = cache_key("original", env), cache_key(configuration, env)
            if left not in vectors or right not in vectors:
                held.append(dict(kind="first_order", configuration=configuration,
                             environment_index=saved["environment_index"], environment=env,
                             refit_status="HELD_ORIGIN_SCORE_VECTOR_NOT_SUPPLIED",
                             saved_native_killed=saved["native_killed"], saved_p_value=saved["p_value"]))
                continue
            actual = native_refit(vectors[left], vectors[right], params["alpha"],
                                  params["effect_threshold"], params["minimum_source_power"])
            errors = comparison(actual, saved)
            rows.append(dict(configuration=configuration, environment_index=saved["environment_index"],
                         environment=env, original_score_vector=vectors[left], mutant_score_vector=vectors[right],
                         original_score_key=left, mutant_score_key=right,
                         refit=actual, saved=saved, mismatches=errors,
                         refit_status="MATCHES_SAVED_SOURCE_TEST" if not errors else "REFIT_DISAGREEMENT_NOT_REPLACED"))
    origin_key = cache_key("original", {"m": 1.0, "l": 1.0})
    require(origin_key not in vectors, "Unexpected origin vector; review scope rather than silently expand")
    for i, saved in enumerate(data["saved_boundary_search_tests"]):
        held.append(dict(kind="boundary_search", search_order=i,
                         environment=dict(zip(("m", "l"), saved["values"])),
                         refit_status="HELD_IMPORTED_ORIGINAL_BASELINE_VECTOR_NOT_SUPPLIED",
                         saved_native_killed=saved["source_test"]["native_killed"],
                         saved_p_value=saved["source_test"]["p_value"]))
    require(len(rows) == 80 and len(held) == 38, "Unexpected refit coverage")
    return dict(version="pets_native_score_refit_validation_v1",
                experiments_started=False, original_native_decisions_replaced=False,
                score_unit="Per-trained-block mean of 20 episodes; 10 training blocks per group",
                scope=data["scope"], provenance=data["extraction_checks"],
                summary=dict(first_order_tests_refit=len(rows), boundary_search_tests_refit=0,
                             first_order_refits_held=10, boundary_search_refits_held=28,
                             tests_matching_saved=sum(not r["mismatches"] for r in rows),
                             tests_with_mismatch=sum(bool(r["mismatches"]) for r in rows),
                             native_kill_matches=sum(r["refit"]["native_killed"] == r["saved"]["native_killed"] for r in rows),
                             saved_p_zero_refit_count=sum(r["saved"]["p_value"] == 0 for r in rows)),
                refitted_first_order_tests=rows, held_refits=held,
                score_vectors=[dict(native_score_key=key, block_scores=value) for key, value in sorted(vectors.items())],
                notes=["Saved original native decisions are retained; this is independent arithmetic/score reconstruction validation, not new outcome selection.",
                       "Source Gaussian GLM preserves its independent-group convention despite matched training seeds. Exact matched-block sign-flip is a distinct diagnostic, not a replacement native decision.",
                       "Eighty non-origin tests can be refitted from scalar episode records. Ten origin and 28 boundary-search tests lack complete imported baseline score vectors; existing z/d/p arithmetic checks are not source-data refits.",
                       "Stored normal-tail p=0 is numerical underflow, not an exact zero probability. These native operational decisions do not join the 342 common-FR family."])


def run(inputs, output):
    inputs, output = Path(inputs), Path(output)
    require(not output.exists(), "Output directory must not already exist")
    raw = inputs.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    require(INPUT_SHA256 is not None and digest == INPUT_SHA256, "Frozen native score input hash mismatch")
    data = json.loads(raw)
    result = recompute(data)
    result["frozen_input_sha256"] = digest
    result["analysis_runtime"] = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)
    output.mkdir(parents=True)
    with (output/"NATIVE_REFIT_VALIDATION.json").open("xb") as stream:
        stream.write(canonical(result)+b"\n")
    flattened = [dict(configuration=r["configuration"], environment_index=r["environment_index"],
                      environment=r["environment"], refit_status=r["refit_status"],
                      **r["refit"]) for r in result["refitted_first_order_tests"]]
    for name, rr in (("native_80_refits.csv", flattened), ("native_38_held_refits.csv", result["held_refits"])):
        columns = list(dict.fromkeys(k for r in rr for k in r))
        with (output/name).open("x", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns); writer.writeheader()
            for r in rr:
                writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v for k, v in r.items()})
    print(json.dumps(result["summary"], indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.inputs, args.output)
