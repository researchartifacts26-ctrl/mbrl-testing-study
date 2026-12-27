"""Run-level summaries and paired APFD comparisons."""

from itertools import combinations
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd

from . import paired_signflip as paired
from . import crafter_statistics as crafter


GROUP = ["environment", "phase", "framework"]
METRICS = [
    "APFD", "FR", "TTF_tests", "TTF_time", "APFD_time", "FailureAUC_time",
    "TCP_time", "Per_test_overhead", "Target_execution_time", "Shared_probe_time",
    "Probe_count", "generation_time", "N", "Failures",
]
ALIASES = {
    "run_id": ["run", "rep", "repetition"],
    "TCP": ["tcp", "strategy", "method", "tcp_method"],
    "APFD": ["apfd"], "FR": ["fr", "failure_rate"],
    "TTF_tests": ["ttf_tests"], "TTF_time": ["ttf_time"],
    "APFD_time": ["apfd_time"], "FailureAUC_time": ["failureauc_time"],
    "TCP_time": ["tcp_time"], "Per_test_overhead": ["per_test_overhead"],
    "Target_execution_time": ["target_execution_time"],
    "Shared_probe_time": ["shared_probe_time"], "Probe_count": ["probe_count"],
    "N": ["n", "n_tests", "actual_pool_size"],
    "Failures": ["failures", "n_failures"],
    "framework": ["fw"], "environment": ["env"],
    "outcome_hash": ["shared_outcomes_sha256", "pool_outcome_sha256"],
}
FRAMEWORKS = {
    "qd": "QD-Testing", "qdtesting": "QD-Testing", "starla": "STARLA",
    "nrrl": "NR-RL", "mdpfuzz": "MDPFuzz", "rlmutation": "RLMutation",
    "indago": "Indago", "randompool": "RandomPool",
}


def token(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def normalise(frame, environment, phase, framework=None):
    data = frame.copy()
    data.columns = [str(c).strip() for c in data.columns]
    if pd.Index(data.columns).str.lower().duplicated().any():
        raise ValueError("Duplicate column names.")
    lookup = {c.lower(): c for c in data.columns}
    for name, aliases in ALIASES.items():
        found = list(dict.fromkeys(lookup[a] for a in [name.lower(), *aliases] if a in lookup))
        if found:
            values = data[found[0]]
            for column in found[1:]:
                overlap = values.notna() & data[column].notna()
                if not values.loc[overlap].eq(data.loc[overlap, column]).all():
                    raise ValueError(f"Conflicting columns for {name}: {found}")
                values = values.combine_first(data[column])
            data = data.drop(columns=found)
            data[name] = values
    required = {"run_id", "TCP", "APFD"}
    if required - set(data):
        raise ValueError(f"Missing columns: {sorted(required - set(data))}")
    if phase not in {"Phase1", "Phase2"}:
        raise ValueError("phase must be Phase1 or Phase2.")
    if "phase" in data:
        labels = data.phase.map(token)
        use = labels.eq(token(phase)) | labels.eq(phase[-1])
        if phase == "Phase2":
            use |= labels.str.startswith("phase2")
        if not use.any():
            raise ValueError(f"No {phase} observations.")
        data = data.loc[use].copy()
    data["phase"] = phase
    if "environment" in data:
        expected = token(environment).replace("stochasticwindy", "windy")
        names = data.environment.dropna().map(token).str.replace("stochasticwindy", "windy", regex=False)
        if not names.eq(expected).all():
            raise ValueError("The input contains another environment.")
    data["environment"] = environment
    if framework is not None:
        if "framework" in data and data.framework.notna().any():
            present = data.framework.dropna().map(lambda v: FRAMEWORKS.get(token(v), str(v)))
            if not present.eq(framework).all():
                raise ValueError("The input contains another framework.")
        data["framework"] = framework
    elif "framework" not in data:
        if phase != "Phase1":
            raise ValueError("Phase2 requires a framework column.")
        data["framework"] = "RandomPool"
    else:
        data["framework"] = data.framework.map(lambda v: FRAMEWORKS.get(token(v), str(v)))
    if data[["run_id", "TCP", "framework"]].isna().any().any():
        raise ValueError("Missing run, method, or framework identifier.")
    data["TCP"] = data.TCP.astype(str).str.strip()
    data.loc[data.TCP.str.lower().eq("fifo"), "TCP"] = "FIFO"
    data.loc[data.TCP.str.lower().eq("random"), "TCP"] = "Random"
    data["run_id"] = data.run_id.astype(str).str.replace(r"^(\d+)\.0$", r"\1", regex=True)
    for name in METRICS:
        if name in data:
            data[name] = pd.to_numeric(data[name], errors="raise")
            if np.isinf(data[name]).any():
                raise ValueError(f"Infinite {name} observation.")
    for name in ["APFD", "FR"]:
        if name in data and not data[name].dropna().between(0, 1).all():
            raise ValueError(f"{name} outside [0, 1].")
    if data.duplicated(GROUP + ["run_id", "TCP"]).any():
        raise ValueError("Duplicate setting/run/method observations.")
    return data


def check_pairs(data, expected_run_ids=None, expected_methods=None):
    rows = []
    for keys, group in data.groupby(GROUP, sort=False, dropna=False):
        methods = sorted(group.TCP.unique())
        if not {"FIFO", "Random"}.issubset(methods):
            raise ValueError(f"{keys}: FIFO and Random are required.")
        if expected_methods is not None and set(methods) != set(expected_methods):
            raise ValueError(f"{keys}: method set differs from the input manifest.")
        runs = set(group.run_id)
        if expected_run_ids is not None and runs != set(map(str, expected_run_ids)):
            raise ValueError(f"{keys}: run IDs differ from the input manifest.")
        for run, pool in group.groupby("run_id", sort=False):
            if set(pool.TCP) != set(methods):
                raise ValueError(f"{keys}, run {run}: incomplete method set.")
            if "FR" in pool and pool.FR.notna().any():
                if pool.FR.isna().any() or pool.FR.max() - pool.FR.min() > 1e-9:
                    raise ValueError(f"{keys}, run {run}: methods have different failure rates.")
            for column in ["N", "outcome_hash", "checkpoint_sha256", "seed"]:
                if column in pool and pool[column].notna().any():
                    if pool[column].isna().any() or pool[column].nunique() != 1:
                        raise ValueError(f"{keys}, run {run}: inconsistent {column}.")
        rows.append(dict(zip(GROUP, keys), run_ids=",".join(sorted(runs)),
                         n_runs=len(runs), methods=",".join(methods)))
    return pd.DataFrame(rows)


def mask_unavailable_metrics(data, reasons):
    data = data.copy()
    for metric, reason in reasons.items():
        if metric in data:
            data[metric] = np.nan
            data[metric + "_status"] = reason
    return data


def describe(data):
    rows = []
    for keys, group in data.groupby(GROUP + ["TCP"], sort=False):
        for metric in METRICS:
            if metric not in group:
                continue
            values = group[metric].dropna()
            availability = "available" if len(values) == len(group) else "partial"
            if not len(values):
                availability = "unavailable"
            status_column = metric + "_status"
            reason = ";".join(sorted(group[status_column].dropna().astype(str).unique())) if status_column in group else ""
            rows.append(dict(zip(GROUP + ["TCP"], keys), metric=metric,
                             n_runs=len(group), n_available=len(values),
                             mean=values.mean(), sd=values.std(ddof=1),
                             availability=availability, availability_reason=reason))
    return pd.DataFrame(rows)


def compare(group, method, reference, label, bootstrap_seed=None):
    cols = ["run_id", "APFD"] + (["seed"] if "seed" in group else [])
    x = group.loc[group.TCP.eq(method), cols].rename(columns={"APFD": "x", "seed": "x_seed"})
    y = group.loc[group.TCP.eq(reference), cols].rename(columns={"APFD": "y", "seed": "y_seed"})
    joined = x.merge(y, on="run_id", how="outer", validate="one_to_one", indicator=True)
    complete = joined._merge.eq("both") & np.isfinite(joined.x) & np.isfinite(joined.y)
    matched = joined.loc[complete]
    seed_bad = False
    if "x_seed" in matched:
        known = matched.x_seed.notna() & matched.y_seed.notna()
        seed_bad = (matched.loc[known, "x_seed"] != matched.loc[known, "y_seed"]).any()
    result = {"n_pairs": len(matched), "unmatched_runs": int(joined._merge.ne("both").sum()),
              "n_unusable": len(joined) - len(matched), "p_raw": np.nan,
              "p_signed_rank": np.nan, "p_sign_test": np.nan, "delta_mean": np.nan,
              "analysis_status": "computed"}
    if seed_bad or len(matched) < paired.MIN_PAIRS_FOR_INFERENCE:
        result["analysis_status"] = "seed_mismatch" if seed_bad else "insufficient_repetitions"
        return result
    result.update(paired.paired_summary(matched.x.to_numpy(), matched.y.to_numpy(), label))
    if bootstrap_seed is not None:
        matched = matched.sort_values("run_id", key=lambda s: pd.to_numeric(s, errors="raise"))
        d = (matched.x - matched.y).to_numpy()
        rng = np.random.default_rng(bootstrap_seed)
        boot = d[rng.integers(0, len(d), size=(10000, len(d)))].mean(axis=1)
        result["ci95_low"], result["ci95_high"] = np.quantile(boot, [.025, .975])
    return result


def adjust_families(table, keys):
    table = table.copy()
    if table.empty:
        return table
    for raw, adjusted in [("p_raw", "p_holm"), ("p_signed_rank", "p_signed_rank_holm"),
                          ("p_sign_test", "p_sign_test_holm")]:
        table[adjusted] = np.nan
        for _, indices in table.groupby(keys, dropna=False).groups.items():
            indices = list(indices)
            values = table.loc[indices, raw]
            table.loc[indices, adjusted] = paired.holm(values.fillna(1).to_numpy())
            table.loc[table.index.isin(indices) & table[raw].isna(), adjusted] = np.nan
    table["family_size"] = table.groupby(keys, dropna=False)["p_raw"].transform("size")
    table["significant_holm"] = table.p_holm.le(paired.ALPHA) & table.analysis_status.eq("computed")
    return table


def paired_tables(data, source_id, bootstrap_seed=None):
    baseline, pairs = [], []
    for keys, group in data.groupby(GROUP, sort=False):
        meta = dict(zip(GROUP, keys), source_id=source_id, metric="APFD")
        methods = sorted(group.TCP.unique())
        framework = keys[-1]
        for reference in ["FIFO", "Random"]:
            for method in methods:
                if method == reference or (reference == "Random" and method == "FIFO"):
                    continue
                label = f"{source_id}|{framework}|APFD|{method}|{reference}"
                baseline.append({**meta, "TCP": method, "reference": reference,
                                 **compare(group, method, reference, label, bootstrap_seed)})
        for method, reference in combinations(methods, 2):
            label = f"pair|{source_id}|{framework}|APFD|{method}|{reference}"
            pairs.append({**meta, "TCP": method, "reference": reference,
                          **compare(group, method, reference, label, bootstrap_seed)})
    base = adjust_families(pd.DataFrame(baseline), GROUP + ["reference"])
    all_pairs = adjust_families(pd.DataFrame(pairs), GROUP)
    return base, all_pairs


def reporting_options(environment, phase):
    path = Path(__file__).with_name("input_manifest.json")
    if not path.is_file():
        return {}
    manifest = json.loads(path.read_text())
    entries = manifest.get("datasets", [])
    name = token(environment).replace("stochasticwindy", "windy")
    found = [row for row in entries if token(row["environment"]).replace("stochasticwindy", "windy") == name
             and row["phase"] == phase]
    if len(found) == 1:
        return found[0]
    return {}


def analyse_runs(frame, environment, phase, output_dir, framework=None, *,
                 source_id=None, reporting=None, expected_run_ids=None, expected_methods=None):
    options = reporting_options(environment, phase)
    source_id = source_id or options.get("reporting_seed_id") or options.get("source_id")
    source_id = source_id or f"{environment}_{phase}"
    reporting = reporting or options.get("reporting") or ("crafter" if environment == "Crafter" else "paired_signflip")
    data = normalise(frame, environment, phase, framework)
    inventory = check_pairs(data, expected_run_ids, expected_methods)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    summary = describe(data)
    summary.to_csv(output / "summary.csv", index=False)
    inventory.to_csv(output / "pairing.csv", index=False)
    if reporting == "crafter":
        group_cols = [] if phase == "Phase1" else ["framework"]
        base = crafter.paired_stats(data, group_cols, output / "apfd_comparisons")
        base = base.rename(columns={"CI_low": "ci95_low", "CI_high": "ci95_high",
                                    "paired_rank_biserial": "rank_biserial",
                                    "p_holm_setting": "p_holm"})
        base["environment"], base["phase"] = environment, phase
        if "framework" not in base:
            base["framework"] = "RandomPool"
        base["analysis_status"] = np.where(base.p_raw.notna(), "computed", "insufficient_repetitions")
        base["family_size"] = base.groupby(GROUP + ["reference"])["p_raw"].transform("size")
        base["source_id"] = source_id
        base["metric"] = "APFD"
        all_pairs = pd.DataFrame()
    elif reporting in {"paired_signflip", "connect4"}:
        bootstrap_seed = 2026 if reporting == "connect4" else None
        base, all_pairs = paired_tables(data, source_id, bootstrap_seed)
    else:
        raise ValueError(f"Unknown statistical procedure: {reporting}")
    base.to_csv(output / "apfd_comparisons.csv", index=False)
    base.loc[base.reference.eq("FIFO")].to_csv(output / "apfd_vs_fifo.csv", index=False)
    base.loc[base.reference.eq("Random")].to_csv(output / "apfd_vs_random.csv", index=False)
    if not all_pairs.empty:
        all_pairs.to_csv(output / "apfd_all_pairs.csv", index=False)
    return {"summary": summary, "comparisons": base, "all_pairs": all_pairs, "pairing": inventory}
