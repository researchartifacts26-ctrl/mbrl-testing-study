"""Framework comparisons across the eight primary TCP configurations."""

from pathlib import Path
from itertools import combinations
from zipfile import ZipFile
import hashlib
import io
import json
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ENVIRONMENTS = ["Taxi", "FrozenLake", "FourRooms", "Windy", "Connect4", "CartPole", "Crafter", "Pendulum"]
FRAMEWORKS = ["QD-Testing", "STARLA", "NR-RL", "MDPFuzz", "RLMutation", "Indago"]
DYNAQ = ["Taxi", "FrozenLake", "FourRooms", "Windy"]
HEATMAP_ENVIRONMENTS = ENVIRONMENTS.copy()

def token(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())

fw_lookup = {token(name): name for name in FRAMEWORKS}
fw_lookup["qd"] = "QD-Testing"

def normalize(df, label):
    """Normalize identifiers only; do not change observations."""
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    if df.columns.duplicated().any():
        raise ValueError(f"{label}: duplicate column names.")

    aliases = {
        "run": ["run_id", "rep", "repetition"],
        "tcp": ["method", "tcp_method"],
        "framework": ["fw"],
        "environment": ["env"],
        "fr": ["failure_rate"],
        "n": ["n_tests", "actual_pool_size"],
        "outcome_hash": ["shared_outcomes_sha256", "pool_outcome_sha256"],
    }

    for canonical, alternatives in aliases.items():
        if canonical not in df.columns:
            present = [c for c in alternatives if c in df.columns]
            if len(present) > 1:
                raise ValueError(
                    f"{label}: ambiguous aliases for {canonical}: {present}"
                )
            if present:
                df = df.rename(columns={present[0]: canonical})

    # Accept Phase2 and the explicitly named common-pool Phase2 campaign.
    if "phase" in df.columns:
        phase2 = df["phase"].map(token).str.startswith("phase2")
        if not phase2.any():
            raise ValueError(f"{label}: no identifiable Phase-2 rows.")
        df = df.loc[phase2].copy()

    required = ["framework", "run", "tcp", "apfd", "fr"]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"{label}: missing columns {sorted(missing)}")

    if df[required].isna().any().any():
        raise ValueError(f"{label}: missing required values.")

    names = df["framework"].map(lambda value: fw_lookup.get(token(value)))
    if names.isna().any():
        raise ValueError(f"{label}: unrecognized framework names.")
    df["framework"] = names

    df["tcp"] = df["tcp"].astype(str).str.strip()
    df.loc[df["tcp"].str.lower().eq("fifo"), "tcp"] = "FIFO"
    df.loc[df["tcp"].str.lower().eq("random"), "tcp"] = "Random"

    run = pd.to_numeric(df["run"], errors="raise")
    if not np.isfinite(run).all() or not np.equal(run, np.floor(run)).all():
        raise ValueError(f"{label}: invalid run identifiers.")
    df["run"] = run.astype(int)

    for column in ["apfd", "fr"]:
        df[column] = pd.to_numeric(df[column], errors="raise")
        if not np.isfinite(df[column]).all():
            raise ValueError(f"{label}: non-finite {column}.")
        if not df[column].between(0, 1).all():
            raise ValueError(f"{label}: {column} outside [0, 1].")

    return df

def check_setting(df, environment, framework):
    """Check matched repetitions and recorded fixed-pool invariants."""
    label = f"{environment}/{framework}"
    if df.duplicated(["run", "tcp"]).any():
        raise ValueError(f"{label}: duplicate run/strategy records.")

    expected_n = 7 if environment == "Pendulum" else 10
    wide = df.pivot(index="run", columns="tcp", values="apfd").sort_index()

    if len(wide) != expected_n or wide.isna().any().any():
        raise ValueError(
            f"{label}: expected {expected_n} complete matched runs; "
            f"found {len(wide)}. No rows were imputed or truncated."
        )
    if "FIFO" not in wide.columns:
        raise ValueError(f"{label}: FIFO missing.")

    for run, group in df.groupby("run"):
        if group["fr"].max() - group["fr"].min() > 1e-9:
            raise ValueError(f"{label}, run {run}: failure rates differ.")

        for column in ["n", "outcome_hash", "checkpoint_sha256"]:
            if column not in group or not group[column].notna().any():
                continue
            if group[column].isna().any() or group[column].nunique() != 1:
                raise ValueError(
                    f"{label}, run {run}: inconsistent {column}."
                )

    # Equal FR alone is not treated as proof of episode identity.
    return wide

def sign_matrix(n):
    integers = np.arange(2 ** n, dtype=np.uint64)[:, None]
    bits = np.arange(n, dtype=np.uint64)[None, :]
    return 2.0 * ((integers >> bits) & 1).astype(float) - 1.0

def exact_two_sided(d):
    d = np.asarray(d, dtype=float)
    if np.all(d == 0):
        return 1.0
    null = sign_matrix(len(d)) @ d / len(d)
    return float(np.mean(np.abs(null) >= abs(d.mean()) - 1e-12))

def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p, kind="stable")
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(
        1.0,
        np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    )
    return adjusted

def rank_biserial(d):
    d = np.asarray(d, dtype=float)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    ranks = pd.Series(np.abs(d)).rank(method="average").to_numpy()
    return float((ranks[d > 0].sum() - ranks[d < 0].sum()) / ranks.sum())

def stars(p):
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "n.s."

def analyse_primary(data, output_directory):
    OUT = output_directory
    settings = {}
    setting_rows = []
    inventory = []

    for environment in ENVIRONMENTS:
        for framework in FRAMEWORKS:
            sub = data.loc[
                data["environment"].eq(environment)
                & data["framework"].eq(framework)
            ]
            wide = check_setting(sub, environment, framework)
            differences = wide.subtract(wide["FIFO"], axis=0)
            gains = differences.mean()
            best = "FIFO" if gains.max() == 0 else gains.idxmax()

            settings[(environment, framework)] = wide
            setting_rows.append({
                "environment": environment,
                "framework": framework,
                "best_tcp": best,
                "mean_delta_apfd": float(gains.max()),
                "n_runs": len(wide),
            })
            inventory.append({
                "environment": environment,
                "framework": framework,
                "run_ids": ",".join(map(str, wide.index)),
                "strategies": ",".join(wide.columns),
                "outcome_hash_available": (
                    "outcome_hash" in sub
                    and sub["outcome_hash"].notna().all()
                ),
            })

    setting_results = pd.DataFrame(setting_rows)
    setting_results.to_csv(OUT / "framework_synthesis_primary.csv", index=False)
    pd.DataFrame(inventory).to_csv(OUT / "pairing_inventory.csv", index=False)

    matrix = setting_results.pivot(
        index="framework", columns="environment", values="mean_delta_apfd"
    ).loc[FRAMEWORKS, ENVIRONMENTS]
    matrix.to_csv(OUT / "primary_heatmap_values.csv")

    primary_tables, all_pair_tables = [], []

    for (environment, framework), wide in settings.items():
        primary = []
        for method in wide.columns:
            if method == "FIFO":
                continue
            d = (wide[method] - wide["FIFO"]).to_numpy()
            primary.append({
                "environment": environment, "framework": framework,
                "method": method, "reference": "FIFO", "n_pairs": len(d),
                "delta_mean": float(d.mean()),
                "p_raw": exact_two_sided(d),
                "rank_biserial": rank_biserial(d),
            })
        primary = pd.DataFrame(primary)
        primary["p_holm_vs_FIFO"] = holm(primary["p_raw"])
        primary_tables.append(primary)

        pair_rows = []
        for method_a, method_b in combinations(wide.columns, 2):
            d = (wide[method_a] - wide[method_b]).to_numpy()
            pair_rows.append({
                "environment": environment, "framework": framework,
                "method_a": method_a, "method_b": method_b,
                "n_pairs": len(d), "delta_a_minus_b": float(d.mean()),
                "p_raw": exact_two_sided(d),
                "rank_biserial": rank_biserial(d),
            })
        pair_rows = pd.DataFrame(pair_rows)
        pair_rows["p_holm_all_pairs"] = holm(pair_rows["p_raw"])
        all_pair_tables.append(pair_rows)

    pd.concat(primary_tables, ignore_index=True).to_csv(
        OUT / "Phase2_primary_comparisons_vs_FIFO.csv", index=False
    )
    pd.concat(all_pair_tables, ignore_index=True).to_csv(
        OUT / "Phase2_all_pairs_for_S10.csv", index=False
    )

    # Reselect the best ordering for every joint sign assignment.
    run_ids = sorted({int(r) for w in settings.values() for r in w.index})
    if len(run_ids) > 16:
        raise ValueError(
            "More than 16 distinct run labels. Check block definitions; "
            "the code will not automatically renumber or combine them."
        )
    block_position = {run: i for i, run in enumerate(run_ids)}
    signs = sign_matrix(len(run_ids))
    null = np.zeros((len(signs), len(FRAMEWORKS)))

    for (environment, framework), wide in settings.items():
        d = wide.subtract(wide["FIFO"], axis=0).to_numpy()
        positions = [block_position[int(run)] for run in wide.index]
        null_method_means = signs[:, positions] @ d / len(wide)
        null[:, FRAMEWORKS.index(framework)] += (
            null_method_means.max(axis=1) / len(ENVIRONMENTS)
        )

    observed = matrix.mean(axis=1).to_numpy()
    p_raw = np.mean(null >= observed[None, :] - 1e-12, axis=0)
    p_holm = holm(p_raw)

    summary = pd.DataFrame({
        "Framework": FRAMEWORKS,
        "Mean_Delta_APFD": observed,
        "SD_across_configurations": matrix.std(axis=1, ddof=1).to_numpy(),
        "N_configurations": len(ENVIRONMENTS),
        "p_selection_aware": p_raw,
        "p_Holm_six_frameworks": p_holm,
        "Stars": [stars(p) for p in p_holm],
    })
    summary.to_csv(OUT / "framework_summary_and_tests.csv", index=False)
    np.savez_compressed(
        OUT / "framework_null_distribution.npz",
        statistics=null, frameworks=np.array(FRAMEWORKS),
        run_ids=np.array(run_ids),
    )

    latex_rows = "\n".join(
        f"{r.Framework} & {r.Mean_Delta_APFD:.3f}" + r" \\"
        for r in summary.sort_values(
            "Mean_Delta_APFD", ascending=False
        ).itertuples(index=False)
    )
    (OUT / "Table7_S8_numeric_rows.tex").write_text(
        latex_rows + "\n", encoding="utf-8"
    )

    return matrix, summary, latex_rows

class SavedCampaign:
    def __init__(self, directory, archive=None):
        self.directory = Path(directory)
        self.archive = ZipFile(archive) if archive else None
        self.members_used = {}

    def read(self, relative):
        path = self.directory / relative
        if path.is_file():
            content = path.read_bytes()
            source = str(path)
        elif self.archive:
            matches = [n for n in self.archive.namelist() if n == relative or n.endswith("/" + relative)]
            if len(matches) != 1:
                raise FileNotFoundError(f"Expected one saved campaign member: {relative}")
            source = matches[0]
            content = self.archive.read(source)
        else:
            raise FileNotFoundError(f"Missing saved campaign member: {path}")
        self.members_used[relative] = {"source": source, "sha256": hashlib.sha256(content).hexdigest()}
        return content

    def close(self):
        if self.archive:
            self.archive.close()

def binary_array(values, label):
    values = np.asarray(values)
    if not np.isin(values, [0, 1, False, True]).all():
        raise ValueError(f"{label}: expected explicit binary values.")
    return values.astype(bool)

def episode_apfd(failures):
    failures = np.asarray(failures, dtype=bool)
    n, m = len(failures), int(failures.sum())
    if n == 0 or m == 0:
        raise ValueError("APFD is not defined here for an empty or failure-free pool.")
    return float(1 - np.sum(np.flatnonzero(failures) + 1) / (n * m) + 1 / (2 * n))

def apply_goal_oracle(recorded, campaign_directory, campaign_archive, output_directory):
    """Calculate FrozenLake mutation APFD from saved goal states and orderings."""
    candidate = recorded.copy()
    rows, pool_rows = [], []
    maximum_reproduction_error = 0.0
    selector = recorded.environment.eq("FrozenLake") & recorded.framework.eq("RLMutation")
    block = recorded.loc[selector]
    if len(block) != 80:
        raise ValueError("Expected 80 FrozenLake mutation records.")
    campaign = SavedCampaign(campaign_directory, campaign_archive)
    try:
        for run in sorted(block.run.unique()):
            prefix = f"FrozenLake/run_{int(run):02d}"
            records = [json.loads(line) for line in campaign.read(prefix + "/target_outcomes.jsonl").decode().splitlines() if line.strip()]
            targets = {record["test_id"]: record for record in records}
            if len(records) != 1500 or len(targets) != 1500:
                raise ValueError(f"Run {run}: expected 1,500 distinct saved targets.")
            ids = sorted(targets)
            old_failures = binary_array([targets[t]["failure"] for t in ids], "recorded failure")
            new_failures = ~binary_array([targets[t]["base_state_is_goal"] for t in ids], "actual goal state")
            label_hash = hashlib.sha256(json.dumps([(t, bool(f)) for t, f in zip(ids, new_failures)], separators=(",", ":")).encode()).hexdigest()
            pool_rows.append({"run": int(run), "n": len(ids), "recorded_failures": int(old_failures.sum()),
                "actual_goal_failures": int(new_failures.sum()), "changed_labels": int(np.sum(old_failures != new_failures))})
            for method in sorted(block.tcp.unique()):
                if not re.fullmatch(r"[A-Za-z0-9_-]+", method):
                    raise ValueError(f"Unexpected ordering name: {method}")
                order = pd.read_csv(io.BytesIO(campaign.read(prefix + "/orders/" + method + ".csv")))
                if len(order) != 1500 or not order.test_id.is_unique or set(order.test_id) != set(targets):
                    raise ValueError(f"Run {run}/{method}: the ordering does not contain the same 1,500 targets.")
                if "rank" in order:
                    ranks = pd.to_numeric(order["rank"], errors="raise").to_numpy()
                    if not np.array_equal(ranks, np.arange(1, 1501)):
                        raise ValueError(f"Run {run}/{method}: unexpected rank sequence.")
                old = binary_array([targets[t]["failure"] for t in order.test_id], "source labels")
                new = ~binary_array([targets[t]["base_state_is_goal"] for t in order.test_id], "goal labels")
                if "failure" in order and not np.array_equal(old, binary_array(order.failure, "ordering labels")):
                    raise ValueError(f"Run {run}/{method}: stored failure labels disagree.")
                mask = selector & recorded.run.eq(run) & recorded.tcp.eq(method)
                if mask.sum() != 1:
                    raise ValueError(f"Run {run}/{method}: missing/duplicate source metric.")
                source_row = recorded.loc[mask].iloc[0]
                old_apfd, new_apfd = episode_apfd(old), episode_apfd(new)
                error = max(abs(source_row.apfd - old_apfd), abs(source_row.fr - old.mean()))
                maximum_reproduction_error = max(maximum_reproduction_error, error)
                if error > 1e-10:
                    raise ValueError(f"Run {run}/{method}: source metric cannot be reproduced from saved outcomes ({error}).")
                candidate.loc[mask, ["apfd", "fr", "n", "n_failures"]] = [new_apfd, new.mean(), len(new), int(new.sum())]
                candidate.loc[mask, "oracle"] = "actual_final_goal"
                candidate.loc[mask, "oracle_label_sha256"] = label_hash
                rows.append({"run": int(run), "tcp": method, "recorded_apfd": old_apfd,
                    "actual_goal_apfd": new_apfd, "recorded_fr": float(old.mean()), "actual_goal_fr": float(new.mean())})
        unchanged = ~selector
        if not np.allclose(candidate.loc[unchanged, ["apfd", "fr"]], recorded.loc[unchanged, ["apfd", "fr"]], rtol=0, atol=0):
            raise AssertionError("An unrelated configuration changed.")
        pd.DataFrame(rows).to_csv(output_directory / "FrozenLake_oracle_comparison_per_run.csv", index=False)
        pd.DataFrame(pool_rows).to_csv(output_directory / "FrozenLake_label_comparison.csv", index=False)
        proof = {"status": "verified_goal_oracle", "changed_setting": "FrozenLake/RLMutation only",
            "definition": "Success iff the actual final base-environment state is the goal; initially satisfied goals count as success.",
            "maximum_recorded_metric_reproduction_error": maximum_reproduction_error,
            "saved_source_members": campaign.members_used, "new_environment_executions": 0,
            "changed_label_count": int(pd.DataFrame(pool_rows).changed_labels.sum())}
        (output_directory / "goal_oracle_provenance.json").write_text(json.dumps(proof, indent=2))
        return candidate, proof
    finally:
        campaign.close()

def plot_results(matrix, summary, output_directory, suffix="", show=False, pdf=True):
    palette = {"QD-Testing": "#580F41", "STARLA": "#069AF3", "NR-RL": "#E41A1C",
               "MDPFuzz": "#984EA3", "RLMutation": "#41AB5D", "Indago": "#40E0D0"}
    displayed = matrix.loc[FRAMEWORKS, HEATMAP_ENVIRONMENTS].copy()
    if displayed.shape != (6, 8) or not np.isfinite(displayed.to_numpy()).all():
        raise ValueError("Figure 5 requires complete results for six frameworks and eight primary configurations.")
    displayed.to_csv(output_directory / "heatmap_values_primary_eight.csv")
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(6.2, 3.6))
        observed = summary.Mean_Delta_APFD.to_numpy()
        sd = summary.SD_across_configurations.to_numpy()
        x = np.arange(len(FRAMEWORKS))
        ax.bar(x, observed, yerr=sd, color=[palette[f] for f in FRAMEWORKS], edgecolor="black", linewidth=.7, capsize=4)
        ax.set_xticks(x, FRAMEWORKS, rotation=20, ha="right")
        ax.set_ylabel("Mean best-observed ΔAPFD vs FIFO")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.25)
        ax.axhline(0, color="black", linewidth=.6)
        for i, label in enumerate(summary.Stars):
            ax.annotate(label, xy=(i + .2, observed[i]), xytext=(0, -5), textcoords="offset points",
                ha="center", va="top", fontsize=9, fontweight="bold",
                bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none"}, zorder=10)
        ax.set_ylim(min(0, float((observed - sd).min()) - .01), float((observed + sd).max()) + .06)
        fig.tight_layout()
        name = output_directory / ("framework_tcp_benefit" + ("_" + suffix if suffix else ""))
        if pdf:
            fig.savefig(name.with_suffix(".pdf"))
        fig.savefig(name.with_suffix(".png"), dpi=220)
        if show:
            plt.show()
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10.0, 4.35))
        cmap = plt.get_cmap("RdYlBu_r").copy()
        values = displayed.to_numpy()
        heat = ax.imshow(values, cmap=cmap, aspect="auto", vmin=0, vmax=.5)
        ax.set_xticks(np.arange(len(HEATMAP_ENVIRONMENTS)), HEATMAP_ENVIRONMENTS,
                      rotation=30, ha="right")
        ax.set_yticks(np.arange(len(FRAMEWORKS)), FRAMEWORKS)
        for i in range(len(FRAMEWORKS)):
            for j in range(len(HEATMAP_ENVIRONMENTS)):
                value = values[i, j]
                rgb = heat.cmap(heat.norm(value))[:3]
                luminance = .299 * rgb[0] + .587 * rgb[1] + .114 * rgb[2]
                color = "black" if luminance > .5 else "white"
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", color=color,
                        fontsize=8, fontweight="bold")
        for center, title in [(1.5, "Dyna-Q"), (4.5, "MuZero"), (6, "DreamerV3"), (7, "PETS")]:
            ax.text(center, 1.035, title, transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontweight="bold")
        fig.colorbar(heat, ax=ax, label="Best-observed ΔAPFD", pad=.025)
        fig.suptitle("Framework × Environment TCP Gain (ΔAPFD)", y=.99, fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, .94))
        name = output_directory / ("delta_apfd_heatmap" + ("_" + suffix if suffix else ""))
        if pdf:
            fig.savefig(name.with_suffix(".pdf"))
        fig.savefig(name.with_suffix(".png"), dpi=220)
        if show:
            plt.show()
        plt.close(fig)
