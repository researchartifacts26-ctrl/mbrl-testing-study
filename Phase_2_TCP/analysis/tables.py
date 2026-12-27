"""Statistical table layouts."""

from pathlib import Path
import json

import pandas as pd


TABLES = {
    "S1_Taxi": ("Taxi", None),
    "S2_FrozenLake": ("FrozenLake", None),
    "S3_Connect4": ("Connect4", None),
    "S4_CartPole": ("CartPole", ["LatentVariance", "LatentNorm", "FIFO", "Random",
                                  "Entropy", "Margin", "Confidence", "ValueReturnGap"]),
    "S5_LunarLander": ("LunarLander", ["Entropy", "Confidence", "Margin", "LatentVariance",
                                        "LatentNorm", "FIFO", "Random"]),
    "S6_Pendulum": ("Pendulum", None),
    "S7_Crafter": ("Crafter", None),
}


def phase1_tables(summary, comparisons, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for filename, (environment, methods) in TABLES.items():
        means = summary.loc[summary.environment.eq(environment) & summary.phase.eq("Phase1")
                            & summary.metric.eq("APFD"), ["TCP", "mean", "sd", "n_available"]]
        means = means.rename(columns={"mean": "APFD_mean", "sd": "APFD_sd", "n_available": "n_runs"})
        tests = comparisons.loc[comparisons.environment.eq(environment) & comparisons.phase.eq("Phase1")
                                & comparisons.reference.eq("FIFO"), ["TCP", "delta_mean", "ci95_low",
                                    "ci95_high", "p_holm", "rank_biserial", "n_pairs", "family_size"]]
        table = means.merge(tests, on="TCP", how="left", validate="one_to_one")
        if methods is not None:
            if not set(methods).issubset(table.TCP):
                raise ValueError(f"{environment}: a displayed method is absent.")
            table = table.set_index("TCP").loc[methods].reset_index()
        else:
            table = table.sort_values("APFD_mean", ascending=False, kind="stable")
        table.to_csv(output / (filename + ".csv"), index=False)


def signal_group_table(summary, comparisons, output):
    groups = json.loads(Path(__file__).with_name("signal_groups.json").read_text())
    rows = []
    for environment, members in groups.items():
        means = summary.loc[summary.environment.eq(environment) & summary.phase.eq("Phase1")
                            & summary.metric.eq("APFD")].set_index("TCP")
        if not set(["FIFO", *members]).issubset(means.index):
            raise ValueError(f"{environment}: a signal-group member is absent.")
        if means.index.duplicated().any():
            raise ValueError(f"{environment}: duplicate APFD means.")
        selected = means.loc[members, "mean"]
        best = means["mean"].idxmax()
        test = comparisons.loc[comparisons.environment.eq(environment) & comparisons.phase.eq("Phase1")
                               & comparisons.reference.eq("FIFO") & comparisons.TCP.eq(best)]
        if len(test) != 1:
            raise ValueError(f"{environment}: the highest-mean ordering needs one FIFO comparison.")
        result = test.iloc[0]
        rows.append({"environment": environment, "signal_group": " / ".join(members),
                     "group_APFD_min": selected.min(), "group_APFD_max": selected.max(),
                     "highest_mean_ordering": best, "best_APFD": means.loc[best, "mean"],
                     "FIFO_APFD": means.loc["FIFO", "mean"], "p_holm_vs_FIFO": result.p_holm,
                     "significant_improvement_vs_FIFO": bool(result.p_holm < .05 and result.delta_mean > 0),
                     "group_definition": "descriptive_membership"})
    result = pd.DataFrame(rows)
    result.to_csv(Path(output) / "S9_signal_groups.csv", index=False)
    return result
