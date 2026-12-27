"""APFD plots and ranking-cost summaries."""

from pathlib import Path
import json

import matplotlib.pyplot as plt
import pandas as pd


FIGURE_NAMES = {
    "Taxi": "APFD_taxi", "FrozenLake": "APFD_frozenlake", "FourRooms": "APFD_fourrooms",
    "Windy": "APFD_windy", "Connect4": "APFD_Connect4", "CartPole": "APFD_cartpole",
    "LunarLander": "APFD_lunarlander", "Crafter": "APFD_crafter", "Pendulum": "APFD_pendulum",
}
REPRESENTATIVE_METHODS = {
    "Taxi": ("ValueReturnGap", "Gray"), "FrozenLake": ("Entropy", "Gray"),
    "Connect4": ("LatentVariance", "White"), "LunarLander": ("Entropy", "Gray"),
    "Pendulum": ("CEMEntropy", "White"), "Crafter": ("PartialReturn", "Black"),
}


def plot_phase1(summary, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    styles = json.loads(Path(__file__).with_name("plot_style.json").read_text())
    selected = summary.loc[summary.phase.eq("Phase1") & summary.metric.eq("APFD")]
    for environment, frame in selected.groupby("environment", sort=False):
        if frame.TCP.duplicated().any():
            raise ValueError(f"{environment}: duplicate APFD summary rows.")
        style = styles[environment]
        methods = frame.TCP.tolist()
        order = [method for method in style["order"] if method in methods]
        order += [method for method in methods if method not in order]
        values = frame.set_index("TCP").loc[order]
        values[["mean", "sd", "n_available"]].to_csv(output / f"{FIGURE_NAMES[environment]}.csv")
        with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42}):
            fig, ax = plt.subplots(figsize=(8 if len(order) > 9 else 6, 3))
            ax.bar(order, values["mean"], color=[style["colors"].get(t, "#888888") for t in order],
                   edgecolor="black", linewidth=0.5)
            ax.set_ylabel("APFD")
            ax.set_title(f"{environment} Phase 1")
            ax.tick_params(axis="x", rotation=35)
            for label in ax.get_xticklabels():
                label.set_horizontalalignment("right")
            fig.tight_layout()
            for suffix in [".pdf", ".png"]:
                fig.savefig(output / (FIGURE_NAMES[environment] + suffix), dpi=300, bbox_inches="tight")
            plt.close(fig)


def representative_costs(summary, comparisons, output):
    rows = []
    for environment, (method, category) in REPRESENTATIVE_METHODS.items():
        metrics = summary.loc[summary.environment.eq(environment) & summary.phase.eq("Phase1")
                              & summary.TCP.eq(method)].set_index("metric")
        paired = comparisons.loc[comparisons.environment.eq(environment) & comparisons.phase.eq("Phase1")
                                 & comparisons.TCP.eq(method) & comparisons.reference.eq("FIFO")]
        if len(paired) != 1:
            raise ValueError(f"{environment}: expected one {method} vs FIFO comparison.")
        row = {"environment": environment, "TCP": method, "category": category,
               "n_pairs": int(paired.iloc[0].n_pairs), "APFD_gain": paired.iloc[0].delta_mean}
        for metric in ["TCP_time", "Per_test_overhead", "Shared_probe_time", "Target_execution_time"]:
            for statistic in ["mean", "sd", "n_available"]:
                row[f"{metric}_{statistic}"] = metrics.loc[metric, statistic] if metric in metrics.index else float("nan")
        rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(Path(output) / "representative_costs.csv", index=False)
    return result
