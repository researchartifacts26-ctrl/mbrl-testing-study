"""Small sufficient statistics for the frozen Taxi analysis.

Only the way saved rows are read and retained changes. Native inference,
budget definitions, failure labels and plotting styles come from the frozen
analysis modules.
"""

from array import array
from collections import Counter, defaultdict
import gzip
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

import analysis
from experiment_core import FRAMEWORKS
import native_statistics as native
import reviewer_analyses as reviewer
from visual_style import FRAMEWORK_COLORS, FRAMEWORK_STYLES


PREFIXES = (300, 1500)
ROLE_FIELDS = ("task", "environment", "agent", "framework", "condition", "run",
               "policy_origin", "role")
CONTINUOUS_FIELDS = tuple(sorted({field for fields in native.CONTINUOUS.values() for field in fields}))


class NativeGroup:
    def __init__(self, record, ordinal):
        fields = ("claim", "unit", "variant", "intervention_scope", *native.SELECTORS)
        self.record = {field: record[field] for field in fields if field in record}
        self.first = ordinal
        self.count = 0
        self.conclusive = 0
        self.alarms = 0
        self.validated = Counter()
        self.values = {field: [] for field in CONTINUOUS_FIELDS}

    def add(self, record, ordinal):
        self.count += 1
        alarm, truth = record.get("native_alarm"), record.get("truth")
        eligible = record.get("inference_eligible", True) is not False
        if type(alarm) is bool and eligible:
            self.conclusive += 1
            self.alarms += alarm
            if type(truth) is bool:
                self.validated[("T" if truth == alarm else "F") + ("P" if alarm else "N")] += 1
        for field in CONTINUOUS_FIELDS:
            if native._finite(record.get(field)):
                self.values[field].append((ordinal, float(record[field])))

    def merge(self, other):
        self.first = min(self.first, other.first)
        self.count += other.count
        self.conclusive += other.conclusive
        self.alarms += other.alarms
        self.validated.update(other.validated)
        for field in CONTINUOUS_FIELDS:
            self.values[field].extend(other.values[field])

    def alarm_rates(self, identity):
        counts = self.validated
        positives, negatives = counts["TP"] + counts["FN"], counts["FP"] + counts["TN"]
        alarms = counts["TP"] + counts["FP"]
        return {**identity, **{key: counts[key] for key in ("TP", "FP", "TN", "FN")},
                "negative_reference_cases": negatives, "positive_reference_cases": positives,
                "unvalidated_or_inconclusive": self.count - sum(counts.values()),
                "false_positive_rate": counts["FP"] / negatives if negatives else None,
                "false_negative_rate": counts["FN"] / positives if positives else None,
                "precision": counts["TP"] / alarms if alarms else None,
                "recall": counts["TP"] / positives if positives else None,
                "scope": "This native claim, decision unit, variant and actual validated case set only"}

    def endpoints(self, identity):
        framework, claim = identity["framework"], identity["native_claim"]
        counts = {"native_decisions": self.count, "conclusive_decisions": self.conclusive,
                  "native_alarms": self.alarms, "native_inconclusive": self.count - self.conclusive}
        status = "applicable" if self.conclusive == self.count else (
            "partially_inconclusive_native_decisions" if self.conclusive else "no_conclusive_native_decision")
        if (framework, claim) in native.CONTINUOUS and framework != "F-Oracle":
            rows = [native._endpoint(identity, "native_alarm_fraction", None,
                                    "binary_alarm_not_defined_for_continuous_capability", False, **counts)]
        else:
            rows = [native._endpoint(identity, "native_alarm_fraction",
                                    self.alarms / self.conclusive if self.conclusive else None,
                                    status, native._testable_alarm(framework, claim, identity["variant_parameters"]), **counts),
                    native._endpoint(identity, "native_conclusive_fraction", self.conclusive / self.count,
                                     "applicable", False, **counts)]
        for field in native.CONTINUOUS.get((framework, claim), ()):
            values = [value for _, value in sorted(self.values[field])]
            status = "applicable" if len(values) == self.count else (
                "partially_inconclusive_native_values" if values else "native_value_unavailable")
            if framework != "SBF" and self.count != 1:
                raise ValueError(f"Duplicate {framework} scalar result for one native variant and run")
            rows.append(native._endpoint(identity, field, float(np.mean(values)) if values else None,
                                         status, True, native_decisions=self.count,
                                         observed_native_values=len(values),
                                         aggregation="mean_of_actual_native_comparisons" if framework == "SBF" else "source_scalar"))
        for row in rows:
            row["comparison_planned"] = (row["endpoint"] in native.CONTINUOUS.get((framework, claim), ())
                or row["endpoint"] == "native_alarm_fraction" and
                native._testable_alarm(framework, claim, identity["variant_parameters"]))
        return rows


class UnitDerived:
    """Accumulate one unit without retaining trajectories or decision payloads."""

    def __init__(self):
        self.execution_count = 0
        self.prefix_episodes = []
        self.prefix_curves = {}
        self.common_count = 0
        self.failing_starts = set()
        self.roles = {}
        self.confusion = {}
        self.native_groups = {}
        self.decision_keys = set()
        self.decision_count = 0

    def consume(self, kind, row):
        if kind == "episode":
            self.execution_count += 1
            if self.execution_count <= max(PREFIXES):
                fields = ("framework", "condition", "run", "common_endpoint_eligible", "task_failure",
                          "start_state", "failure_types", "execution_seconds")
                self.prefix_episodes.append({key: row[key] for key in fields})
            if row["common_endpoint_eligible"]:
                self.common_count += 1
                if row["task_failure"]:
                    self.failing_starts.add(row["start_state"])
            key = tuple(row[field] for field in ROLE_FIELDS)
            if key not in self.roles:
                self.roles[key] = {"count": 0, "complete": 0, "failed": 0,
                                   "types": Counter(), "policies": set()}
            group = self.roles[key]
            group["count"] += 1
            group["policies"].add(row["q_sha256"])
            if type(row["task_failure"]) is bool:
                group["complete"] += 1
                group["failed"] += row["task_failure"]
                group["types"].update(label for label in analysis.FAILURE_TYPES if label in row["failure_types"])
        elif kind == "curve":
            if row["charged_execution"] in PREFIXES:
                fields = ("framework", "condition", "run", "charged_execution",
                          "initial_coverage_300", "visited_coverage_500")
                self.prefix_curves[row["charged_execution"]] = {key: row[key] for key in fields}
        elif kind == "alarm":
            if "key" in row:
                if row["key"] in self.decision_keys:
                    raise ValueError("Duplicate native decision key")
                self.decision_keys.add(row["key"])
            self.decision_count += 1
            key = (row["framework"], row["condition"], row["run"], row["claim"], row["unit"],
                   row.get("intervention_scope", "native_target"))
            if key not in self.confusion:
                self.confusion[key] = {"count": 0, "classes": Counter()}
            group = self.confusion[key]
            group["count"] += 1
            if row["confusion_class"] is not None:
                group["classes"][row["confusion_class"]] += 1
            fields = ("claim", "unit", "variant", "intervention_scope", *native.SELECTORS)
            selector = {field: row[field] for field in fields if field in row}
            key = json.dumps(selector, sort_keys=True, separators=(",", ":"), allow_nan=False)
            if key not in self.native_groups:
                self.native_groups[key] = NativeGroup(row, self.decision_count)
            self.native_groups[key].add(row, self.decision_count)
        else:
            raise ValueError(f"Unknown derived row kind: {kind}")

    def finish(self, run, summary, config):
        prefixes = reviewer.budget_prefixes(self.prefix_episodes, list(self.prefix_curves.values()), [run])
        for row in prefixes:
            row["actual_executions"] = self.execution_count
        role_rows = []
        for key, values in self.roles.items():
            complete, failed = values["complete"], values["failed"]
            for label in analysis.FAILURE_TYPES:
                count = values["types"][label]
                role_rows.append({**dict(zip(ROLE_FIELDS, key)), "failure_type": label,
                    "complete_policy_episodes": complete, "other_executions": values["count"] - complete,
                    "failure_episodes": count, "all_failed_episodes": failed,
                    "prevalence_over_episodes": count / complete if complete else None,
                    "prevalence_over_failures": count / failed if failed else None,
                    "distinct_policy_hashes": len(values["policies"]), "multi_label": True,
                    "descriptive_only": True,
                    "scope": "actual_native_execution_role_not_a_common_eighteen_way_endpoint"})
        confusion_rows = []
        for key, values in self.confusion.items():
            counts = values["classes"]
            negatives, positives = counts["FP"] + counts["TN"], counts["TP"] + counts["FN"]
            confusion_rows.append({"framework": key[0], "condition": key[1], "run": key[2], "claim": key[3],
                "native_unit": key[4], "intervention_scope": key[5],
                **{name: counts[name] for name in ("TP", "FP", "TN", "FN")},
                "native_decisions": values["count"], "unvalidated_or_inconclusive": values["count"] - sum(counts.values()),
                "false_positive_rate": counts["FP"] / negatives if negatives else None,
                "false_negative_rate": counts["FN"] / positives if positives else None,
                "precision": counts["TP"] / (counts["TP"] + counts["FP"]) if counts["TP"] + counts["FP"] else None,
                "recall": counts["TP"] / positives if positives else None,
                "negative_reference_cases": negatives, "positive_reference_cases": positives,
                "scope": "This claim and native decision unit only; not a universal framework FPR"})

        base = native._base(run, summary, config)
        framework = run["framework"]
        endpoints, alarm_rates = [], []
        if framework in native.POPULATION_METHODS:
            applicability = {**base, "applicability_status": "handled_by_native_population_finalizer",
                "reason": "Ten trained pairs produce one population decision; it is not ten independent native decisions"}
        else:
            if framework in native.COMPARABLE_FRAMEWORKS:
                status = "common_endpoint_inference_in_inferential_statistics"
            elif summary:
                status = "native_endpoint_extraction_available"
            else:
                status = "native_summary_not_yet_available"
            applicability = {**base, "applicability_status": status,
                "native_decisions_recorded": self.decision_count,
                "reason": summary.get("stop_reason", "No native score is invented for an unexecuted assay stage")}
            grouped, identities = {}, {}
            for group in self.native_groups.values():
                identity = native._native_identity(base, group.record, summary)
                key = tuple(identity[field] for field in ("native_claim", "native_unit", "variant", "intervention_scope"))
                if key in grouped:
                    grouped[key].merge(group)
                else:
                    grouped[key] = group
                    identities[key] = identity
            for key, group in sorted(grouped.items(), key=lambda item: item[1].first):
                identity = identities[key]
                alarm_rates.append(group.alarm_rates(identity))
                if framework not in native.COMPARABLE_FRAMEWORKS:
                    endpoints.extend(group.endpoints(identity))
            if summary and framework not in native.COMPARABLE_FRAMEWORKS:
                extracted = native._summary_endpoints(base, summary)
                for row in extracted:
                    row["comparison_planned"] = row["endpoint"] != "reference_found"
                endpoints.extend(extracted)
        return {"budget_prefixes": prefixes,
                "common_input": {"condition": run["condition"], "framework": framework,
                    "eligible_episodes": self.common_count, "failing_starts": sorted(self.failing_starts)},
                "native_execution_failure_diversity": role_rows,
                "native_alarm_validation": confusion_rows,
                "native_endpoint_by_run": endpoints,
                "native_endpoint_applicability": [applicability],
                "native_alarm_rates_by_run": alarm_rates}


def finalize_derived(cached_units, run_metrics, detection, catalogue, config):
    if len({native._run_key(row) for row in run_metrics}) != len(run_metrics):
        raise ValueError("Duplicate native-analysis run identifiers")
    names = ("budget_prefixes", "native_execution_failure_diversity", "native_alarm_validation",
             "native_endpoint_by_run", "native_endpoint_applicability", "native_alarm_rates_by_run")
    result = {name: [row for unit in cached_units for row in unit[name]] for name in names}
    endpoints = result["native_endpoint_by_run"]
    keys = [tuple(row.get(field) for field in (*native.GROUP_FIELDS, "condition", "run")) for row in endpoints]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate native endpoint within a run")
    result["native_endpoint_aggregates"] = native._aggregate(endpoints, config, ["value"])
    result["native_clean_fault_statistics"] = native._paired_comparisons(endpoints, config)
    result["native_alarm_aggregates"] = native._aggregate(result["native_alarm_rates_by_run"], config,
        ["TP", "FP", "TN", "FN", "false_positive_rate", "false_negative_rate", "precision", "recall"])
    available, counts, failures = defaultdict(set), defaultdict(int), defaultdict(set)
    for unit in cached_units:
        data = unit["common_input"]
        if data["eligible_episodes"]:
            condition, framework = data["condition"], data["framework"]
            available[condition].add(framework)
            counts[(condition, framework)] += data["eligible_episodes"]
            failures[(condition, framework)].update(data["failing_starts"])
    overlaps = []
    for condition in sorted(available):
        for left, right in combinations(FRAMEWORKS, 2):
            compatible = left in available[condition] and right in available[condition]
            row = {"task": "taxi", "agent": "dynaq", "condition": condition,
                   "framework_left": left, "framework_right": right,
                   "universe": "300_standard_reset_configurations", "universe_size": 300,
                   "aggregation": "union_over_actual_tester_runs_descriptive_only",
                   "eligible_episodes_left": counts[(condition, left)],
                   "eligible_episodes_right": counts[(condition, right)],
                   "status": "available" if compatible else "no_eligible_common_subject_episodes",
                   "compatible_budget_contract": left in native.COMPARABLE_FRAMEWORKS and right in native.COMPARABLE_FRAMEWORKS,
                   "jaccard": None}
            if compatible:
                row.update(reviewer._overlap(failures[(condition, left)], failures[(condition, right)]))
            overlaps.append(row)
    result["failing_input_complementarity"] = overlaps
    result["mbrl_fault_complementarity"] = reviewer.fault_complementarity(detection, catalogue)
    frontier, associations = reviewer.effectiveness_efficiency(run_metrics, config)
    result["effectiveness_efficiency_frontier"] = frontier
    result["effectiveness_efficiency_association"] = associations
    return result


CURVE_COLUMNS = ("charged_execution", "run", "visited_states_seen", "initial_coverage_300",
                 "visited_coverage_500", "all_interaction_coverage_500")


def read_framework_curves(curve_sources, framework):
    """Read numeric plotting fields for just one framework's baselines."""
    values = {name: array("d") for name in CURVE_COLUMNS}
    published = array("b")
    for source in curve_sources:
        unit = source["unit"]
        if unit["framework"] != framework or unit["condition"] not in {"published", "native_clean"}:
            continue
        with gzip.open(source["path"], "rt", encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                if any(row[field] != unit[field] for field in ("framework", "condition", "run")):
                    raise ValueError("Curve cache has an unexpected unit identity")
                for name in CURVE_COLUMNS:
                    values[name].append(row[name])
                published.append(unit["condition"] == "published")
    frame = pd.DataFrame({name: np.frombuffer(value, dtype=np.float64) for name, value in values.items()}, copy=False)
    frame["published"] = np.frombuffer(published, dtype=np.int8).astype(bool)
    return frame


def draw_coverage_figures(directory, curve_sources, progress=None):
    """Draw the original four coverage figures without a campaign DataFrame."""
    import matplotlib.pyplot as plt

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    # The original plots exist whenever any coverage rows exist, including
    # a partial campaign whose only rows currently belong to fault conditions.
    has_rows = False
    for source in curve_sources:
        with gzip.open(source["path"], "rt", encoding="utf-8") as handle:
            if handle.readline():
                has_rows = True
                break
    if not has_rows:
        return
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.bbox": "tight", "svg.fonttype": "none"})
    specifications = (
        (300, "initial_coverage_300", "Initial configuration coverage (300 standard resets)"),
        (500, "visited_coverage_500", "Subject policy state coverage (500 observation IDs; auxiliary walks excluded)"),
        (500, "all_interaction_coverage_500", "Framework interaction coverage (500 observation IDs; includes tester setups)"))
    figures = [plt.subplots(figsize=(11, 6)) for _ in specifications]
    grid, axes = plt.subplots(6, 3, figsize=(15, 18), sharey=True)
    for grid_ax, name in zip(axes.flat, FRAMEWORKS):
        if progress:
            progress(f"Coverage figure: {name}")
        group = read_framework_curves(curve_sources, name)
        baseline = group[group.published]
        if not baseline.empty:
            for (_, field, _), (_, ax) in zip(specifications, figures):
                pivot = baseline.pivot_table(index="charged_execution", columns="run", values=field)
                count = pivot.count(axis=1)
                full = count == len(pivot.columns)
                mean = pivot.mean(axis=1)
                linestyle, marker = FRAMEWORK_STYLES[name]
                ax.plot(mean.index, mean.values, color=FRAMEWORK_COLORS[name], label=name,
                        alpha=.9, linewidth=1.6, drawstyle="steps-post", linestyle=linestyle,
                        marker=marker, markersize=3, markevery=max(1, len(mean) // 12))
                if full.any():
                    common = pivot.loc[full]
                    ax.fill_between(common.index, common.quantile(.25, axis=1), common.quantile(.75, axis=1),
                                    color=FRAMEWORK_COLORS[name], alpha=.08, step="post")
        if group.empty or group["visited_states_seen"].max() == 0:
            grid_ax.text(.5, .45, "No primary-policy trajectory\ncoverage in this native assay",
                         transform=grid_ax.transAxes, ha="center", va="center", fontsize=9, color="#666666")
        else:
            for _, run in group.groupby("run"):
                grid_ax.step(run.charged_execution, run.visited_coverage_500, where="post",
                             color=FRAMEWORK_COLORS[name], alpha=.32, linewidth=1)
            mean = group.groupby("charged_execution").visited_coverage_500.mean()
            grid_ax.step(mean.index, mean.values, where="post", color=FRAMEWORK_COLORS[name], linewidth=1.8)
        grid_ax.axhline(404 / 500, color="#777777", linestyle=":", linewidth=.7)
        grid_ax.set_title(name, loc="left", fontsize=11)
        grid_ax.set_ylim(0, 1.02)
        grid_ax.grid(alpha=.12)

    def save(fig, name):
        for extension in ("png", "pdf", "svg"):
            fig.savefig(directory / (name + "." + extension), dpi=180)
        plt.close(fig)

    for (denominator, field, title), (fig, ax) in zip(specifications, figures):
        ax.set(xlabel="Charged physical executions, including setup and probes", ylabel="Coverage fraction",
               title=title, ylim=(0, 1.02))
        if denominator == 500:
            ax.axhline(404 / 500, color="#555555", linestyle="--", linewidth=.8)
            ax.text(.98, 404 / 500 + .015, "404 reachable encodings / 500", transform=ax.get_yaxis_transform(),
                    ha="right", fontsize=9, color="#555555")
        ax.legend(ncol=3, fontsize=8, loc="lower right")
        ax.grid(alpha=.15)
        fig.text(.01, .005, "Bands: interquartile range where all runs reached the prefix. Lines past early stops use the available runs.", fontsize=8)
        fig.tight_layout(rect=(0, .025, 1, 1))
        suffix = "_all_interactions" if field == "all_interaction_coverage_500" else ""
        save(fig, f"taxi_coverage_{denominator}" + suffix)
    grid.suptitle("Taxi — framework-by-framework coverage of the identified primary Q policy\n500 encoded states; thin lines are actual runs; derivative policies retain their native tables", fontsize=14)
    grid.supxlabel("Charged physical executions in each native procedure")
    grid.supylabel("Visited primary-policy states / 500")
    grid.tight_layout(rect=(.015, .015, 1, .965))
    save(grid, "taxi_coverage_by_framework")
