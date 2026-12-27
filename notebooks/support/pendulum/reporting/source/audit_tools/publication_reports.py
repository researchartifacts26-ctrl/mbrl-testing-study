"""Publication-support outputs from verified, immutable compact PETS records.

Only deterministic descriptive calculations and explicitly conditional bootstrap
intervals are added. No experiment, lock repair, threshold optimization, missing
value imputation, or new significance-testing strategy is performed.
"""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import html
import io
import itertools
import json
import math
from pathlib import Path
import random
import re
import statistics
import zipfile

from distribution_core import aggregate_summaries, iter_episode_scalars, distribution
from evidence_audit import aggregate_audit
from scientific_core import IDENTITY_FIELDS

VERSION = "pets_publication_reports_v1"
CONDITIONS = ("clean", "sham", "cem_low_elites", "dyn_delta_0p9", "member_lock_0")
COLORS = ("#233b50", "#336b87", "#a05c43", "#5f785c", "#756397", "#9a742d", "#397b7b")
REFERENCE_URLS = {
    "Pendulum reward and horizon": "https://gymnasium.farama.org/environments/classic_control/pendulum/",
    "Exact paired sign-flip support": "https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html",
    "Holm adjustment": "https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html",
    "Bootstrap interpretation": "https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html",
}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def csv_value(value):
    if value is None:
        return ""
    if type(value) is bool:
        return "true" if value else "false"
    if isinstance(value, (dict, list, tuple)):
        value = canonical(value).decode()
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: csv_value(row.get(k)) for k in fields})


def _quantile(values, q):
    values = sorted(values)
    if not values:
        return None
    pos = (len(values) - 1) * q
    left, right = math.floor(pos), math.ceil(pos)
    return values[left] + (pos - left) * (values[right] - values[left])


def descriptive_intervals(runs):
    """Intervals resample whole tester runs, never individual test episodes."""
    groups = defaultdict(list)
    for row in runs:
        if row.get("comparison_candidate") is True:
            profile = hashlib.sha256(canonical({k: row.get(k) for k in IDENTITY_FIELDS})).hexdigest()
            groups[(row["framework"], row["condition"], row.get("execution_variant"), profile)].append(row)
    output = []
    for key, members in sorted(groups.items(), key=lambda kv: repr(kv[0])):
        members = sorted(members, key=lambda r: r["tester_rep"])
        rates = [r["failures"] / r["primary_eligible_episodes"] for r in members]
        complete = (sorted(r["tester_rep"] for r in members) == list(range(1, 11))
                    and all(r.get(k) is not None for r in members for k in IDENTITY_FIELDS))
        seed = int.from_bytes(hashlib.sha256(canonical([VERSION, "run_FR_mean", key])).digest()[:16], "big")
        low = high = None
        if complete:
            rng = random.Random(seed)
            draws = [sum(rates[rng.randrange(len(rates))] for _ in rates) / len(rates) for _ in range(2000)]
            low, high = _quantile(draws, .025), _quantile(draws, .975)
        output.append({"framework": key[0], "condition": key[1], "execution_variant": key[2],
            "profile_id": key[3],
            "tester_runs": len(members), "complete_ten_tester_repetitions": complete,
            "episodes": sum(r["primary_eligible_episodes"] for r in members),
            "failures": sum(r["failures"] for r in members),
            "mean_run_FR": statistics.mean(rates), "median_run_FR": statistics.median(rates),
            "sd_run_FR": statistics.stdev(rates) if len(rates) > 1 else None,
            "min_run_FR": min(rates), "max_run_FR": max(rates),
            "bootstrap_percentile95_low": low, "bootstrap_percentile95_high": high,
            "bootstrap_resamples": 2000 if complete else 0, "bootstrap_seed_hex": format(seed, "032x"),
            "interval_scope": "Exploratory, unadjusted run-level percentile interval conditional on the saved controller; independence assumptions not established by record identity.",
            "direction": "More task failures among generated tests, not greater detector accuracy.",
            "source_store_ids": [r["store_id"] for r in members]})
    return output


def native_aggregate(rows, identities=None):
    identities = identities or {}
    keys = ("framework", "condition", "stage", "execution_variant", "claim", "unit",
            "truth_reason", "false_positive_rate_applicable")
    fields = ("records", "truth_negative", "truth_positive", "truth_unknown", "fp", "tn", "tp", "fn",
              "negative_truth_abstentions", "positive_truth_abstentions", "alarm_unknown")
    groups = {}
    for row in rows:
        labels = {k: row.get(k) for k in keys}
        identity = identities.get(row["store_id"], {})
        complete_identity = all(identity.get(k) is not None for k in IDENTITY_FIELDS)
        labels["profile_id"] = (hashlib.sha256(canonical({k: identity[k] for k in IDENTITY_FIELDS})).hexdigest()
                                if complete_identity else "unbound_store_" + row["store_id"])
        labels["complete_profile_identity_available"] = complete_identity
        key = canonical(labels)
        out = groups.setdefault(key, {**labels, **dict.fromkeys(fields, 0), "store_ids": set()})
        for field in fields:
            out[field] += row.get(field, 0)
        out["store_ids"].add(row["store_id"])
    result = []
    for key in sorted(groups):
        out = groups[key]
        out["store_ids"] = sorted(out["store_ids"])
        out["known_binary_negative_truth_decisions"] = den = out["fp"] + out["tn"]
        out["declared_truth_negative_alarm_fraction"] = (out["fp"] / den if den and out["false_positive_rate_applicable"] is not False else None)
        out["scope"] = "Native claim/unit/variant-specific descriptive counts; abstentions and unknown truth retained; decisions are not independent trained agents."
        result.append(out)
    return result


def statistical_resolution(runs):
    """Audit the previous family design, not a replacement significance test."""
    groups = defaultdict(set)
    candidates = defaultdict(set)
    n_values = defaultdict(set)
    for row in runs:
        if row.get("stage") != "testing":
            continue
        label = (row["framework"], row.get("execution_variant"), row["stage"])
        groups[row["condition"]].add(label)
        if row.get("comparison_candidate") is True:
            candidates[row["condition"]].add(label)
            n_values[(row["condition"], label)].add(row["tester_rep"])
    family_sizes = (
        ("previous_all_inventoried_within_condition_pairs", sum(math.comb(len(v), 2) for v in groups.values())),
        ("candidate_pairs_only_resolution_diagnostic_not_adopted", sum(math.comb(len(v), 2) for v in candidates.values())),
    )
    reps = sorted({len(v) for v in n_values.values()})
    rows = []
    for label, m in family_sizes:
        for n in reps:
            p_min = 2 / (2 ** n)
            rows.append({"family": label, "family_size": m, "paired_tester_repetitions": n,
                "smallest_possible_two_sided_signflip_p_nonzero_contrast": p_min,
                "first_Holm_threshold_alpha_0p05": .05 / m if m else None,
                "best_possible_first_Holm_adjusted_p": min(1., m * p_min) if m else None,
                "any_rejection_possible_at_alpha_0p05": bool(m and p_min <= .05 / m),
                "scope": "Resolution bound, not an observed p-value, power analysis or recommended sample size. Ties and zero differences cannot improve this bound.",
                "design_change_applied": False})
    return rows


def remaining_gaps(audit):
    if "measurement_gaps" in audit.get("tables", {}):
        return [{"id": g["gap_id"], "issue": g["endpoint"] + ": " + g["missing_evidence"],
                 "classification": g["classification"], "required_action": g["action"],
                 "blocks_other_completed_tables": g["blocks_other_completed_tables"],
                 "alternative_reporting": "Use the computed endpoint within its documented scope; do not impute missing evidence or relabel a native outcome.",
                 "new_experiments_automatically_started": False} for g in audit["tables"]["measurement_gaps"]]
    # These are limitations of specific requested claims, not a claim that a paper
    # with honestly scoped descriptive/native results can never be published.
    return [
        {"id": "comparison_scope_and_status", "issue": "Approve each framework's reportable endpoint and settle retained status/lineage disputes.",
         "required_action": "Use framework_endpoint_decisions and status_lineage_audit; preserve scoped native results and recovery variants. Resolve the retained STARLA session-ledger discrepancy using the original authoritative session evidence before upgrading that run.",
         "alternative_reporting": "Keep disputed/subset/mixed-controller units separate and report their exact status rather than count them as whole-run common comparisons.",
         "new_experiments_automatically_started": False},
        {"id": "distinct_fault_detection_matrix", "issue": "APFD is not established by low-return episodes or input-region diversity.",
         "required_action": "Supply/approve a distinct-fault catalogue, ordered test identifiers, an actual test-by-fault detection matrix and treatment of undetected faults; link each detection to its oracle/truth.",
         "alternative_reporting": "Report task-failure yield, return distributions and observed first-failure ordinals; explicitly omit unsupported APFD.",
         "new_experiments_automatically_started": False},
        {"id": "exact_timing", "issue": "Missing timing tails and unvalidated cost boundaries prevent exact TTF/APFD-time/full runtime claims.",
         "required_action": "Recover recorded timing/cost boundaries where they exist. If never recorded, choose an explicitly scoped lower-bound analysis or a separately authorized timing experiment; do not infer lost time.",
         "alternative_reporting": "Use the provided lower bounds and censoring labels, not exact-time rankings.",
         "new_experiments_automatically_started": False},
        {"id": "native_truth_and_projection_limits", "issue": "Native claims use stored claim-specific truth; some detailed test arrays/RNG traces are omitted from the compact projection.",
         "required_action": "Review native truth/abstention definitions, terminal population linkage and required original calibration/GLM records. Validate any stronger matched-execution or detection-accuracy claim against original evidence.",
         "alternative_reporting": "Use terminal native outcomes and selected matched-case descriptive effects only within their supported scope. Null alarms are abstentions, not true negatives.",
         "new_experiments_automatically_started": False},
        {"id": "statistical_claims_and_manuscript", "issue": "Ten fixed-controller tester repetitions do not establish between-trained-agent generality; the earlier all-pair Holm/sign-flip design cannot reject at 0.05 at this resolution.",
         "required_action": "Finalize research-question-specific claims, statistical unit and comparison family with the authors. Label any changed analysis as post hoc. Review tables, native fidelity, and threats to validity before manuscript inclusion.",
         "alternative_reporting": "Use descriptive effects, run variability and explicitly exploratory intervals. Preserve the previous tests without interpreting non-rejection as equivalence.",
         "new_experiments_automatically_started": False},
    ]


def display(value):
    if value is None:
        return "not available"
    if type(value) is float:
        return format(value, ".6g")
    if isinstance(value, (dict, list)):
        return canonical(value).decode()
    return str(value)


def html_table(rows, columns=None, limit=100):
    if not rows:
        return "<p>No rows in this sampling frame.</p>"
    columns = columns or list(rows[0])
    out = "<div class='scroll'><table><thead><tr>" + "".join("<th>" + html.escape(k.replace("_", " ")) + "</th>" for k in columns) + "</tr></thead><tbody>"
    for row in rows[:limit]:
        out += "<tr>" + "".join("<td>" + html.escape(display(row.get(k))) + "</td>" for k in columns) + "</tr>"
    out += "</tbody></table></div>"
    if len(rows) > limit:
        out += f"<p>Showing {limit:,} of {len(rows):,} rows. The CSV and analysis JSON contain every row.</p>"
    return out


def svg_start(width, height, title, description):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">'
            + '<title>' + html.escape(title) + '</title><desc>' + html.escape(description) + '</desc>'
            + '<rect width="100%" height="100%" fill="white"/><g font-family="Arial, sans-serif" fill="#233b50">'
            + f'<text x="28" y="32" font-size="20" font-weight="bold">{html.escape(title)}</text>')


def _svg_text(x, y, text, size=12, **attrs):
    attr = " ".join(f'{k.replace("_", "-")}="{html.escape(str(v), quote=True)}"' for k, v in attrs.items())
    return f'<text x="{x:g}" y="{y:g}" font-size="{size}" {attr}>{html.escape(str(text))}</text>'


def fr_figure(rows):
    rows = [r for r in rows if r["complete_ten_tester_repetitions"]]
    methods = sorted({r["framework"] for r in rows})
    lookup = {(r["framework"], r["condition"]): r for r in rows}
    if len(lookup) != len(rows):
        raise ValueError("Multiple complete profiles require separate FR figures; no silent pooling")
    width, height = 1040, 165 + 45 * len(methods)
    svg = svg_start(width, height, "Task-failure rate by framework and condition", "Mean of saved eligible tester-run failure rates; percentages, not detector accuracy.")
    svg += _svg_text(28, 58, "Mean across 10 tester repetitions; conditional on the saved controller. Higher means more failed generated tests.")
    for j, condition in enumerate(CONDITIONS):
        svg += _svg_text(294 + j * 151, 91, condition, 11, text_anchor="middle")
    data = []
    for i, method in enumerate(methods):
        y = 104 + 45 * i
        svg += _svg_text(28, y + 24, method, 13)
        for j, condition in enumerate(CONDITIONS):
            x = 222 + 151 * j
            row = lookup.get((method, condition))
            if row is None:
                svg += _svg_text(x + 70, y + 23, "n.a.", text_anchor="middle")
                continue
            value = row["mean_run_FR"]
            r, g, b = (round(245 - value * 193), round(249 - value * 142), round(251 - value * 115))
            svg += f'<rect x="{x}" y="{y}" width="140" height="36" rx="3" fill="rgb({r},{g},{b})"/>'
            svg += _svg_text(x + 70, y + 24, f"{100 * value:.2f}%", 14, text_anchor="middle", fill="white" if value > .65 else "#233b50")
            data.append({"framework": method, "condition": condition, "mean_run_failure_rate_percent": value * 100,
                         "tester_runs": row["tester_runs"], "episodes": row["episodes"]})
    svg += _svg_text(28, height - 22, "Source: run_failure_rate_intervals.csv. Alphabetical framework order; no best-to-worst ranking.", 11)
    return svg + "</g></svg>", data


def cem_figure(rows):
    rows = sorted([r for r in rows if r["condition"] == "cem_low_elites"
                   and r["cohort"] == "whole_evaluation_comparison_candidate"
                   and r["finite_returns"]], key=lambda r: (r["framework"], str(r.get("profile_id"))))
    if not rows:
        return None, []
    if len({r["framework"] for r in rows}) != len(rows):
        raise ValueError("Multiple CEM profiles require separate labeled figures; no ambiguous framework rows")
    lo = 100 * math.floor(min(r["minimum"] for r in rows) / 100)
    hi = max(0, 100 * math.ceil(max(r["maximum"] for r in rows) / 100))
    width, height = 1120, 190 + len(rows) * 49
    x0, span = 175, 820
    x = lambda value: x0 + span * (value - lo) / (hi - lo)
    title = "CEM reverse-elite condition: return distributions"
    svg = svg_start(width, height, title, "Saved 200-step task returns. Thin line is min to max; thick line is 5th to95th percentile; box is interquartile range; dot is median. The original failure cutoff is -300.")
    svg += _svg_text(28, 59, "Exact empirical summaries of eligible saved episode returns; more negative means worse task performance.")
    svg += _svg_text(28, 81, "Thin: min–max. Thick: 5th–95th percentile. Box: 25th–75th percentile. Dot: median. No confidence intervals.", 11)
    bottom = height - 65
    threshold_x = x(-300)
    svg += f'<line x1="{threshold_x:.3f}" x2="{threshold_x:.3f}" y1="100" y2="{bottom}" stroke="#a05c43" stroke-width="2" stroke-dasharray="6 4"/>'
    svg += _svg_text(threshold_x, 97, "Failure cutoff −300", 11, text_anchor="middle", fill="#a05c43")
    for i, row in enumerate(rows):
        y = 125 + 49 * i
        color = COLORS[i % len(COLORS)]
        svg += _svg_text(28, y + 4, row["framework"], 12)
        svg += f'<line x1="{x(row["minimum"]):.3f}" x2="{x(row["maximum"]):.3f}" y1="{y}" y2="{y}" stroke="{color}" stroke-width="1.5"/>'
        svg += f'<line x1="{x(row["q05"]):.3f}" x2="{x(row["q95"]):.3f}" y1="{y}" y2="{y}" stroke="{color}" stroke-width="5"/>'
        svg += f'<rect x="{x(row["q25"]):.3f}" y="{y - 10}" width="{max(.6, x(row["q75"])-x(row["q25"])):.3f}" height="20" fill="{color}" fill-opacity=".24" stroke="{color}"/>'
        svg += f'<circle cx="{x(row["median"]):.3f}" cy="{y}" r="4" fill="{color}"/>'
        svg += _svg_text(1085, y + 4, f'n={row["finite_returns"]:,}', 11, text_anchor="end")
    svg += f'<line x1="{x0}" x2="{x0 + span}" y1="{bottom}" y2="{bottom}" stroke="#9daeb8"/>'
    for tick in range(int(lo), int(hi) + 1, 250):
        svg += _svg_text(x(tick), bottom + 23, tick, 11, text_anchor="middle")
    svg += _svg_text(x0 + span / 2, bottom + 47, "Total base task return over 200 steps", 12, text_anchor="middle")
    return svg + "</g></svg>", rows


def threshold_figure(rows):
    configured = (-400., -350., -300., -250.)
    rows = [r for r in rows if r["cohort"] == "whole_evaluation_comparison_candidate"
            and r["threshold"] in configured and r["incomplete_return_denominator_runs"] == 0
            and r["complete_runs"] == 10]
    methods = sorted({r["framework"] for r in rows})
    if not methods:
        return None, []
    if len({(r["framework"], r["condition"], r["threshold"]) for r in rows}) != len(rows):
        raise ValueError("Multiple complete profiles require separate sensitivity figures")
    width, height = 1170, 780
    svg = svg_start(width, height, "Threshold sensitivity on the same saved cases", "Mean of run-level reclassified failure rates at the four configured thresholds; primary remains -300; tests were not regenerated.")
    svg += _svg_text(28, 58, "Same episodes at every cutoff; the original primary oracle stays at −300. This does not rerun adaptive test generation.")
    data = []
    for i, condition in enumerate(CONDITIONS):
        left = 78 + (i % 3) * 378
        top = 112 + (i // 3) * 292
        spanx, spany = 272, 188
        x = lambda value: left + spanx * (value + 400) / 150
        y = lambda value: top + spany * (1 - value)
        svg += _svg_text(left + spanx / 2, top - 19, condition, 14, text_anchor="middle")
        for rate in (0, .25, .5, .75, 1):
            yy = y(rate)
            svg += f'<line x1="{left}" x2="{left + spanx}" y1="{yy}" y2="{yy}" stroke="#e1e6eb"/>'
            svg += _svg_text(left - 10, yy + 4, f"{100 * rate:.0f}%", 10, text_anchor="end")
        svg += f'<line x1="{x(-300)}" x2="{x(-300)}" y1="{top}" y2="{top + spany}" stroke="#b6bdc2" stroke-dasharray="4 4"/>'
        for threshold in configured:
            svg += _svg_text(x(threshold), top + spany + 22, f"{threshold:.0f}", 10, text_anchor="middle")
        for j, method in enumerate(methods):
            selected = sorted([r for r in rows if r["condition"] == condition and r["framework"] == method], key=lambda r: r["threshold"])
            if len(selected) != 4:
                continue
            points = " ".join(f'{x(r["threshold"]):.3f},{y(r["mean_run_failure_rate"]):.3f}' for r in selected)
            svg += f'<polyline points="{points}" fill="none" stroke="{COLORS[j % len(COLORS)]}" stroke-width="2"/>'
            for r in selected:
                svg += f'<circle cx="{x(r["threshold"]):.3f}" cy="{y(r["mean_run_failure_rate"]):.3f}" r="3" fill="{COLORS[j % len(COLORS)]}"/>'
            data.extend(selected)
        if condition == "cem_low_elites":
            selected = [r for r in rows if r["condition"] == condition]
            if selected and all(r["mean_run_failure_rate"] == 1 for r in selected):
                svg += _svg_text(left + 5, top + 38, "All seven curves overlap at 100%.", 11)
    for j, method in enumerate(methods):
        xx = 36 + (j % 4) * 280
        yy = 708 + (j // 4) * 24
        svg += f'<line x1="{xx}" x2="{xx + 24}" y1="{yy}" y2="{yy}" stroke="{COLORS[j % len(COLORS)]}" stroke-width="3"/>'
        svg += _svg_text(xx + 32, yy + 4, method, 12)
    svg += _svg_text(28, 769, "Percent = unweighted mean across tester-run failure fractions. Diagnostic −1000/−500 results are in the CSV tables only.", 11)
    return svg + "</g></svg>", data


def selected_matched_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        if row.get("paired_complete_numeric_outcome_eligible") is True:
            groups[(row["condition"], row.get("execution_variant"), row.get("profile_id"))].append(row)
    output = []
    for (condition, variant, profile), cases in sorted(groups.items(), key=lambda kv: repr(kv[0])):
        counts = Counter((r["fault_failure"], r["clean_failure"]) for r in cases)
        differences = [r["return_difference_fault_minus_clean"] for r in cases]
        output.append({"condition": condition, "execution_variant": variant, "profile_id": profile,
            "frameworks_present": sorted({r["framework"] for r in cases}),
            "parent_store_count": len({r.get("parent_store_id") for r in cases if r.get("parent_store_id") is not None}),
            "counterfactual_store_count": len({r.get("store_id") for r in cases if r.get("store_id") is not None}),
            "selected_complete_matched_cases": len(cases), "fault_failed_clean_passed": counts[(True, False)],
            "both_failed": counts[(True, True)], "fault_passed_clean_failed": counts[(False, True)],
            "both_passed": counts[(False, False)],
            **{"return_difference_" + k: v for k, v in distribution(differences).items()},
            "full_rng_trace_matching_verified": False,
            "scope": "Pooled selected validation-case descriptive outcomes across the named frameworks; not a population sensitivity/FPR estimate or independently verified causal attribution."})
    return output


def lineage_scalar_rows(summaries, run_metrics):
    """Preserve record values and add separately named store-level provenance."""
    decisions = {row["store_id"]: row for row in run_metrics}
    for summary in summaries:
        st = summary["store"]
        job = st.get("job") or {}
        decision = decisions.get(st["store_id"], {})
        lineage = {"store_id": st["store_id"], "store_source": st.get("source"),
            "store_kind": st.get("kind"), "parent_store_id": st.get("parent_store_id"),
            "store_stage": job.get("stage"), "store_execution_variant": st.get("execution_variant"),
            "store_declared_status": st.get("declared_status"),
            "store_comparison_candidate_after_cross_store_checks": decision.get("comparison_candidate", False),
            "store_hold_reasons_after_cross_store_checks": decision.get("hold_reasons", []),
            "store_identity": summary["identity"], "store_index_sha256": st.get("index_sha256")}
        for row in iter_episode_scalars(summary):
            if set(lineage).intersection(row):
                raise ValueError("Scalar provenance fields conflict with recorded values")
            yield {**lineage, **row}


PROTOCOL = """PETS–Pendulum publication-support analysis v1

SCOPE AND PRESERVATION
This is a reproducible, record-derived analysis of the pinned compact snapshot:
995 stores, 3,234 compact partitions, 576,277 records. It does not rerun any
experiment, retrain a policy/tester, repair evidence, change the original oracle,
release the collector lock, or overwrite previous comparison outputs. Available
analyses can finish while some publication claims remain unsupported.

FAILURE AND CEM CONDITION
The original task oracle is a finite full 200-step BASE task return <= -300,
including equality; a process error/incomplete episode is not an eligible task
failure. Lower return means larger accumulated control cost. Standard Pendulum
reward penalizes angle error, angular velocity and torque. Its normal 200-step
truncation alone is not a failure. The source-linked cem_low_elites configuration
selects LOWEST predicted-return action sequences as CEM elites; it does not
mean fewer elites. The elite fraction is unchanged. Report this as reverse-elite
selection, preserving the historical configuration ID. Low_return describes an
observed endpoint, not a causal failure mode or an independent fault identity.
Return summaries alone cannot diagnose every trajectory's physical behavior.

SAMPLING AND THRESHOLD SENSITIVITY
Whole-run common comparisons require the original core's eligibility and
identity gates. Scope-specific data are not silently promoted to that set.
Every result states its cohort, denominator and variant. Pooled episode
quantiles describe the sampled tests, not independent repetitions or the
environment's natural state distribution. The original primary threshold is
-300; the configured sensitivity grid is -400,-350,-300,-250. Diagnostic -1000
and -500 cutoffs are separately labelled. Reclassification uses the SAME saved
episodes: it is NOT a rerun of an adaptive tester under a different oracle.
No threshold is selected to remove saturation or manufacture significance.
Quantiles use linear interpolation at (n-1)*q. Histograms expose actual bin
counts. Return data, not binned approximations, determine the quantiles.

RUN VARIABILITY AND STATISTICS
Mean task-failure rates are unweighted means of the actual run-level rates;
the actual denominators (including 499 instead of 500 where recorded) remain
visible. Descriptive confidence intervals resample the 10 whole tester runs
with replacement 2,000 times and use the 2.5/97.5 percentiles; the deterministic
SHA256-derived Python Random seed is reported. These are unadjusted exploratory
fixed-controller intervals, not confidence in new independently trained agents.
Constant outcomes can give degenerate intervals. No new significance test or
Friedman/Nemenyi design is selected here. Previously produced comparison files
are untouched. With n=10 signs the minimum two-sided exact sign-flip p is 2/1024.
A 342-member Holm family cannot reject at alpha=.05; even a 105-member family
cannot. This is a resolution limitation, not evidence of equivalence, and is not
fixed by dropping held comparisons after looking at results. Any different
statistical family/estimand must be justified against the research question and
identified as post hoc where applicable.

NATIVE POPULATIONS, FALSE ALARMS, AND MATCHED CASES
Native truth/alarm pairs are stratified by framework, claim, unit, condition and
variant. Unknown alarms remain abstentions; unknown truth remains unknown.
Task failures of clean/sham controllers are NOT detector false positives.
Population terminal verdicts are distinct from per-block pending markers;
linked/imported records are not extra independent trainings. An empty set of
eligible nontrivial killable mutants is an informative terminal native outcome,
not automatically a request for another experiment. Missing projected arrays
remain missing even where their original hashes are retained.
Selected counterfactual cases report actual paired return/failure observations
and stored identity/matching markers. They are selected validation cases, not a
random population or a sensitivity/FPR denominator. Matching input/request IDs
does not prove full RNG/trace equivalence. Original matched-execution evidence
is needed for stronger causal claims.

TIME, FIRST FAILURE, APFD
The first-failure ordinal is a position in the eligible recorded test sequence,
not time and not APFD. No-failure sequences retain a null ordinal plus explicit
right-censoring/observation status; incomplete scopes do not become completed
runs. Active-time fields are lower bounds where tails are missing. Cumulative
clocks, episode-wall sums and component costs are not added into total runtime.
Exact TTF, APFD-time/APFDc and full-runtime rankings require validated clock/cost
boundaries. APFD also needs a distinct-fault catalogue and ordered test-by-fault
detection matrix. Repeated low-return episodes and angle/velocity bins are not
substitutes for distinct faults. Missing measurements cannot be reconstructed
by choosing a convenient formula.

OUTPUTS AND MISSING VALUES
ANALYSIS.json is canonical. CSV tables are typed-value analytical exports (null
appears as an empty cell; not zero). CSV formula-looking strings are escaped,
whereas JSON preserves the original string. episode_scalar_evidence.csv.gz is
a losslessly compressed export of the retained projected scalar fields, not a
replacement for omitted trajectories or original evidence. Figures are SVGs
with companion CSV data; all values are computed, not illustrations. A manifest
binds file hashes. The derived output is saved in a separate folder, with
per-store checksum-verified resumability. Readback is mounted-filesystem
verification, not independent cloud-server durability attestation.
"""


def generate_reports(summaries, output_directory, emit=None):
    root = Path(output_directory).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError("Report spool must be empty; no output overwrite")
    summaries = list(summaries)
    if emit:
        emit("Computing complete publication-support distributions and audits", stores=len(summaries))
    analysis = aggregate_summaries(summaries)
    audit = aggregate_audit(summaries)
    tables = analysis["tables"]
    for name, rows in audit["tables"].items():
        if name in tables:
            raise ValueError("Conflicting analysis table: " + name)
        tables[name] = rows
    tables["run_failure_rate_intervals"] = descriptive_intervals(tables["run_metrics"])
    tables["native_claim_condition_summary"] = native_aggregate(tables["native_claim_summary"],
        {s["store"]["store_id"]: s["identity"] for s in summaries})
    tables["statistical_resolution"] = statistical_resolution(tables["run_metrics"])
    tables["selected_matched_case_summary"] = selected_matched_summary(tables["matched_case_return_effects"])
    gaps = remaining_gaps(audit)
    tables["remaining_publication_gaps"] = gaps
    analysis["version_reports"] = VERSION
    analysis["evidence_audit_summary"] = audit.get("summary", {})
    analysis["source_definition_evidence"] = audit.get("source_definition_evidence", {})
    analysis["method_references"] = REFERENCE_URLS
    analysis["summary"].update(
        remaining_publication_gaps=gaps, available_publication_analyses_computed=True,
        all_required_publication_analyses_completed=False, publication_ready=False,
        scientific_validity_finalized=False, exact_TTF_computed=False, APFD_computed=False,
        APFD_time_computed=False, new_experiments_started=False, original_threshold_changed=False,
        new_significance_tests_performed=False, full_rng_trace_matching_verified=False)
    files = []

    def save(name, raw):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(raw)
        files.append(path)
        if emit:
            emit("Writing publication-support artifact", file=name, bytes=len(raw))
        return path

    (root / "tables").mkdir()
    for name, rows in sorted(tables.items()):
        if not re.fullmatch(r"[a-zA-Z0-9_]+", name):
            raise ValueError("Unsafe analytical table name")
        path = root / "tables" / (name + ".csv")
        write_csv(path, rows)
        files.append(path)
        if emit:
            emit("Writing complete analytical table", table=name, rows=len(rows))

    scalar_path = root / "tables" / "episode_scalar_evidence.csv.gz"
    rows = lineage_scalar_rows(summaries, tables["run_metrics"])
    first = next(rows, None)
    scalar_count = 0
    with scalar_path.open("xb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", compresslevel=6, mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as text:
                if first is not None:
                    fields = list(first)
                    writer = csv.DictWriter(text, fields, lineterminator="\n", extrasaction="raise")
                    writer.writeheader()
                    for row in itertools.chain((first,), rows):
                        writer.writerow({key: csv_value(row.get(key)) for key in fields})
                        scalar_count += 1
                        if emit and scalar_count % 5000 == 0:
                            emit("Exporting losslessly retained episode scalar evidence", episodes=scalar_count)
    files.append(scalar_path)
    expected_episodes = analysis["summary"].get("record_type_counts", {}).get("episode")
    if scalar_count != expected_episodes:
        raise ValueError("Scalar export does not reconcile with episode records")
    analysis["summary"]["episode_scalar_rows_exported"] = scalar_count

    figures = []
    for name, title, unit, plot, rows in (
        ("task_failure_rates", "Mean run-level task-failure rate", "percent of generated eligible tests", fr_figure, tables["run_failure_rate_intervals"]),
        ("cem_return_distributions", "CEM reverse-elite return distributions", "200-step base task return", cem_figure, tables["return_distribution_groups"]),
        ("threshold_sensitivity", "Fixed-saved-case oracle sensitivity", "mean run-level failure percent", threshold_figure, tables["threshold_sensitivity_groups"]),
    ):
        svg, figure_data = plot(rows)
        if svg is None:
            continue
        save("figures/" + name + ".svg", svg.encode())
        path = root / "figures" / (name + "_data.csv")
        write_csv(path, figure_data)
        files.append(path)
        figures.append({"file": "figures/" + name + ".svg", "data": "figures/" + name + "_data.csv", "title": title, "unit": unit})

    analysis["figures"] = figures
    save("ANALYSIS.json", canonical(analysis) + b"\n")
    save("PROTOCOL_AND_LIMITATIONS.txt", (PROTOCOL + "\nPRIMARY REFERENCES\n" + "\n".join(k + ": " + v for k, v in REFERENCE_URLS.items()) + "\n").encode())
    checklist = "# PETS–Pendulum publication checklist\n\nAvailable saved-record analyses have been computed. The following items are decisions or missing evidence, not unfinished background calculations. No original files were changed.\n\n"
    for gap in gaps:
        checklist += f"## {gap['id'].replace('_', ' ')}\n\n{gap['issue']}\n\nAction: {gap['required_action']}\n\nSupported reporting alternative: {gap['alternative_reporting']}\n\n"
    save("PUBLICATION_CHECKLIST.md", checklist.encode())

    body = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PETS–Pendulum publication-support results</title><style>
body{font:15px/1.5 system-ui,sans-serif;color:#233b50;background:#f7f9fb;max-width:1200px;margin:32px auto;padding:0 24px}h1,h2{color:#233b50}h1{margin-bottom:6px}h2{margin-top:34px}p{max-width:100ch}.notice{padding:15px 20px;border-left:4px solid #a05c43;background:#fff2e6}.scroll{overflow:auto;background:#fff;border:1px solid #dce5ea}table{border-collapse:collapse;width:100%;font-size:12px}th,td{padding:8px 10px;border-bottom:1px solid #e2e8ed;text-align:left;vertical-align:top}th{background:#e7eef4}td{overflow-wrap:anywhere}a{color:#27688c}img{width:100%;height:auto;background:white;border:1px solid #e2e8ed}details{margin:16px 0}li{margin:7px 0}code{font-size:12px}summary{cursor:pointer;font-weight:600}@media print{body{background:white;max-width:none}.scroll{overflow:visible}details{display:block}table{font-size:9px}}
</style><h1>PETS–Pendulum publication-support results</h1>
<p>Saved fixed-controller experiments. Descriptive outcomes, oracle sensitivity, native evidence and reporting limits.</p>
<div class="notice">The available analyses are complete. Publication claims still require the specific evidence and decisions listed below. Missing or inapplicable quantities are never replaced with zero.</div>
"""
    overview = [{"measure": key, "value": analysis["summary"].get(key)} for key in ("stores_summarized", "unit_stores", "counterfactual_stores", "records_summarized", "common_comparison_candidate_runs", "episode_scalar_rows_exported")]
    body += "<h2>Verified analysis coverage</h2>" + html_table(overview)
    body += "<h2>Why the CEM failure rate saturates</h2><p>The source-linked fault selects the lowest predicted-return elites, keeping the elite fraction unchanged. The tables below distinguish full-horizon low-return failures from process errors and normal truncation. The distribution retains severity information lost by a binary failure rate. Do not move the primary threshold merely to separate frameworks.</p>"
    if any(f["file"] == "figures/cem_return_distributions.svg" for f in figures):
        body += "<img src='figures/cem_return_distributions.svg' alt='CEM return quantiles and original failure cutoff'>"
    if any(f["file"] == "figures/threshold_sensitivity.svg" for f in figures):
        body += "<h2>Original configured threshold sensitivity</h2><img src='figures/threshold_sensitivity.svg' alt='Reclassified failure rate on fixed saved cases at four original configured cutoffs'>"
    body += "<h2>Common task-failure rates</h2><p>These rates measure failures found in each framework's generated tests, not native detector accuracy. Cases generated separately under clean and faulty conditions are not matched causal contrasts.</p><img src='figures/task_failure_rates.svg' alt='Task-failure rates across seven frameworks and five conditions'>"
    body += html_table(tables["run_failure_rate_intervals"], ["framework", "condition", "tester_runs", "episodes", "mean_run_FR", "min_run_FR", "max_run_FR", "bootstrap_percentile95_low", "bootstrap_percentile95_high"])
    section_notes = {
        "return_distribution_groups": "Exact empirical return summaries. Higher/less negative is better task performance. Pooled episodes are descriptive, not independent tester repetitions.",
        "condition_pooled_return_distributions": "Condition-level pooled distributions over eligible candidate frameworks, retaining profile and variant. These summaries describe the collected tests, not a natural-state population.",
        "threshold_sensitivity_groups": "Fixed-saved-case reclassification only. Keep -300 as the primary endpoint; changing an adaptive tester's oracle could change its generated cases.",
        "failure_taxonomy": "Labels can overlap. Normal horizon truncation is not itself task failure. Endpoint labels are not distinct causal faults.",
        "oracle_consistency": "Checks stored failure labels against the original complete-episode return rule. An excluded/error record is not silently recoded as a failure.",
        "framework_endpoint_decisions": "All inventoried frameworks remain visible. Different native endpoints and scoped samples are not a common ranking.",
        "native_population_outcomes": "Terminal population outcomes are kept separate from linked pending per-block markers and imported recovery records.",
        "native_mutant_calibration": "Stored configuration-level calibration numbers; not imputed scores or newly trained mutants.",
        "native_operator_eligibility": "Saved operator eligibility statements and their source-event provenance.",
        "native_claim_condition_summary": "Only known binary native truth/alarm pairs form the negative-alarm fraction; abstentions stay separate. Clean-controller task failures are not false positives.",
        "matched_case_return_effects": "Selected matched-validation cases only; not population sensitivity/FPR or additional independent repetitions. Full RNG/trace equality is not inferred from IDs.",
        "selected_matched_case_summary": "Aggregated selected matched-validation outcomes and fault-minus-clean return differences. These are descriptive selected-case results, not population causal estimates.",
        "activation_audit": "Internal component-read/change evidence does not alone establish a behavioral fault effect.",
        "first_failure_audit": "First observed eligible-test position and lower-bound time are distinct. No observed failure retains explicit censoring/status.",
        "statistical_resolution": "This audits the previous family design without changing it. No new significance tests are selected. Non-rejection here is not equivalence.",
        "publication_readiness": "Completed calculations and outstanding evidence/author decisions are distinguished explicitly.",
        "status_lineage_audit": "Original statuses and imported recovery lineages are preserved, not automatically converted into extra complete trials.",
        "measurement_gaps": "The precise unavailable measurement is named; no new experiment is launched by this notebook.",
    }
    for name, note in section_notes.items():
        if name not in tables:
            continue
        body += "<h2>" + html.escape(name.replace("_", " ").capitalize()) + "</h2><p>" + html.escape(note) + "</p>"
        body += "<p><a href='tables/" + name + ".csv'>Download all rows as CSV</a></p>"
        rows = tables[name]
        # Wide provenance columns remain in the downloadable source table.
        cols = [k for k in (list(rows[0]) if rows else []) if not k.endswith(("store_ids", "episode_ids"))]
        body += html_table(rows, cols, limit=80)
    body += "<h2>What still requires action</h2>" + html_table(gaps, ["id", "issue", "required_action", "alternative_reporting"])
    body += "<h2>Complete output inventory</h2><ul>"
    for path in sorted(files):
        name = path.relative_to(root).as_posix()
        body += "<li><a href='" + html.escape(name, quote=True) + "'>" + html.escape(name) + "</a></li>"
    body += "</ul><p>Original experimental records and previous comparison files are unchanged. Canonical JSON retains typed nulls and exact unrounded values.</p></html>"
    save("PUBLICATION_REVIEW.html", body.encode())
    manifest = {"version": VERSION, "publication_finalized": False,
        "files": [{"relative_path": p.relative_to(root).as_posix(), "bytes": p.stat().st_size,
                   "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(files)]}
    save("REPORT_MANIFEST.json", canonical(manifest) + b"\n")
    archive_path = root / "PUBLICATION_COMPLETION_RETURN.zip"
    with zipfile.ZipFile(archive_path, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(files):
            item = zipfile.ZipInfo(path.relative_to(root).as_posix(), date_time=(2026, 12, 4, 0, 0, 0))
            item.compress_type = zipfile.ZIP_STORED if path.suffix == ".gz" else zipfile.ZIP_DEFLATED
            item.external_attr = 0o600 << 16
            archive.writestr(item, path.read_bytes())
    files.append(archive_path)
    if emit:
        emit("Publication-support report package complete", files=len(files), episode_scalars=scalar_count)
    return {"files": [{"path": str(p)} for p in files], "summary": analysis["summary"]}
