"""Report only the targeted saved-artifact matched-failure verification.

This module never reads experimental evidence, runs an agent, or verifies a
counterfactual by itself. It summarizes caller-verified case dispositions against
the immutable per-run inventory. Missing cases stay unresolved; their outcomes
are never imputed. All computation uses the Python standard library.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile


FRAMEWORKS = ("QD-Testing", "MDPFuzz", "GMBT", "CureFuzz")
CONDITIONS = (
    "dynamics_action_swap", "reward_sign", "planner_discount_zero", "value_sign"
)
CONDITION_LABELS = {
    "dynamics_action_swap": "Dynamics swap",
    "reward_sign": "Reward sign",
    "planner_discount_zero": "Zero discount",
    "value_sign": "Value sign (generic)",
}
VERIFIED_NEW = "verified_induced_failure"
VERIFIED_INHERITED = "verified_inherited_failure"
PHYSICAL_FAILURE_TYPES = (
    "cart_left_boundary", "cart_right_boundary", "pole_fall_left", "pole_fall_right"
)
RUN_FIELDS = ("framework", "controller", "condition", "tester_rep")
DEFAULT_CONFIG = {
    "planned_repetitions_per_group": 10,
    "bootstrap_draws": 10000,
    "bootstrap_seed": 20261221,
    "reporting_id": "Cartpole_Muzero",
    "campaign_id": "muzero_cartpole_neural_reuse_v3",
    "audit_blocked": False,
}


def _integer(value, name, minimum=0):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, not a boolean")
    if isinstance(value, int):
        result = value
    elif isinstance(value, str):
        text = value.strip()
        if not text or not text.lstrip("+").isdigit():
            raise ValueError(f"{name} is not a nonnegative integer: {value!r}")
        result = int(text)
    else:
        raise ValueError(f"{name} is not an integer: {value!r}")
    if result < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return result


def _boolean(value, name):
    if type(value) is bool:
        return value
    if isinstance(value, str) and value.lower() in {"true", "false"}:
        return value.lower() == "true"
    raise ValueError(f"{name} must be true or false")


def _run_key(row):
    try:
        framework = row["framework"]
        controller = row["controller"]
        condition = row["condition"]
        repetition = _integer(row["tester_rep"], "tester_rep", 1)
    except KeyError as exc:
        raise ValueError(f"Missing run field: {exc.args[0]}") from exc
    if framework not in FRAMEWORKS:
        raise ValueError(f"Framework outside the declared common cohort: {framework!r}")
    if controller != "declared_mcts25":
        raise ValueError("This targeted report is restricted to declared_mcts25")
    if condition not in CONDITIONS:
        raise ValueError(f"Not an evaluated injected condition: {condition!r}")
    return framework, controller, condition, repetition


def _run_order(key):
    return FRAMEWORKS.index(key[0]), key[1], CONDITIONS.index(key[2]), key[3]


def _group_order(key):
    return FRAMEWORKS.index(key[0]), key[1], CONDITIONS.index(key[2])


def _quantile(sorted_values, probability):
    position = (len(sorted_values) - 1) * probability
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return sorted_values[low]
    return sorted_values[low] + (position - low) * (
        sorted_values[high] - sorted_values[low]
    )


def bootstrap_run_mean(values, group_key, draws=10000, seed=20261221):
    """Return a deterministic percentile CI for a mean of complete run rates.

    The caller must first establish that no planned run is omitted because its
    cases remain unresolved. A constant sample is not assigned a degenerate CI.
    """
    values = list(values)
    if not values or any(
        isinstance(x, bool) or not isinstance(x, (int, float))
        or not math.isfinite(x) or not 0 <= x <= 100 for x in values
    ):
        raise ValueError("Bootstrap requires finite percentage-valued run rates")
    draws = _integer(draws, "bootstrap_draws", 100)
    seed = _integer(seed, "bootstrap_seed")
    if len(values) < 2:
        return None, None, "insufficient_repetitions"
    if len(set(values)) == 1:
        return None, None, "constant_observed_run_rates"
    seed_bytes = json.dumps(
        [seed, list(group_key)], ensure_ascii=True, separators=(",", ":")
    ).encode("utf-8")
    group_seed = int.from_bytes(hashlib.sha256(seed_bytes).digest()[:16], "big")
    rng = random.Random(group_seed)
    n = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(n)) / n for _ in range(draws))
    return _quantile(means, 0.025), _quantile(means, 0.975), "run_percentile_bootstrap"


def _atomic_bytes(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=path.name + ".", suffix=".partial", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _csv_bytes(rows):
    if not rows:
        raise ValueError("A report table must not be silently empty")
    fields = list(rows[0])
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({
            key: json.dumps(value, sort_keys=True, separators=(",", ":"))
            if isinstance(value, (dict, list)) else value
            for key, value in row.items()
        })
    return stream.getvalue().encode("utf-8")


def _pct(value):
    return "Unavailable" if value is None else f"{value:.2f}"


def _ci(row):
    if row["ci95_low_pct"] is None:
        return "Unavailable"
    return f"[{row['ci95_low_pct']:.2f}, {row['ci95_high_pct']:.2f}]"


def _display_rows(summary_rows):
    for row in summary_rows:
        yield [
            row["framework"], CONDITION_LABELS[row["condition"]],
            f"{row['resolved_eligible_repetitions']}/{row['planned_repetitions']}",
            str(row["eligible_injected_tests"]), str(row["observed_injected_failures"]),
            str(row["verified_matched_executions"]), str(row["verified_inherited_failures"]),
            str(row["verified_new_failures"]), str(row["unresolved_or_unavailable_matches"]),
            _pct(row["mean_new_failure_percentage"]), _ci(row),
        ]


def _new_type_tables(per_run, label_evidence, planned, draws, seed, blocked):
    """Additional multi-label analysis of verified NEW matched failures only.

    No clean-label distribution or input overlap is recalculated. An incomplete
    label payload is missing evidence, never an invented absence of a type.
    """
    type_runs = []
    for run in per_run:
        key = tuple(run[field] for field in RUN_FIELDS)
        evidence = label_evidence[key]
        labels_available = evidence["unavailable"] == 0
        candidates_resolved = run["unresolved_or_unavailable_matches"] == 0
        n = run["eligible_injected_tests"]
        complete = not blocked and labels_available and candidates_resolved and n > 0
        for label in PHYSICAL_FAILURE_TYPES:
            count = evidence["counts"][label]
            type_runs.append({
                **{field: run[field] for field in RUN_FIELDS},
                "failure_type": label, "mbrl_specific": run["mbrl_specific"],
                "audit_blocked": blocked,
                "eligible_injected_tests": n,
                "observed_injected_failures": run["observed_injected_failures"],
                "verified_new_failures_all_types": run["verified_new_failures"],
                "verified_new_failures_with_label_evidence": evidence["available"],
                "verified_new_failures_missing_or_invalid_label_evidence": evidence["unavailable"],
                "known_labelled_new_failures_with_this_type": count,
                "verified_new_failures_with_this_type": count if labels_available else None,
                "unresolved_or_unavailable_matches": run["unresolved_or_unavailable_matches"],
                "new_failure_type_percentage": 100.0 * count / n if complete else None,
                "label_audit_status": (
                    "blocked_pending_integrity_review" if blocked else
                    "unavailable_missing_or_invalid_verified_new_labels" if not labels_available else
                    "partial_candidate_verification" if not candidates_resolved else
                    "unavailable_no_eligible_tests" if n == 0 else
                    "complete_labelled_new_failure_audit"
                ),
                "count_scope": (
                    "descriptive_disposition_counts_pending_integrity_review" if blocked else
                    "partial_labelled_verified_new_counts" if not labels_available else run["count_scope"]
                ),
                "type_unit": "multilabel_physical_outcome_among_verified_new_matched_failures",
            })
    groups = collections.defaultdict(list)
    for row in type_runs:
        key = tuple(row[field] for field in RUN_FIELDS[:3]) + (row["failure_type"],)
        groups[key].append(row)
    summaries = []
    sum_fields = (
        "eligible_injected_tests", "observed_injected_failures",
        "verified_new_failures_all_types", "verified_new_failures_with_label_evidence",
        "verified_new_failures_missing_or_invalid_label_evidence",
        "known_labelled_new_failures_with_this_type", "unresolved_or_unavailable_matches",
    )
    for key in sorted(groups, key=lambda key: _group_order(key[:3])
                      + (PHYSICAL_FAILURE_TYPES.index(key[3]),)):
        group = groups[key]
        resolved_labelled = sum(
            row["unresolved_or_unavailable_matches"] == 0
            and row["verified_new_failures_missing_or_invalid_label_evidence"] == 0
            and row["eligible_injected_tests"] > 0 for row in group
        )
        missing_labels = sum(row["verified_new_failures_missing_or_invalid_label_evidence"]
                             for row in group)
        complete = not blocked and len(group) == planned and resolved_labelled == planned
        summary = {
            **dict(zip(RUN_FIELDS[:3], key[:3])), "failure_type": key[3],
            "mbrl_specific": key[2] != "value_sign", "audit_blocked": blocked,
            "planned_repetitions": planned, "inventory_repetitions": len(group),
            "fully_resolved_labelled_repetitions": resolved_labelled,
            **{field: sum(row[field] for row in group) for field in sum_fields},
            "verified_new_failures_with_this_type": (
                sum(row["known_labelled_new_failures_with_this_type"] for row in group)
                if missing_labels == 0 else None
            ),
            "mean_new_failure_type_percentage": None,
            "ci95_low_pct": None, "ci95_high_pct": None,
            "ci_method": "blocked_pending_integrity_review" if blocked else "unavailable_incomplete_labelled_group",
            "rate_status": (
                "blocked_pending_integrity_review" if blocked else
                "complete_run_equal_weight_mean" if complete else
                "unavailable_missing_or_invalid_verified_new_labels" if missing_labels else
                "unavailable_incomplete_labelled_group"
            ),
            "count_scope": (
                "descriptive_disposition_counts_pending_integrity_review" if blocked else
                "partial_labelled_verified_new_counts" if missing_labels else
                "complete_candidate_classifications" if complete else "verified_partial_counts"
            ),
            "type_unit": "multilabel_physical_outcome_among_verified_new_matched_failures",
            "repeat_unit": "tester_repetition_conditional_on_saved_checkpoint",
        }
        if complete:
            rates = [row["new_failure_type_percentage"] for row in group]
            summary["mean_new_failure_type_percentage"] = sum(rates) / len(rates)
            low, high, method = bootstrap_run_mean(rates, key, draws, seed)
            summary["ci95_low_pct"], summary["ci95_high_pct"] = low, high
            summary["ci_method"] = method
        summaries.append(summary)
    return type_runs, summaries


def _markdown(summary_rows, receipt):
    headings = [
        "Framework", "Injection", "Resolved runs", "Eligible tests", "Injected failures",
        "Verified matches", "Inherited", "New", "Unresolved", "Mean new (%)", "95% CI (%)",
    ]
    blocked_notice = (
        "**AUDIT BLOCKED — pending integrity/access review.** All counts below are "
        "provisional descriptive counts of saved dispositions, not certified detections, "
        "non-detections or publication results. Even when all candidate keys have a "
        "disposition, that does not resolve the global blocker. Every percentage and "
        "confidence interval is withheld until the blocker is resolved."
        if receipt["audit_blocked"] else
        "This table uses only saved injected executions and their independently verified "
        "saved clean confirmations. It reports no new experimental runs."
    )
    text = [
        "# MuZero–CartPole: generated-case matched-failure verification",
        "", "Supplementary Material 2, Section S8.3 / RQ7.", "",
        f"Audit status: `{receipt['status']}`.", "",
        blocked_notice, "",
        "| " + " | ".join(headings) + " |",
        "| " + " | ".join("---" for _ in headings) + " |",
    ]
    text.extend("| " + " | ".join(row) + " |" for row in _display_rows(summary_rows))
    text += [
        "", "## Denominators and incomplete verification", "",
        "Eligible tests and injected failures come from the fixed source inventory. "
        "The inherited and new columns record case-verifier classifications; a global "
        "audit blocker makes every count descriptive only pending integrity review. "
        "When unresolved records remain, these counts are verified partial counts, not "
        "complete discovery totals. A dash is not substituted for an observed zero: "
        "unavailable percentage and interval cells are written explicitly as Unavailable.",
        "",
        "Verified matches count candidate pairs whose matching and physical truth were "
        "verified. A matched pair can still have unresolved fault activation or claim "
        "classification; therefore, verified matches need not equal inherited plus new. "
        "Unresolved equals observed injected failures minus verified inherited minus "
        "verified new, and includes unattempted, missing, invalid and scientifically "
        "unresolved candidates. Unverified records are not detections or non-detections.",
        "",
        "For a fully resolved repetition, new-failure percentage is 100 × verified new "
        "failures / original eligible injected tests. It is not the percentage among "
        "retrieved controls or among failing tests. The group mean gives each eligible "
        "tester repetition equal weight. Group percentages and confidence intervals "
        "are withheld unless every planned repetition is present, has eligible tests "
        "and is fully resolved; incomplete repetitions are not silently discarded.",
        "",
        f"Where supported, the 95% interval is the 2.5th/97.5th percentile of "
        f"{receipt['bootstrap']['draws']:,} bootstrap resamples of complete tester "
        f"repetitions, with base seed {receipt['bootstrap']['base_seed']} and a "
        "deterministic group-specific seed. Constant run rates have no reported "
        "bootstrap interval. Repetitions are conditional on the saved checkpoint, "
        "not independent agent-training populations.",
        "", "## Scope", "",
        "Clean confirmations were recorded only for injected physical failures. "
        "They are validation executions, not additional framework-selected tests. "
        "These results cannot supply clean/sham/injected triples for all generated "
        "inputs, clean failure rates over all generated inputs, or failure-to-pass "
        "counts for passing injected tests. The fixed-input validation panel is separate. "
        "Value sign is a generic value-head diagnostic; the other three listed changes "
        "are the evaluated MBRL-specific perturbations. Repeated failing cases are not "
        "counts of distinct underlying defects. No native precision, sensitivity or "
        "false-alarm estimate is inferred from this table.",
        "", "## Additional RQ7 matched-new-failure types", "",
        "`RQ7_matched_new_failure_types_per_run.csv` and "
        "`RQ7_matched_new_failure_types_summary.csv` report only the four physical "
        "failure labels among newly failing cases whose saved faulty/clean pair was "
        "verified. They do not repeat the completed clean-condition failure-type "
        "analysis. A case may have more than one label, so type counts are not "
        "mutually exclusive and must not be added as distinct failures or defects. "
        "Each type-specific percentage uses the original eligible injected-test "
        "denominator, not the number of newly failing cases. Equal-run means and "
        "whole-run bootstrap intervals follow the same ten-resolved-repetition, "
        "constant-sample and global-blocker rules as the main table. Missing or "
        "invalid verified-new label payloads leave finalized type counts/rates "
        "unavailable; the separate known-labelled count is explicitly partial, "
        "never an imputed absence of that type.",
        "", "`per_run.csv` preserves all run-level denominators and missingness reasons. "
        "`summary.csv` contains full-precision aggregates. The case ledger supplied by "
        "the driver retains exact provenance and reasons for every attempted match.", "",
    ]
    return "\n".join(text).encode("utf-8")


def _tex_escape(text):
    mapping = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
        "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    }
    return "".join(mapping.get(char, char) for char in str(text))


def _latex(summary_rows):
    blocked = any(row["audit_blocked"] for row in summary_rows)
    lines = [
        "% Insertion fragment. Requires booktabs, longtable and pdflscape.",
        r"\begin{landscape}", r"\begingroup\small",
    ]
    if blocked:
        lines += [
            r"\noindent\textbf{AUDIT BLOCKED --- pending integrity/access review.} "
            "All counts are provisional descriptive disposition counts, not certified "
            "detections, non-detections or publication results. Complete candidate "
            "coverage does not clear the blocker. All percentages and intervals "
            r"are withheld.\par",
        ]
    lines += [
        r"\begin{longtable}{llrrrrrrrll}",
        r"\caption{MuZero--CartPole: saved generated-case matched-failure verification"
        + (" (AUDIT BLOCKED; descriptive counts only)." if blocked else ".") + r"}\\",
        r"\toprule",
        r"Framework & Injection & Runs & Tests & Failures & Matches & Inherited & New & Unresolved & New (\%) & 95\% CI " + r"\\",
        r"\midrule", r"\endfirsthead", r"\toprule",
        r"Framework & Injection & Runs & Tests & Failures & Matches & Inherited & New & Unresolved & New (\%) & 95\% CI " + r"\\",
        r"\midrule", r"\endhead",
    ]
    for row in _display_rows(summary_rows):
        lines.append(" & ".join(_tex_escape(x) for x in row) + r" \\")
    lines += [
        r"\bottomrule", r"\end{longtable}",
        "Runs gives fully resolved eligible repetitions over planned repetitions. "
        "Tests and failures retain the original injected-run denominators. "
        "Inherited and new record case-verifier classifications; all counts remain "
        "descriptive only when the audit is blocked. Otherwise they are partial "
        "counts when unresolved candidates remain. Verified matches can include "
        "pairs with unresolved activation or classification. New percentages and "
        "run-bootstrap confidence intervals are withheld for incomplete groups. "
        "Constant observed run rates have no bootstrap interval. The percentage "
        "denominator is all original eligible injected tests, not failing candidates. "
        "Value sign is a generic diagnostic. Clean confirmations do not form "
        "complete clean--sham--injected triples for all generated tests.",
        r"\endgroup", r"\end{landscape}", "",
    ]
    return "\n".join(lines).encode("utf-8")


def summarize(run_inventory, case_results, output_dir, config=None):
    """Validate aggregate accounting and write additional S8.3 results only.

    ``run_inventory`` contains one immutable row per planned observed run, with
    the RUN_FIELDS plus eligible_injected_tests and observed_injected_failures.
    ``case_results`` contains the latest single disposition of each indexed
    failing case, identified by source_store/source_record_ordinal, RUN_FIELDS,
    status and matched_verified. Absence of a disposition means pending, not a
    clean outcome. The caller selects a derived output directory, never source.
    """
    cfg = dict(DEFAULT_CONFIG)
    if config:
        unknown = set(config) - set(cfg)
        if unknown:
            raise ValueError("Unknown report configuration: " + ", ".join(sorted(unknown)))
        cfg.update(config)
    planned = _integer(cfg["planned_repetitions_per_group"], "planned_repetitions_per_group", 1)
    draws = _integer(cfg["bootstrap_draws"], "bootstrap_draws", 100)
    seed = _integer(cfg["bootstrap_seed"], "bootstrap_seed")
    if type(cfg["audit_blocked"]) is not bool:
        raise ValueError("audit_blocked must be a boolean")
    blocked = cfg["audit_blocked"]

    runs = {}
    label_evidence = {}
    for raw in run_inventory:
        key = _run_key(raw)
        if key in runs:
            raise ValueError(f"Duplicate inventory run: {key}")
        try:
            eligible = _integer(raw["eligible_injected_tests"], "eligible_injected_tests")
            failures = _integer(raw["observed_injected_failures"], "observed_injected_failures")
        except KeyError as exc:
            raise ValueError("Missing inventory denominator: " + exc.args[0]) from exc
        if failures > eligible:
            raise ValueError(f"Injected failures exceed eligible tests in {key}")
        runs[key] = {
            **dict(zip(RUN_FIELDS, key)), "mbrl_specific": key[2] != "value_sign",
            "audit_blocked": blocked,
            "eligible_injected_tests": eligible, "observed_injected_failures": failures,
            "attempted_matches": 0, "verified_matched_executions": 0,
            "verified_inherited_failures": 0, "verified_new_failures": 0,
            "attempted_unresolved_matches": 0, "unresolved_status_counts": collections.Counter(),
        }
        label_evidence[key] = {"available": 0, "unavailable": 0,
                               "counts": collections.Counter()}
    if not runs:
        raise ValueError("Run inventory is empty; no result may be manufactured")

    seen_cases = set()
    for raw in case_results:
        key = _run_key(raw)
        if key not in runs:
            raise ValueError(f"Case is not in the frozen run inventory: {key}")
        store = raw.get("source_store")
        if not isinstance(store, str) or not store:
            raise ValueError("Case lacks source_store")
        ordinal = _integer(raw.get("source_record_ordinal"), "source_record_ordinal")
        case_key = store, ordinal
        if case_key in seen_cases:
            raise ValueError(f"Duplicate case disposition: {case_key}")
        seen_cases.add(case_key)
        status = raw.get("status")
        if not isinstance(status, str) or not status:
            raise ValueError("Case lacks an explicit verification status")
        if status.startswith("verified_") and status not in {VERIFIED_NEW, VERIFIED_INHERITED}:
            raise ValueError(f"Unknown verified classification: {status}")
        matched = _boolean(raw.get("matched_verified", False), "matched_verified")
        row = runs[key]
        row["attempted_matches"] += 1
        row["verified_matched_executions"] += int(matched)
        if status in {VERIFIED_NEW, VERIFIED_INHERITED}:
            if not matched:
                raise ValueError("A verified classification requires matched_verified=True")
            field = "verified_new_failures" if status == VERIFIED_NEW else "verified_inherited_failures"
            row[field] += 1
            if status == VERIFIED_NEW:
                labels, clean_labels = raw.get("faulty_physical_labels"), raw.get("clean_physical_labels")
                valid_labels = (
                    isinstance(labels, list) and bool(labels)
                    and all(isinstance(label, str) and label in PHYSICAL_FAILURE_TYPES for label in labels)
                    and len(set(labels)) == len(labels)
                    and isinstance(clean_labels, list) and clean_labels == []
                )
                if valid_labels:
                    label_evidence[key]["available"] += 1
                    label_evidence[key]["counts"].update(labels)
                else:
                    label_evidence[key]["unavailable"] += 1
        else:
            row["attempted_unresolved_matches"] += 1
            row["unresolved_status_counts"][status] += 1

    per_run = []
    for key in sorted(runs, key=_run_order):
        row = runs[key]
        failures = row["observed_injected_failures"]
        attempted = row["attempted_matches"]
        if attempted > failures:
            raise ValueError(f"Case dispositions exceed indexed failing candidates in {key}")
        pending = failures - attempted
        resolved = row["verified_inherited_failures"] + row["verified_new_failures"]
        unresolved = failures - resolved
        if row["verified_matched_executions"] < resolved:
            raise ValueError("Resolved count exceeds verified matched count")
        row["not_yet_attempted_matches"] = pending
        row["unresolved_or_unavailable_matches"] = unresolved
        row["all_failure_candidates_attempted"] = pending == 0
        row["all_failure_candidates_resolved"] = unresolved == 0
        row["new_failure_percentage"] = (
            100.0 * row["verified_new_failures"] / row["eligible_injected_tests"]
            if not blocked and unresolved == 0 and row["eligible_injected_tests"] > 0 else None
        )
        row["rate_status"] = (
            "blocked_pending_integrity_review" if blocked
            else "unavailable_unresolved_candidates" if unresolved
            else "unavailable_no_eligible_tests" if row["eligible_injected_tests"] == 0
            else "complete_candidate_verification"
        )
        row["count_scope"] = (
            "descriptive_disposition_counts_pending_integrity_review" if blocked
            else "complete_candidate_classifications" if unresolved == 0
            else "verified_partial_counts"
        )
        if pending:
            row["unresolved_status_counts"]["not_yet_attempted"] += pending
        row["unresolved_status_counts"] = dict(sorted(row["unresolved_status_counts"].items()))
        if unresolved != row["attempted_unresolved_matches"] + pending:
            raise AssertionError("Unresolved accounting identity failed")
        per_run.append(row)

    groups = collections.defaultdict(list)
    for row in per_run:
        groups[tuple(row[k] for k in RUN_FIELDS[:3])].append(row)
    summary_rows = []
    sum_fields = (
        "eligible_injected_tests", "observed_injected_failures", "attempted_matches",
        "verified_matched_executions", "verified_inherited_failures", "verified_new_failures",
        "attempted_unresolved_matches", "not_yet_attempted_matches", "unresolved_or_unavailable_matches",
    )
    for key in sorted(groups, key=_group_order):
        group = groups[key]
        if len(group) > planned:
            raise ValueError(f"Group has more runs than planned: {key}")
        # Preserve factual disposition coverage even when a global blocker
        # withholds certification/rates. It is not a completion certificate.
        resolved_eligible = sum(r["unresolved_or_unavailable_matches"] == 0
                                and r["eligible_injected_tests"] > 0 for r in group)
        complete = not blocked and len(group) == planned and resolved_eligible == planned
        summary = {
            **dict(zip(RUN_FIELDS[:3], key)), "mbrl_specific": key[2] != "value_sign",
            "audit_blocked": blocked,
            "planned_repetitions": planned, "inventory_repetitions": len(group),
            "eligible_repetitions": sum(r["eligible_injected_tests"] > 0 for r in group),
            "resolved_eligible_repetitions": resolved_eligible,
            **{field: sum(r[field] for r in group) for field in sum_fields},
            "mean_new_failure_percentage": None, "ci95_low_pct": None, "ci95_high_pct": None,
            "ci_method": "blocked_pending_integrity_review" if blocked else "unavailable_incomplete_group",
            "rate_status": (
                "blocked_pending_integrity_review" if blocked else
                "complete_run_equal_weight_mean" if complete else "unavailable_incomplete_group"
            ),
            "count_scope": (
                "descriptive_disposition_counts_pending_integrity_review" if blocked else
                "complete_candidate_classifications" if complete else "verified_partial_counts"
            ),
            "repeat_unit": "tester_repetition_conditional_on_saved_checkpoint",
        }
        if complete:
            rates = [r["new_failure_percentage"] for r in group]
            summary["mean_new_failure_percentage"] = sum(rates) / len(rates)
            low, high, method = bootstrap_run_mean(rates, key, draws, seed)
            summary["ci95_low_pct"] = low
            summary["ci95_high_pct"] = high
            summary["ci_method"] = method
        summary_rows.append(summary)

    type_runs, type_summaries = _new_type_tables(
        per_run, label_evidence, planned, draws, seed, blocked
    )

    total_pending = sum(r["not_yet_attempted_matches"] for r in per_run)
    total_unresolved = sum(r["unresolved_or_unavailable_matches"] for r in per_run)
    inventory_complete = all(len(g) == planned for g in groups.values())
    if blocked:
        status = "blocked_pending_integrity_review"
    elif not inventory_complete:
        status = "partial_inventory"
    elif total_pending:
        status = "partial_verification"
    elif total_unresolved:
        status = "all_candidates_attempted_with_unresolved_matches"
    else:
        status = "complete_verified_matched_failure_candidates"
    receipt = {
        "reporting_id": cfg["reporting_id"], "campaign_id": cfg["campaign_id"],
        "audit_blocked": blocked,
        "descriptive_only_pending_integrity_review": blocked,
        "rates_withheld_reason": "audit_blocked_pending_integrity_review" if blocked else None,
        "status": status, "run_count": len(per_run), "group_count": len(summary_rows),
        "planned_repetitions_per_group": planned,
        "totals": {field: sum(r[field] for r in per_run) for field in sum_fields},
        "groups_with_complete_rates": sum(r["rate_status"] == "complete_run_equal_weight_mean" for r in summary_rows),
        "bootstrap": {
            "draws": draws, "base_seed": seed,
            "method": "whole-run percentile bootstrap; equal run weights; linear quantiles",
            "constant_samples": "mean reported; CI unavailable",
            "partial_groups": "rate and CI withheld; no complete-case selection",
            "blocked_audit": "all percentages and intervals withheld; counts descriptive only",
        },
        "scope": "Saved failing-candidate clean confirmations, not all-tests paired outcomes or matched sham triples",
        "matched_new_failure_type_audit": {
            "per_run_rows": len(type_runs), "summary_rows": len(type_summaries),
            "physical_labels": list(PHYSICAL_FAILURE_TYPES),
            "verified_new_cases_with_label_evidence": sum(e["available"] for e in label_evidence.values()),
            "verified_new_cases_missing_or_invalid_label_evidence": sum(e["unavailable"] for e in label_evidence.values()),
            "type_groups_with_complete_rates": sum(
                row["rate_status"] == "complete_run_equal_weight_mean" for row in type_summaries
            ),
            "multilabel_not_mutually_exclusive": True,
            "clean_label_analysis_repeated": False,
            "new_research_hypotheses_or_tests": False,
        },
        "unverified_as_detections_or_non_detections": False,
        "new_experimental_executions": False,
        "input_overlap_recomputed": False,
        "reporting_python": sys.version.split()[0],
        "files": [],
    }
    output = Path(output_dir)
    payloads = {
        "per_run.csv": _csv_bytes(per_run),
        "summary.csv": _csv_bytes(summary_rows),
        "RQ7_matched_new_failure_types_per_run.csv": _csv_bytes(type_runs),
        "RQ7_matched_new_failure_types_summary.csv": _csv_bytes(type_summaries),
        "S8_3_matched_fault_results.md": _markdown(summary_rows, receipt),
        "S8_3_matched_fault_results.tex": _latex(summary_rows),
    }
    for name, payload in payloads.items():
        _atomic_bytes(output / name, payload)
        receipt["files"].append({"path": name, "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()})
    _atomic_bytes(output / "AUDIT_REPORT_RECEIPT.json", (json.dumps(receipt, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    return {"receipt": receipt, "per_run": per_run, "summary": summary_rows,
            "failure_types_per_run": type_runs, "failure_types_summary": type_summaries}
