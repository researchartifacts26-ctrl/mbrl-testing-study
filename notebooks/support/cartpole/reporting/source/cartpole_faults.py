"""Read-only CartPole RQ7 audit of an extracted review-v3 archive.

No subject, environment or framework code is imported or executed. Source files
are evidence only. The review projection retains scalar physical-truth checks,
but not complete physical trajectories or private RNG states. Generated-case
counterfactual annotations are reported separately from independently available
clean/fault arms; the referenced counterfactual evidence is absent from this ZIP.
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics
import zipfile

CONDITIONS = ("clean", "sham", "dynamics_action_swap", "reward_sign", "value_sign", "planner_discount_zero")
COMMON = ("QD-Testing", "MDPFuzz", "GMBT", "CureFuzz")
FAULTS = {
    "clean": ("none", "identity", False),
    "sham": ("instrumentation", "identity_copy", False),
    "dynamics_action_swap": ("dynamics", "swap_action_one_hot_at_recurrent_input", True),
    "reward_sign": ("reward", "reverse_categorical_support", True),
    "value_sign": ("value", "reverse_categorical_support", False),
    "planner_discount_zero": ("planner", "replace_search_discount", True),
}


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()


def sha(x):
    return hashlib.sha256(x).hexdigest()


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        path.write_text("status\nno_rows\n")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list, tuple)) else v for k, v in row.items()})


def projected_truth(row):
    """Check internal agreement, not reproduce omitted trajectory reconstruction."""
    p = row.get("physical_failure")
    independent = row.get("independent_truth", {}).get("failure")
    state = row.get("trace", {}).get("state_summary", {})
    if type(p) is not bool or independent is not p or state.get("physical_failure") is not p:
        return None
    if state.get("status") != "verified_from_stored_physical_states" or state.get("invalid_state_count") != 0:
        return None
    if row.get("process_error") is not None or row.get("invalid_action") is True:
        return None
    if row.get("success") is not True and p is False:
        return None  # A short nonfailing suffix is not a complete clean pass.
    return p


def eligible(row):
    return (
        row.get("charged_physical_executions") == 1
        and row.get("common_endpoint_eligible") is True
        and row.get("_reporting_reduction", {}).get("common_endpoint_reaudit_eligible") is True
        and projected_truth(row) is not None
    )


def component_used(row, condition):
    component = FAULTS[condition][0]
    a = row.get("activation", {})
    if component in {"none", "instrumentation"}:
        return None
    if component == "planner":
        return a.get("planner_exercised")
    calls = a.get("component_calls", {})
    return calls[component] > 0 if component in calls else None


def final_boundary_failure(row):
    """Recompute the physical boundary at the retained final float64 state."""
    s = row.get("final_snapshot", {}).get("physical_state")
    if not isinstance(s, list) or len(s) != 4 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in s):
        return None
    return abs(s[0]) > 2.4 or abs(s[2]) > 12 * math.pi / 180


def initial_key(row):
    """Exact recorded input plus matching execution randomness and subject."""
    req = row.get("request", {})
    seed = req.get("matched_agent_seed", req.get("seed"))
    return canonical({"input_id": row.get("input_id"), "seed": seed,
                      "initial_snapshot": row.get("initial_snapshot"),
                      "subject_id": row.get("subject_id"), "controller_id": row.get("controller_id")}).decode()


def bootstrap(values, seed=20261221):
    if not values:
        return None, None
    if len(set(values)) == 1:
        return values[0], values[0]
    import numpy as np
    a = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(a, (10000, len(a)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def audit(root: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    export = json.loads((root / "EXPORT_SUMMARY.json").read_text())
    tasks = {r["relative_store"]: r for r in json.loads((root / "metadata" / "TASKS.json").read_text())}
    validations, receipts, controls = [], [], []
    common_runs, activation, confirmations = {}, [], []
    annotation_groups = collections.defaultdict(collections.Counter)
    seen_rows = 0
    for unit_index, unit in enumerate(export["successful_units"], 1):
        rel = unit["relative_store"]
        task = tasks[rel]
        path = root / "review_units" / unit["review_file"]
        payload = path.read_bytes()
        if len(payload) != unit["review_bytes"] or sha(payload) != unit["review_sha256"]:
            raise ValueError(f"Unit ZIP hash/size mismatch: {rel}")
        with zipfile.ZipFile(path) as z:
            rc = json.loads(z.read("REVIEW_RECEIPT.json"))
            for f in rc["files"]:
                data = z.read(f["path"])
                if len(data) != f["bytes"] or sha(data) != f["sha256"]:
                    raise ValueError(f"Unit payload mismatch: {rel}/{f['path']}")
            meta = json.loads(gzip.decompress(z.read("review_metadata.json.gz")))
            identity = meta["identity"]
            rows = []
            n = 0
            group_counts = collections.Counter()
            with gzip.GzipFile(fileobj=z.open("review_records.jsonl.gz")) as stream:
                for line in stream:
                    r = json.loads(line)
                    n += 1
                    seen_rows += 1
                    if task["role"] == "fault_validation":
                        clean, faulty = r["clean"], r["faulty"]
                        c, f = projected_truth(clean), projected_truth(faulty)
                        condition = r["condition"]
                        same_snapshot = clean.get("initial_snapshot") == faulty.get("initial_snapshot")
                        same_seed = clean.get("request", {}).get("seed") == faulty.get("request", {}).get("seed")
                        same_input = clean.get("input_id") == faulty.get("input_id")
                        same_controller = clean.get("controller_id") == faulty.get("controller_id")
                        valid_pair = same_snapshot and same_seed and same_input and same_controller and c is not None and f is not None
                        induced = (not c and f) if valid_pair else None
                        inherited = (c and f) if valid_pair else None
                        a = faulty.get("activation", {})
                        internal = any(v.get("changed") is True for v in a.get("internal_changes", {}).values())
                        vals = {
                            "controller": r["controller"], "condition": condition,
                            "validation_pair_id": r["validation_pair_id"], "unit_file": unit["review_file"], "source_row_ordinal": n - 1,
                            "component": FAULTS[condition][0], "mbrl_specific": FAULTS[condition][2],
                            "matched_retained_input_and_seed": valid_pair,
                            "same_initial_snapshot_retained_fields": same_snapshot, "same_seed": same_seed, "same_input_id": same_input,
                            "component_used": component_used(faulty, condition), "planner_used": a.get("planner_exercised"),
                            "internal_changed": internal, "action_changed_recorded": r.get("action_changed"),
                            "root_search_changed_recorded": r.get("root_search_changed"),
                            "initial_policy_changed_recorded": r.get("initial_policy_changed"),
                            "clean_failure": c, "fault_failure": f, "new_failure": induced, "existing_failure": inherited,
                            "clean_final_boundary_failure": final_boundary_failure(clean),
                            "fault_final_boundary_failure": final_boundary_failure(faulty),
                            "final_boundaries_agree_with_stored_pair_outcomes": final_boundary_failure(clean) == c and final_boundary_failure(faulty) == f,
                            "resolved_failure": (c and not f) if valid_pair else None,
                            "both_pass": (not c and not f) if valid_pair else None,
                            "new_failure_matches_annotation": induced == r.get("induced_failure"),
                            "existing_failure_matches_annotation": inherited == r.get("inherited_failure"),
                            "internal_change_matches_annotation": internal == r.get("internal_changed"),
                            "activation_status": r.get("activation_status"),
                            "clean_episode_id": clean.get("episode_id"), "fault_episode_id": faulty.get("episode_id"),
                            "raw_trajectory_and_rng_reverified": False,
                        }
                        validations.append(vals)
                    elif task["role"] == "validation_control":
                        controls.append({"controller": task["controller"], "episode_id": r.get("episode_id"),
                                         "truth": projected_truth(r), "unit_file": unit["review_file"]})
                    else:
                        cond = identity["condition"]
                        row_cond = r.get("condition")
                        group_counts["records"] += 1
                        group_counts["job_condition_matches_episode_condition"] += row_cond == cond
                        if row_cond == cond:
                            used = component_used(r, cond)
                            group_counts["component_use_resolved"] += used is not None
                            group_counts["component_used"] += used is True
                            changed = any(v.get("changed") is True for v in r.get("activation", {}).get("internal_changes", {}).values())
                            group_counts["internal_changed"] += changed
                        if identity["framework"] in COMMON and eligible(r):
                            rows.append({"input_id": r["input_id"], "key": initial_key(r), "failure": projected_truth(r),
                                         "episode_id": r.get("episode_id"), "ordinal": n - 1,
                                         "charge_index": r.get("physical_execution_index"), "record_condition": row_cond})
                        annotation = r.get("counterfactual_confirmation")
                        if isinstance(annotation, dict):
                            ag = annotation_groups[(identity["framework"], identity["controller"], identity["condition"], identity["tester_rep"])]
                            ag["records_with_annotation"] += 1
                            ag["status:" + str(annotation.get("status"))] += 1
                            ag["new_failure_annotation"] += annotation.get("induced_failure") is True
                            ag["existing_failure_annotation"] += annotation.get("inherited_failure") is True
                            ag["matched_initial_state_annotation"] += annotation.get("matched_initial_state") is True
                            ag["source_truth_agrees_with_export_projection"] += projected_truth(r) == annotation.get("fault_physical_failure")
                            ag["independent_clean_evidence_missing_from_review"] += bool(annotation.get("evidence_path")) and not (root / "metadata" / "metadata" / "inputs" / annotation["evidence_path"]).is_file()
                            ag["annotated_mbrl_specific"] += annotation.get("mbrl_specific") is True
            if n != unit["record_count"]:
                raise ValueError(f"Wrong row count: {rel}")
            receipts.append({"relative_store": rel, "unit_file": unit["review_file"], "unit_sha256": sha(payload), "rows": n,
                             "role": task["role"], "all_inner_payload_hashes_verified": True})
            if task["role"] == "tester_job":
                base = {k: identity[k] for k in ("framework", "controller", "condition", "tester_rep")}
                activation.append({**base, **group_counts, "native_unit": identity["native_unit"], "component": FAULTS[identity["condition"]][0],
                                   "mbrl_specific": FAULTS[identity["condition"]][2], "unit_file": unit["review_file"]})
                if identity["framework"] in COMMON:
                    common_runs[(identity["framework"], identity["controller"], identity["condition"], identity["tester_rep"])] = rows
        if unit_index % 100 == 0:
            print(f"RQ7 verified {unit_index}/{len(export['successful_units'])} stores ({seen_rows} rows)", flush=True)

    # Separate per-framework clean-vs-condition comparisons from held-out panel.
    overlap_reps, matched_reps, fr_reps, prefix_reps = [], [], [], []
    for (fw, controller, condition, rep), rows in sorted(common_runs.items()):
        base = {"framework": fw, "controller": controller, "condition": condition, "tester_rep": rep}
        failures = sum(r["failure"] for r in rows)
        fr_reps.append({**base, "eligible_executions": len(rows), "physical_failures": failures,
                        "fr_pct": 100 * failures / len(rows) if rows else None})
        for prefix in (80, 300, 500):
            enough = len(rows) >= prefix
            prefix_reps.append({**base, "prefix": prefix, "prefix_available": enough,
                                "prefix_failures": sum(r["failure"] for r in rows[:prefix]) if enough else None,
                                "prefix_fr_pct": 100 * sum(r["failure"] for r in rows[:prefix]) / prefix if enough else None,
                                "eligible_executions_available": len(rows),
                                "interpretation": "fixed eligible-execution prefix; 80 is descriptive sensitivity, not campaign primary prefix"})
        if condition == "clean":
            continue
        clean = common_runs.get((fw, controller, "clean", rep), [])
        n_prefix = min(len(clean), len(rows), 500)
        left, right = clean[:n_prefix], rows[:n_prefix]
        cset, fset = {r["input_id"] for r in left}, {r["input_id"] for r in right}
        union, intersection = cset | fset, cset & fset
        overlap_reps.append({**base, "eligible_prefix_per_arm": n_prefix, "clean_eligible_total": len(clean), "other_eligible_total": len(rows),
                             "distinct_clean_inputs": len(cset), "distinct_other_inputs": len(fset), "intersection": len(intersection),
                             "union": len(union), "jaccard_pct": 100 * len(intersection) / len(union) if union else None,
                             "identical_sets": cset == fset, "only_clean_input_count": len(cset - fset), "only_other_input_count": len(fset - cset),
                             "input_identity_rule": "recorded exact input_id; excludes seed but includes exact initial state and request intervention",
                             "condition_dependent_tester_seeds": True,
                             "pairing_scope": "paired by repetition label only; RNG seed is condition-dependent"})
        pool = collections.defaultdict(collections.deque)
        for r in left:
            pool[r["key"]].append(r)
        counts = collections.Counter()
        for r in right:
            if pool[r["key"]]:
                cr = pool[r["key"]].popleft()
                counts["matched_pairs"] += 1
                counts["new_failures"] += not cr["failure"] and r["failure"]
                counts["existing_failures"] += cr["failure"] and r["failure"]
                counts["resolved_failures"] += cr["failure"] and not r["failure"]
                counts["both_pass"] += not cr["failure"] and not r["failure"]
        total = counts["matched_pairs"]
        matched_reps.append({**base, "eligible_prefix_per_arm": n_prefix,
                             **{k: counts[k] for k in ("matched_pairs", "new_failures", "existing_failures", "resolved_failures", "both_pass")},
                             "unmatched_executions_each_arm": n_prefix - total, "new_fr_pct": 100 * counts["new_failures"] / total if total else None,
                             "match_rule": "same input_id, retained initial snapshot, private controller seed, subject_id and controller_id; one-to-one occurrence order",
                             "independent_raw_trajectory_rng_replay": False})

    validation_summary = []
    for key in sorted({(r["controller"], r["condition"]) for r in validations}):
        group = [r for r in validations if (r["controller"], r["condition"]) == key]
        controller, condition = key
        validation_summary.append({"controller": controller, "condition": condition, "component": FAULTS[condition][0], "mbrl_specific": FAULTS[condition][2],
                                   "pairs": len(group), "matched_pairs_retained_fields": sum(r["matched_retained_input_and_seed"] for r in group),
                                   "component_use_resolved": sum(r["component_used"] is not None for r in group),
                                   "component_used": sum(r["component_used"] is True for r in group) if any(r["component_used"] is not None for r in group) else None,
                                   **{field: sum(r[field] is True for r in group) for field in ("planner_used", "internal_changed", "action_changed_recorded", "root_search_changed_recorded", "initial_policy_changed_recorded", "clean_failure", "fault_failure", "new_failure", "existing_failure", "resolved_failure", "both_pass")},
                                   "activation_status_counts": dict(collections.Counter(r["activation_status"] for r in group)),
                                   "is_framework_detection": False})
    overlap_summary, matched_summary, fr_summary = [], [], []
    for raw, destination, mode in ((overlap_reps, overlap_summary, "overlap"), (matched_reps, matched_summary, "matched"), (fr_reps, fr_summary, "fr")):
        groups = collections.defaultdict(list)
        for r in raw:
            groups[(r["framework"], r["controller"], r["condition"])].append(r)
        for (fw, ctrl, cond), group in sorted(groups.items()):
            base = {"framework": fw, "controller": ctrl, "condition": cond, "runs": len(group)}
            if mode == "overlap":
                vals = [r["jaccard_pct"] for r in group if r["jaccard_pct"] is not None]
                destination.append({**base, "prefix_min": min(r["eligible_prefix_per_arm"] for r in group), "prefix_max": max(r["eligible_prefix_per_arm"] for r in group),
                                    "input_overlap_pct_mean": statistics.mean(vals) if vals else None, "input_overlap_pct_min": min(vals) if vals else None, "input_overlap_pct_max": max(vals) if vals else None,
                                    "identical_sets_repetitions": sum(r["identical_sets"] for r in group),
                                    "mean_only_clean_input_count": statistics.mean(r["only_clean_input_count"] for r in group),
                                    "mean_only_other_input_count": statistics.mean(r["only_other_input_count"] for r in group),
                                    "pairing_scope": "paired by repetition label only; RNG seed is condition-dependent; no causal attribution"})
            elif mode == "matched":
                vals = [r["new_fr_pct"] for r in group if r["new_fr_pct"] is not None]
                lo, hi = bootstrap(vals) if len(vals) == 10 else (None, None)
                totals = {k: sum(r[k] for r in group) for k in ("matched_pairs", "new_failures", "existing_failures", "resolved_failures", "both_pass")}
                destination.append({**base, "runs_with_matched_pairs": len(vals), **totals,
                                    "new_failures_pct_of_all_pairs": 100 * totals["new_failures"] / totals["matched_pairs"] if totals["matched_pairs"] else None,
                                    "mean_new_fr_pct": statistics.mean(vals) if vals else None, "ci95_low": lo, "ci95_high": hi,
                                    "ci_method": "10000 percentile bootstrap of tester repetitions" if len(vals) == 10 and len(set(vals)) > 1 else "constant observed rates; degenerate descriptive interval" if len(vals) == 10 else "not reported; fewer than ten matched repetitions",
                                    "interpretation": "observed matched selected executions, not independently reexecuted counterfactual controls"})
            else:
                vals = [r["fr_pct"] for r in group if r["fr_pct"] is not None]
                destination.append({**base, "mean_fr_pct": statistics.mean(vals) if vals else None,
                                    "eligible_executions": sum(r["eligible_executions"] for r in group), "physical_failures": sum(r["physical_failures"] for r in group)})
    for (fw, ctrl, cond, rep), count in sorted(annotation_groups.items()):
        confirmations.append({"framework": fw, "controller": ctrl, "condition": cond, "tester_rep": rep, **count,
                              "independently_reverified_clean_counterfactuals": False,
                              "interpretation": "saved annotations only; cannot certify fault discoveries from this compact export"})
    confirmation_summary = []
    groups = collections.defaultdict(collections.Counter)
    for (fw, ctrl, cond, rep), count in annotation_groups.items():
        groups[(fw, ctrl, cond)].update(count)
    for (fw, ctrl, cond), count in sorted(groups.items()):
        confirmation_summary.append({"framework": fw, "controller": ctrl, "condition": cond, **count,
                                     "status": "annotation_only_not_independent_counterfactual_verification"})
    validation_episode_ids = {r["clean_episode_id"] for r in validations} | {r["fault_episode_id"] for r in validations} | {r["episode_id"] for r in controls}
    findings = {
        "reporting_id": export["reporting_id"], "campaign_id": export["campaign_id"],
        "archive_export_id": export["export_id"], "stores_verified": len(receipts), "rows_verified": seen_rows,
        "independent_validation_pair_rows": len(validations), "shared_control_rows": len(controls),
        "distinct_validation_episode_ids": len(validation_episode_ids),
        "all_validation_pairs_match_retained_input_seed": all(r["matched_retained_input_and_seed"] for r in validations),
        "all_pair_outcome_annotations_agree": all(r["new_failure_matches_annotation"] and r["existing_failure_matches_annotation"] for r in validations),
        "all_pair_final_boundaries_agree_with_stored_outcomes": all(r["final_boundaries_agree_with_stored_pair_outcomes"] for r in validations),
        "all_internal_change_annotations_agree": all(r["internal_change_matches_annotation"] for r in validations),
        "raw_trajectories_and_private_rng_states_available": False,
        "counterfactual_clean_controls_available": False,
        "fault_scope": {k: {"component": v[0], "operator": v[1], "mbrl_specific": v[2]} for k, v in FAULTS.items()},
        "scope_notes": [
            "value_sign is explicitly classified as a generic value-head perturbation (mbrl_specific false).",
            "historical_head tester jobs exist for clean only; sham/model-inactive checks are in independent validation.",
            "Internal/action/search changes in the fixed-input panel are recorded comparisons; raw arrays needed to independently recompute them are omitted.",
            "Generated-case counterfactual annotation files are missing their separate clean evidence/manifest in this review archive; no independently verified induced-fault discovery count is claimed.",
            "Input overlap uses distinct exact input_id at equal eligible prefixes within each run pair. No order/frequency equivalence or fault-targeting intent follows from Jaccard overlap.",
            "The evaluated campaign assigns tester_seed=seed_for(base_seed, framework, repetition, controller, condition). Same-repetition clean/condition searches are therefore not common-random-number matched trials; input-selection differences cannot be attributed solely to injection.",
            "Direct observed matched-input comparisons use both exported arms and exact retained state plus seed; they are not new experiments or counterfactual reruns.",
        ],
        "source_contracts": [
            "subject.py:FAULTS,TracedModel,Subject.act",
            "campaign.py:_eligibility,validate_panel",
            "environment.py:run_episode (input_id and common-endpoint construction)",
            "validation.py:confirm_generated_failure",
            "analysis.py:_validation_exports,_CounterfactualAssets,_fault_discovery",
        ],
    }
    outputs = {
        "fault_validation_pairs.csv": validations, "fault_validation_summary.csv": validation_summary,
        "fault_control_episodes.csv": controls, "fault_unit_integrity.csv": receipts,
        "fault_activation_per_run.csv": activation, "fault_fr_per_run.csv": fr_reps,
        "fault_fr_prefix_per_run.csv": prefix_reps,
        "fault_fr_by_condition.csv": fr_summary, "fault_input_overlap_per_run.csv": overlap_reps,
        "fault_input_overlap_summary.csv": overlap_summary, "fault_observed_matches_per_run.csv": matched_reps,
        "fault_observed_matches_summary.csv": matched_summary,
        "fault_counterfactual_annotations_per_run.csv": confirmations,
        "fault_counterfactual_annotations_summary.csv": confirmation_summary,
    }
    for name, rows in outputs.items():
        write_csv(out / name, rows)
    (out / "fault_audit.json").write_text(json.dumps(findings, indent=2) + "\n")
    return findings


def run(evidence, output):
    """Shared notebook/adapter entry point; existing evidence is read only."""
    return audit(Path(evidence), Path(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--out", "--output", dest="out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.evidence, args.out), indent=2))
