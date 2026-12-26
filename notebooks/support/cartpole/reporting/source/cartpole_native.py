#!/usr/bin/env python3
"""Read-only CartPole native-evidence audit; never imports campaign modules.

Usage:
  python analysis/cartpole_native.py --evidence-root evidence --output outputs/native

Input: the extracted, frozen v3 review and its extracted metadata_once.zip.
Output: claim-specific native denominators, exact status coverage, provenance,
and implementation restrictions. Native verdicts are not defect ground truth.
No simulator, subject model, tester, training, or campaign execution is launched.
"""
from __future__ import annotations

import argparse
import ast
import collections
import csv
import gzip
import hashlib
import json
import math
import statistics
import zipfile
from itertools import product
from pathlib import Path

FRAMEWORKS = ["AdaStop", "F-Oracle", "CUSUM-RL", "DLBT", "QD-Testing",
              "STARLA", "Indago", "AlphaTest", "NR-RL", "SBF", "MDPFuzz",
              "pi-Fuzz", "GMBT", "CureFuzz", "RLMutation", "FS", "μPRL", "MDPMorph"]
LEARNING = {"F-Oracle", "CUSUM-RL", "AlphaTest", "RLMutation", "μPRL"}
DISPLAY = {"pi-Fuzz": "π-Fuzz"}

# This is a source-audited description, not a claim of full original-paper fidelity.
# Symbols are checked against the exact archived source before output is written.
FIDELITY = {
    "AdaStop": (
        "frameworks/learning.py", "AdaStopEngine",
        "Sequential permutation comparison of frozen-subject return distributions",
        "Independent resets in two fixed-checkpoint arms; block size 10 per arm; bounded 500-execution schedule",
        "Not a comparison of independently trained base agents. Final decisions and interim looks have different denominators.",
        "Return-distribution difference; equal-controller clean/sham structural nulls only"),
    "F-Oracle": (
        "frameworks/learning.py", "_run_foracle",
        "Fuzzy reward-policy compliance over ten weights-only continuations",
        "State reference support and printed trend heuristic; one program-suite threshold over ten trial results",
        "No historical training-log diagnosis or independent program-correctness truth; heuristic non-alarm does not prove learning correctness.",
        "Compliance-trend trial alarms and one suite alarm reported separately"),
    "CUSUM-RL": (
        "frameworks/learning.py", "cusum_sieve",
        "Chronological episode-boundary polynomial-sieve FQI stationarity procedure",
        "Five prespecified splits, physical terminal mask; finite episodic adaptation",
        "Continuing-trajectory asymptotic assumptions are not established for this task. Incomplete identified split family gives no binary decision. Not an acting-time internal-component fault oracle.",
        "One dataset, with split fits as diagnostics, not ten independent datasets"),
    "DLBT": (
        "frameworks/structural.py", "DLBTEngine",
        "AALpy IOAlergia model plus learned reachability and conditional safety comparisons",
        "Forty learning episodes; four directional goals; setup limit 250; suffix 20; sequential Fisher tests with family/look correction",
        "Unreached goals and exhausted non-rejecting goals are inconclusive. A job can be inconclusive while some goals detected differences. Distribution truth remains unavailable.",
        "Final goal decisions; conditional suffix trials and interim looks kept separate"),
    "QD-Testing": (
        "frameworks/search.py", "MapElites",
        "MAP-Elites search over actual physical-trajectory descriptors",
        "Mean cart position and mean pole angle; 50 bins per descriptor plus overflow cells; lower-return niche replacement",
        "Archive occupancy and failing elites are dependent search diagnostics, not independent detected defects.",
        "Eligible initial-state task episodes; final archive measurements are separate"),
    "STARLA": (
        "frameworks/search.py", "STARLA",
        "MuZero root-action-value abstraction, fitted forest, multiobjective evolution, and replay",
        "Physical configuration-grouped fit/holdout split; observed initial population; sensor/trajectory mutation and actual replay validation",
        "Historical policy-head profile has no action Q-values and is ineligible. One-class training support can make guidance inconclusive. Synthetic predictions are not truth; classifier FP is not framework alarm FP.",
        "Actually replayed, action-consistent candidates; invalid prefixes separate"),
    "Indago": (
        "frameworks/search.py", "Indago",
        "Provenance-linked historical-training predictor and saliency-guided search",
        "Requires chronological training configurations/outcomes compatible with tested checkpoint and deployment controller",
        "Missing matching training-history asset blocks all planned jobs. No invented history or refitting on test outcomes.",
        "Unavailable native results, not a zero failure rate"),
    "AlphaTest": (
        "frameworks/learning.py", "_run_alpha",
        "Bounded masscart/masspole continual-adaptation frontier search",
        "Twelve measured adaptation points; three continuation blocks per point; adaptation/regression thresholds 350; bounded refinement",
        "No universal plasticity guarantee. Dominance shortcut disabled without an established monotonicity premise. Blocks remain conditional on one pretrained base checkpoint.",
        "Adaptation and regression probabilities/frontiers; no generic alarm"),
    "NR-RL": (
        "frameworks/search.py", "NaturalRobustness",
        "Non-gradient observation/action robustness profiles",
        "Seventy-two profiles, six paired start/seed cases per profile, shared clean controls",
        "FGSM, PGD and MAS excluded because original continuous-actor training losses are unavailable and MCTS/discrete projection is nondifferentiable. A return drop is not assigned a binary fault alarm.",
        "Numeric paired-profile return changes, not alarm negatives"),
    "SBF": (
        "frameworks/structural.py", "SBFEngine",
        "Bounded empirical replay-tree search, fuzzing and reference-policy suffix comparisons",
        "DFS reference search and declared finite phase budgets; numeric reference-policy return comparisons",
        "No exhaustive continuous-state safety proof. No universal low-return failure oracle. A found reference is not a correctness certificate.",
        "Reference search and performance pairs; any boundary-suffix verdict separate"),
    "MDPFuzz": (
        "frameworks/search.py", "MDPFuzz",
        "Online marginal/joint GMM trajectory-density guidance and sensitivity probes",
        "Actual physical states, scaled continuous trajectories, corpus mutation and return-difference energy",
        "Task crash is observable failure, not proof of avoidability or a distinct underlying defect. Sensitivity probes also cost executions.",
        "Eligible initial-state episodes; saved corpus/crash diagnostics separate"),
    "pi-Fuzz": (
        "frameworks/search.py", "PiFuzz",
        "Diverse random-walk pool with CartPole reflection relaxation and witness replay",
        "Negated state and mirrored actions at identical elapsed steps; positive cases may have saved symmetry/witness checks",
        "No successful witness is not proof that the state is unsolvable. Compact evidence records witness verdicts but omits full raw traces for independent revalidation here.",
        "Relaxation cases, not physical-execution or universal fault counts"),
    "GMBT": (
        "frameworks/structural.py", "GMBTEngine",
        "corrected_surrogate_guidance_v1",
        "Standard DDPM over bounded four-dimensional inputs plus differentiable novelty surrogate; saved fitting gradient diagnostics",
        "This evaluated variant differs from detached-guidance implementations in other configurations. Nonzero guidance gradient confirms computation, not that guidance improved fault discovery. No repair performed in this audit.",
        "Eligible initial-state task episodes; guidance fits are non-alarm diagnostics"),
    "CureFuzz": (
        "frameworks/structural.py", "CureFuzzEngine",
        "Online random-network-distillation curiosity with physically executed robustness probes",
        "One predictor update per encountered state; seed/probe execution pairs; novelty/return/robustness energy",
        "No noncrashing initialization corpus makes the native search inconclusive; seed crash field is not an independent oracle. Probes are real executions.",
        "Seed/probe native units and eligible task episodes retain distinct denominators"),
    "RLMutation": (
        "frameworks/learning.py", "_run_rlmutation",
        "Six native training mutations over ten matched bounded-continuation blocks",
        "RN, NDF, MTS, ILF, PAC, POC; eight evaluated environment points; source Gaussian GLM/effect/power and ratio rules kept separate",
        "Source independent-group GLM is preserved despite matched block origins; stored paired sign-flip sensitivity is separate. Literal source power and corrected-power diagnostic differ. One nontrivial FOM cannot form an HOM pair.",
        "Operator-by-environment decisions, not a count of faults in the original agent"),
    "FS": (
        "frameworks/structural.py", "FSEngine",
        "Finite problem-definition/action-domain checks with explicit CartPole physics/reward extensions",
        "Seven property checks per executed case; task-specific analytic physics residual; source property and extension labels retained",
        "Tabular BDL TD-update specification is scientifically inapplicable to MuZero's recurrent supervised optimizer. Sampled property passes are not whole-agent correctness.",
        "Property cases, not task-failure alarms"),
    "μPRL": (
        "frameworks/learning.py", "_run_muprl",
        "Native mutant filtering and generated-suite adequacy on matched continuation populations",
        "Six operator configurations; ten blocks; source Fisher rule and paired McNemar sensitivity; original-weaker exclusions; killable/nontrivial filter",
        "Same base checkpoint; shared originals/evaluations do not create new independent training populations. NEI saved-prefix derivations are declared. Suite scores concern 50-case subsuites, not full 500-case campaigns.",
        "Configuration filtering, suite-population decisions and numeric mutation scores separate"),
    "MDPMorph": (
        "frameworks/structural.py", "MDPMorphEngine",
        "Evaluated MR2/MR4/MR5 deterministic CartPole subset",
        "Identical physical starts and private seeds; reward progress plus state/reward repeatability, with declared tolerances",
        "MR1/MR3 excluded without validated smoothness thresholds. MR2 is present in CartPole despite the generic MR4/MR5 template. A consistently wrong deterministic policy may pass.",
        "Three relation verdicts per two-execution pair; no fabricated independent negative truth"),
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def json_text(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json_text(v) if isinstance(v, (dict, list)) else v for k, v in row.items()})


def outcome_kind(row):
    """Null, unfinished and numeric evidence must not be made negative."""
    status = str(row.get("verdict", row.get("status", "")))
    if status in {"scientifically_inapplicable", "ineligible"}:
        return "inapplicable"
    if status.startswith(("inconclusive", "pending", "invalid", "unresolved")) or status in {"no_learned_target_support"}:
        return "inconclusive"
    if isinstance(row.get("native_alarm"), bool):
        return "positive" if row["native_alarm"] else "negative"
    if row.get("unit") in {"diffusion_fit", "seed_with_physical_robustness_probe", "paired_robustness_profile", "reference_policy_performance_pair", "archive_measurement", "corpus_measurement", "adaptation_point", "mutation_score"}:
        return "numeric"
    if status in {"found", "complete_declared_search_budget", "computed", "complete"}:
        return "nonbinary_completed"
    return "no_binary_verdict"


def normalized_record(fw, ident, raw, source, pointer, scope="final_native_record"):
    kind = outcome_kind(raw)
    alarm = raw.get("native_alarm") if kind in {"positive", "negative"} else None
    structural = (fw == "AdaStop" and raw.get("truth") is False and ident.get("condition") in {"clean", "sham"}
                  and raw.get("truth_reason") == "identical controller/checkpoint null")
    witness = fw == "pi-Fuzz" and raw.get("independent_truth") is True
    return {
        "framework": fw, "framework_display": DISPLAY.get(fw, fw),
        "controller": ident.get("controller", "declared_mcts25"),
        "condition": ident.get("condition", "native_procedure"),
        "tester_rep": ident.get("tester_rep"), "job_id": ident.get("job_id"),
        "scope": scope, "unit": raw.get("unit", raw.get("native_unit", "unspecified")),
        "claim": raw.get("claim", raw.get("native_claim", "")),
        "subtype": raw.get("property", raw.get("relation", raw.get("goal", ""))),
        "status": raw.get("verdict", raw.get("status", "")), "outcome_kind": kind,
        "recorded_native_alarm": raw.get("native_alarm"), "interpretable_native_alarm": alarm,
        "recorded_truth": raw.get("truth", raw.get("independent_truth")),
        "reference_basis": "structural_equal_controller_null" if structural else "recorded_constructive_witness_not_reverified_from_raw_traces" if witness else "unresolved_or_not_applicable",
        "independent_truth_reverified": False,
        "operational_fp_eligible": structural and alarm is not None,
        "source_file": source, "source_json_pointer": pointer,
        "native_record": raw,
    }


def aggregate_claims(records, keys):
    buckets = collections.defaultdict(list)
    for row in records:
        buckets[tuple(row.get(k) for k in keys)].append(row)
    result = []
    for key, rows in sorted(buckets.items(), key=lambda kv: str(kv[0])):
        counts = collections.Counter(r["outcome_kind"] for r in rows)
        result.append({**dict(zip(keys, key)), "record_count": len(rows),
            "positive": counts["positive"], "negative": counts["negative"],
            "inconclusive": counts["inconclusive"], "numeric": counts["numeric"],
            "inapplicable": counts["inapplicable"],
            "other_nonbinary": counts["no_binary_verdict"] + counts["nonbinary_completed"],
            "resolved_binary_denominator": counts["positive"] + counts["negative"],
            "recorded_constructive_witnesses": sum(r["reference_basis"].startswith("recorded_constructive") for r in rows),
            "structural_negative_references": sum(r["operational_fp_eligible"] for r in rows),
            "independent_truth_reverified": 0,
            "note": "Counts are native evaluation units, not independent repetitions or distinct defects."})
    return result


def audit(evidence_root: Path, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    metadata = evidence_root / "metadata"
    inputs = metadata / "metadata" / "inputs"
    tasks = read_json(metadata / "TASKS.json")
    summary = read_json(evidence_root / "EXPORT_SUMMARY.json")
    plan = read_json(inputs / "workload_plan.json")
    preparation = read_json(metadata / "PREPARATION_SUMMARY.json")
    source_root = inputs / "parallel_runner" / "source" / plan["source_code_id"] / "cartpole_revision"
    job_files = sorted((inputs / "status" / "jobs").glob("*.json"))
    jobs = {read_json(p)["job_id"]: (read_json(p), p) for p in job_files}
    planned = {d["job_id"]: d for d in plan["jobs"]}
    if len(jobs) != len(job_files) or set(jobs) != set(planned):
        raise ValueError("Job status identities do not exactly cover frozen workload plan")
    units = {u["relative_store"]: u for u in summary["successful_units"]}
    if len(units) != len(summary["successful_units"]):
        raise ValueError("Duplicate successful store in export summary")
    task_jobs = {t["job_id"]: t for t in tasks if t.get("role") == "tester_job"}
    if set(task_jobs) != set(jobs):
        raise ValueError("Task inventory and frozen workload plan disagree")

    records, job_rows, checks, dlbt_goals = [], [], [], []
    diagnostics = []
    for job_id in sorted(jobs):
        job, path = jobs[job_id]
        fw = job["framework"]
        task = task_jobs[job_id]
        unit = units[task["relative_store"]]
        unit_path = evidence_root / "review_units" / unit["review_file"]
        actual_sha = digest_file(unit_path)
        if actual_sha != unit["review_sha256"]:
            raise ValueError("Unit archive checksum mismatch: " + unit_path.name)
        with zipfile.ZipFile(unit_path) as archive:
            payload = archive.read("review_metadata.json.gz")
            meta = json.loads(gzip.decompress(payload))
        ident = {**meta["identity"], "job_id": job_id}
        for key, expected in task["expected_identity"].items():
            if meta["identity"].get(key) != expected:
                raise ValueError(f"Identity mismatch {job_id}: {key}")
        state = meta["analysis_state"]["state"]
        native_summary = state.get("native_summary", {})
        if native_summary != job.get("native_summary", {}):
            raise ValueError("Status/committed native summary mismatch: " + job_id)
        native = state.get("native_results", [])
        src = "review_units/" + unit_path.name + "!review_metadata.json.gz"
        jsrc = str(path.relative_to(evidence_root))
        checks.append({"job_id": job_id, "framework": fw, "unit_file": str(unit_path.relative_to(evidence_root)),
                       "unit_sha256": actual_sha, "metadata_sha256": hashlib.sha256(payload).hexdigest(),
                       "identity_matches_task": True, "committed_summary_matches_job_status": True})
        job_rows.append({"framework": fw, "controller": job["controller"], "condition": job["condition"],
            "tester_rep": job["tester_rep"], "job_id": job_id, "status": job["status"],
            "completed_flag": job["completed"], "native_unit": job["native_unit"],
            "charged_physical_executions": job["progress"].get("charged_physical_executions"),
            "native_record_count": len(native), "stop_reason": native_summary.get("stop_reason"),
            "blocking_reasons": native_summary.get("blocking_reasons", []), "source_file": jsrc})
        for i, raw in enumerate(native):
            raw = dict(raw)
            if fw == "AdaStop":
                # Nested repeated interim looks are not another final verdict.
                raw.pop("results", None)
                raw.pop("evidence_ids", None)
            scope = "interim_look" if fw == "DLBT" and raw.get("unit") == "policy_pair_conditional_safety" else "native_unit"
            records.append(normalized_record(fw, ident, raw, src, f"/analysis_state/state/native_results/{i}", scope))
        if fw == "DLBT":
            for goal, decision in native_summary["goal_decisions"].items():
                # Absence of rejection is not equivalence or a negative decision.
                final = {"unit": "final_differential_goal", "goal": goal, "status": decision["status"],
                         "claim": "different conditional safety distributions", "reason": decision.get("reason"),
                         "native_alarm": True if decision["status"] == "different" else None,
                         "truth": None, "decision": decision.get("decision")}
                records.append(normalized_record(fw, ident, final, src,
                    f"/analysis_state/state/native_summary/goal_decisions/{goal}", "final_goal"))
                dlbt_goals.append({**{k: ident[k] for k in ("controller", "condition", "tester_rep", "job_id")}, **final})
        if fw in {"QD-Testing", "MDPFuzz"}:
            d = native_summary.get("diagnostics", {})
            raw = {"unit": "archive_measurement" if fw == "QD-Testing" else "corpus_measurement",
                   "native_alarm": None, **d}
            records.append(normalized_record(fw, ident, raw, src,
                "/analysis_state/state/native_summary/diagnostics", "job_diagnostic"))
        diagnostics.append({"framework": fw, "controller": job["controller"], "condition": job["condition"],
            "tester_rep": job["tester_rep"], "job_id": job_id,
            "diagnostics": native_summary.get("diagnostics", {}), "summary": {k: v for k, v in native_summary.items()
                if k not in {"native_results", "results", "evidence_ids", "diagnostics"}}})

    reports = {}
    learning_rows, mutation_rows, mu_filter, mu_suite, mu_pair, mu_score, alpha_points, alpha_blocks = [], [], [], [], [], [], [], []
    report_checks = []
    for file in sorted((inputs / "assets" / "native" / "native_reports").glob("*.json")):
        report = read_json(file)
        fw = report["framework"]
        if fw in reports:
            raise ValueError("Multiple reports for native framework: " + fw)
        reports[fw] = report
        src = str(file.relative_to(evidence_root))
        ident = {"controller": "declared_mcts25", "condition": "native_procedure"}
        report_checks.append({"framework": fw, "source_file": src, "sha256": digest_file(file),
            "protocol_id": report.get("protocol_id"), "status": report.get("status"),
            "tester_repetitions_do_not_create_new_training_pairs": report.get("tester_repetitions_do_not_create_new_training_pairs")})
        learning_rows.append({"framework": fw, "status": report["status"], "native_unit": report["native_unit"],
            "native_alarm": report.get("native_alarm"), "protocol_id": report.get("protocol_id"),
            "independent_unit": report.get("independent_unit"), "source_file": src})
        if fw == "F-Oracle":
            suite = {k: report[k] for k in ["native_unit", "status", "native_alarm", "passing_fraction", "completed_trials", "required_trials", "truth", "truth_reason"]}
            records.append(normalized_record(fw, ident, suite, src, "/", "program_suite"))
            for i, trial in enumerate(report["trials"]):
                raw = {k: v for k, v in trial.items() if k != "compliance"}
                raw.update(unit="reward_policy_trial", status="complete")
                records.append(normalized_record(fw, ident, raw, src, f"/trials/{i}", "reward_policy_trial"))
        elif fw == "CUSUM-RL":
            records.append(normalized_record(fw, ident, report, src, "/", "dataset"))
        elif fw == "AlphaTest":
            for i, point in enumerate(report["search"]["points"]):
                pr = {k: v for k, v in point.items() if k not in {"blocks", "training_ids"}}
                alpha_points.append({"point_index": i, **pr, "source_file": src})
                if i == 0:
                    continue  # Known baseline is not a newly measured adaptation point.
                records.append(normalized_record(fw, ident, {"unit": "adaptation_point", "native_alarm": None, **pr}, src,
                    f"/search/points/{i}", "adaptation_point"))
                for block in point.get("blocks", []):
                    alpha_blocks.append({"point_index": i, "parameters": point["parameters"], **block, "source_file": src})
        elif fw == "RLMutation":
            for i, result in enumerate(report["FOM_results"]):
                raw = {**result, "unit": "FOM_operator_environment_population", "status": result["source_glm"]["status"]}
                records.append(normalized_record(fw, ident, raw, src, f"/FOM_results/{i}", "FOM_population"))
                mutation_rows.append({"operator": result["operator"]["name"], "operator_configuration": result["operator"],
                    "environment_index": result["environment_index"], "environment": result["environment"],
                    "training_blocks": len(result["original_block_scores"]),
                    **result["source_glm"], "source_ratio_killed": result["source_ratio_killed"],
                    "paired_sensitivity_pvalue": result["paired_sensitivity_pvalue"],
                    "original_block_scores": result["original_block_scores"], "mutant_block_scores": result["mutant_block_scores"],
                    "source_file": src, "source_json_pointer": f"/FOM_results/{i}"})
        elif fw == "μPRL":
            for ci, config in enumerate(report["configurations"]):
                filtering = config["training_filter"]
                mu_filter.append({"configuration_index": ci, "operator": config["operator"], **filtering,
                    "killable": config["killable"], "eligible_after_filtering": config["eligible_after_filtering"],
                    "exclusion_reason": config["exclusion_reason"], "source_file": src})
                records.append(normalized_record(fw, ident, {"unit": "configuration_training_filter", "operator": config["operator"], **filtering},
                    src, f"/configurations/{ci}/training_filter", "configuration_filter"))
                for si, suite in enumerate(config["suite_results"]):
                    mu_suite.append({"configuration_index": ci, "operator": config["operator"], "suite": suite["suite"],
                        "suite_id": suite["suite_id"], **suite["result"], "source_file": src})
                    records.append(normalized_record(fw, ident, {"unit": "suite_configuration_population", "operator": config["operator"],
                        "suite": suite["suite"], **suite["result"]}, src,
                        f"/configurations/{ci}/suite_results/{si}/result", "suite_configuration_population"))
                    for pi, pair in enumerate(suite["pair_results"]):
                        mu_pair.append({"configuration_index": ci, "operator": config["operator"], "suite": suite["suite"],
                            "block": pi + 1, **pair, "source_file": src})
            for si, score in enumerate(report["test_suite_mutation_scores"]):
                mu_score.append({**score, "source_file": src})
                records.append(normalized_record(fw, ident, {"unit": "mutation_score", "native_alarm": None, **score}, src,
                    f"/test_suite_mutation_scores/{si}", "mutation_score"))
    if set(reports) != LEARNING:
        raise ValueError("Missing or extra native-framework reports")
    expected_protocols = preparation.get("native_protocols_recorded", {})
    for fw, report in reports.items():
        if report.get("protocol_id") not in expected_protocols.get(fw, []):
            raise ValueError("Native report does not match frozen preparation protocol: " + fw)
    arithmetic_checks = verify_saved_native_calculations(records, reports)
    asset_costs, segment_costs, cost_groups = extract_native_costs(inputs, plan, reports, evidence_root)

    fidelity_rows, source_checks = [], []
    coverage = []
    for fw in FRAMEWORKS:
        file, symbol, variant, retained, limitation, unit = FIDELITY[fw]
        src_path = source_root / file
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        node = next((n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == symbol), None)
        if node is None:
            raise ValueError("Audited source symbol missing: " + symbol)
        selected = [r for r in job_rows if r["framework"] == fw]
        count = collections.Counter(r["status"] for r in selected)
        excluded = [r for r in plan["eligibility"] if r["framework"] == fw and not r["eligible"]]
        src = str(src_path.relative_to(evidence_root))
        fidelity_rows.append({"framework": DISPLAY.get(fw, fw), "framework_key": fw,
            "evaluated_variant": variant, "retained_or_adapted_procedure": retained,
            "restriction_or_omission": limitation, "claim_and_denominator": unit,
            "tester_jobs": len(selected), "tester_status_counts": dict(count),
            "native_report_status": reports.get(fw, {}).get("status"),
            "excluded_condition_reasons": sorted({r["reason"] for r in excluded}),
            "source_file": src, "source_symbol": symbol, "source_line_start": node.lineno,
            "source_line_end": node.end_lineno, "source_sha256": digest_file(src_path),
            "audit_scope": "Evaluated archived implementation; not a certification of full original-paper equivalence"})
        coverage.append({"framework": DISPLAY.get(fw, fw), "framework_key": fw,
            "planned_tester_jobs": sum(p["framework"] == fw for p in planned.values()),
            "exported_tester_jobs": len(selected), "completed_flags": sum(r["completed_flag"] for r in selected),
            "complete": count["complete"], "inconclusive": count["inconclusive"],
            "exhausted_native_pool": count["exhausted_native_pool"],
            "complete_declared_search_budget": count["complete_declared_search_budget"],
            "blocked_missing_artifact": count["blocked_missing_artifact"],
            "charged_physical_executions": sum(r["charged_physical_executions"] or 0 for r in selected),
            "native_report_count": int(fw in reports), "native_report_status": reports.get(fw, {}).get("status"),
            "native_results_not_automatically_fault_detection_accuracy": True})
        source_checks.append({"framework": fw, "source_file": src, "source_symbol": symbol,
            "line_start": node.lineno, "line_end": node.end_lineno, "sha256": digest_file(src_path)})

    claim_keys = ["framework", "controller", "condition", "scope", "unit", "subtype"]
    claims = aggregate_claims(records, claim_keys)
    all_claims = aggregate_claims(records, ["framework", "scope", "unit", "subtype"])
    fp_rows = []
    for controller, condition in sorted({(r["controller"], r["condition"]) for r in records if r["operational_fp_eligible"]}):
        rr = [r for r in records if r["operational_fp_eligible"] and r["controller"] == controller and r["condition"] == condition]
        fp = sum(r["interpretable_native_alarm"] for r in rr)
        fp_rows.append({"framework": "AdaStop", "controller": controller, "condition": condition,
            "claim": "frozen_subject_return_distribution_difference", "false_alarms": fp,
            "resolved_structural_negative_decisions": len(rr), "false_alarm_fraction": fp / len(rr),
            "reference_basis": "source-verified identical-controller/checkpoint structural null",
            "independent_empirical_truth_reverified": False,
            "limitation": "Operational control result only; not general fault-detection accuracy"})
    reference_coverage = []
    for fw in FRAMEWORKS:
        rr = [r for r in records if r["framework"] == fw and r["scope"] != "interim_look"]
        eligible = [r for r in rr if r["operational_fp_eligible"]]
        reference_coverage.append({"framework": DISPLAY.get(fw, fw),
            "noninterim_native_records": len(rr),
            "resolved_native_binary_decisions": sum(r["outcome_kind"] in {"positive", "negative"} for r in rr),
            "structural_negative_references": len(eligible),
            "recorded_constructive_positive_witnesses_not_raw_reverified": sum(r["reference_basis"].startswith("recorded_constructive") for r in rr),
            "independent_truth_reverified": 0,
            "strict_independent_reference_false_alarm_fraction": None,
            "structural_operational_false_alarm_fraction": sum(r["interpretable_native_alarm"] for r in eligible) / len(eligible) if eligible else None,
            "reason": "Source-verified same-controller nulls available; no separate empirical truth audit" if eligible else
                      "No independently reverified claim-matched negative reference in the compact package; unavailable is not zero"})

    tables = {
        "native_job_coverage.csv": coverage, "native_jobs.csv": job_rows,
        "native_claims_by_condition.csv": claims, "native_claims_all_conditions.csv": all_claims,
        "native_decisions.csv.gz": records, "native_learning_reports.csv": learning_rows,
        "native_fidelity_all18.csv": fidelity_rows, "native_reference_coverage_all18.csv": reference_coverage,
        "native_operational_false_alarms.csv": fp_rows, "native_dlbt_final_goals.csv": dlbt_goals,
        "native_rlmutation_fom.csv": mutation_rows, "native_muprl_filter.csv": mu_filter,
        "native_muprl_suite_populations.csv": mu_suite, "native_muprl_pair_sensitivity.csv": mu_pair,
        "native_muprl_mutation_scores.csv": mu_score, "native_alphatest_points.csv": alpha_points,
        "native_alphatest_blocks.csv": alpha_blocks,
        "native_calculation_checks.csv": arithmetic_checks,
        "native_asset_training_costs.csv": asset_costs,
        "native_training_cost_segments.csv": segment_costs,
        "native_training_cost_by_consumer_set.csv": cost_groups,
    }
    for name, table in tables.items():
        write_csv(output / name, table)
    compact_findings = build_findings(job_rows, records, reports, fp_rows, mu_score)
    r14 = build_native_publication_rows(compact_findings, diagnostics, records)
    write_csv(output / "native_R14_all18.csv", r14)
    native_cost_scope = {
        "unique_training_assets": len(asset_costs),
        "exact_prefix_derived_assets": sum(r["exact_prefix_derived"] for r in asset_costs),
        "unique_recorded_invocation_segments": len(segment_costs),
        "training_assets_with_timing_gap": sum(r["timing_gap"] for r in asset_costs),
        "aggregate_recorded_asset_invocation_wall_seconds_lower_bound": sum(r["observed_invocation_wall_seconds_lower_bound"] for r in asset_costs),
        "aggregation_unit": "Sum of unique recorded training-asset invocation segments, including load/reuse; not calendar elapsed campaign time",
        "complete_native_procedure_timing": False,
        "native_evaluation_cache_costs_included": False,
        "nested_children_not_added_to_parent_wall": True,
        "shared_assets_counted_once_in_total": True,
        "prefix_inherited_training_cost_not_added_again": True,
        "cusum_recorded_fitting_seconds_this_invocation": reports["CUSUM-RL"].get("tester_fitting_seconds_this_invocation"),
    }
    compact_findings["native_cost_scope"] = native_cost_scope
    audit_doc = {"schema": "cartpole_native_evidence_audit_v1", "reporting_id": "Cartpole_Muzero",
        "campaign_id": summary["campaign_id"], "source_code_id": plan["source_code_id"],
        "scientific_id": plan["scientific_id"], "subject_id": plan["subject_id"],
        "input_export_summary_sha256": digest_file(evidence_root / "EXPORT_SUMMARY.json"),
        "checks": {"planned_jobs_exactly_covered": True, "unit_archive_sha256_verified": len(checks),
                   "committed_native_summaries_match_status": len(checks), "all18_visible": len(coverage) == 18,
                   "native_reports_present": len(reports), "campaign_executed": False,
                   "full_raw_witness_traces_independently_reverified": False,
                   "native_saved_calculation_check_count": len(arithmetic_checks),
                   "native_saved_calculation_mismatches": sum(x["status"] == "mismatch" for x in arithmetic_checks)},
        "documented_input_gaps": preparation.get("gaps", []),
        "cost_scope": "Native evaluation caches were not scanned by the exporter. Native cost receipts may be incomplete; no complete training/evaluation wall-time total is claimed.",
        "coverage": coverage, "reference_coverage": reference_coverage, "findings": compact_findings,
        "native_asset_cost_scope": native_cost_scope,
        "source_checks": source_checks, "report_checks": report_checks,
        "claim_semantics": {"native_false_on_inconclusive": "Normalized to unavailable; recorded flag retained",
            "dlbt_final_goal": "Positive difference or inconclusive; nonrejection is not equivalence",
            "adastop_final": "One final result per tester job; nested interim looks excluded",
            "native_learning": "One frozen native report per framework; no multiplying by tester repetitions",
            "operational_fp": "Same-controller structural negatives shown separately; strict independent empirical FP unavailable"}}
    (output / "native_audit.json").write_text(json.dumps(audit_doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    (output / "native_unit_provenance.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    (output / "native_diagnostics.json").write_text(json.dumps(diagnostics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(compact_findings, indent=2, ensure_ascii=False))
    return audit_doc


def extract_native_costs(inputs, plan, reports, evidence_root):
    """Count each asset and invocation once, preserving shared ownership.

    Exact NEI prefix copies inherit source-exclusive timers. We never add those
    inherited cumulative timers as fresh work. Observed invocation segments
    count the actual copy/load/prepare operations. Native evaluation costs are
    outside this inventory and must not be imputed as zero.
    """
    consumers = collections.defaultdict(set)
    binding = collections.defaultdict(set)
    specifications = {}
    for item in plan["native_plan"]:
        fw = item["framework"]
        for job in item["full"].get("unique_learning_jobs", []):
            consumers[job["training_id"]].add(fw)
            binding[job["training_id"]].add("workload_plan/native_plan/full")
            specifications[job["training_id"]] = job
    for point in reports["AlphaTest"]["search"]["points"]:
        for block in point.get("blocks", []):
            consumers[block["training_id"]].add("AlphaTest")
            binding[block["training_id"]].add("AlphaTest native report/search/points/blocks")
    for trial in reports["F-Oracle"]["trials"]:
        consumers[trial["training_id"]].add("F-Oracle")
        binding[trial["training_id"]].add("F-Oracle native report/trials")
    cost_dir = inputs / "assets" / "native" / "training"
    asset_rows, segment_rows = [], []
    seen = set()
    for file in sorted(cost_dir.glob("*/completed.json")):
        asset = read_json(file)
        training_id = asset["training_id"]
        if file.parent.name != training_id:
            raise ValueError("Training asset identity mismatch: " + str(file))
        prefix = asset.get("prefix_reuse") or {}
        segments = []
        for p in sorted((file.parent / "cost_segments").glob("*.json")):
            cost = read_json(p)
            key = (training_id, cost["cost_segment_id"])
            if key in seen or cost["training_id"] != training_id:
                raise ValueError("Duplicated or misbound native cost segment")
            seen.add(key)
            record = {"training_id": training_id, "consumer_frameworks": sorted(consumers[training_id]),
                "consumer_set": ";".join(sorted(consumers[training_id])) or "unresolved",
                "cost_segment_id": cost["cost_segment_id"], "complete_segment": cost["complete"],
                "asset_reused_this_invocation": cost["reused"],
                "observed_wall_seconds_lower_bound": cost["observed_wall_seconds_lower_bound"],
                "missing_active_time_possible": cost["missing_active_time_possible"],
                "load_prepare_seconds_child": cost.get("load_prepare_seconds_observed"),
                "persistence_seconds_child": cost.get("persistence_seconds_observed"),
                "self_play_seconds_child": cost.get("learning_seconds_observed", {}).get("self_play"),
                "optimization_seconds_child": cost.get("learning_seconds_observed", {}).get("optimization"),
                "cost_hierarchy": cost["cost_hierarchy"],
                "source_file": str(p.relative_to(evidence_root)), "sha256": digest_file(p)}
            segments.append(record)
            segment_rows.append(record)
        if not segments:
            raise ValueError("Completed training asset has no retained cost segment: " + training_id)
        spec = specifications.get(training_id, {}).get("identity", {})
        asset_rows.append({"training_id": training_id, "consumer_frameworks": sorted(consumers[training_id]),
            "consumer_set": ";".join(sorted(consumers[training_id])) or "unresolved",
            "consumer_binding_sources": sorted(binding[training_id]),
            "completed_flag": asset["complete"], "completed_episodes": asset["completed_episodes"],
            "completed_updates": asset["completed_updates"], "environment_steps": asset["environment_steps"],
            "operators": spec.get("operators"), "exact_prefix_derived": bool(prefix.get("exact_prefix")),
            "prefix_source_training_id": prefix.get("original_training_id"),
            "origin": asset.get("origin"), "invocation_segments": len(segments),
            "reuse_invocations": sum(s["asset_reused_this_invocation"] for s in segments),
            "observed_invocation_wall_seconds_lower_bound": sum(s["observed_wall_seconds_lower_bound"] for s in segments),
            "recorded_self_play_seconds_child": sum(s["self_play_seconds_child"] or 0 for s in segments),
            "recorded_optimization_seconds_child": sum(s["optimization_seconds_child"] or 0 for s in segments),
            "recorded_load_prepare_seconds_child": sum(s["load_prepare_seconds_child"] or 0 for s in segments),
            "recorded_persistence_seconds_child": sum(s["persistence_seconds_child"] or 0 for s in segments),
            "timing_gap": not asset.get("timing_complete", False) or any(s["missing_active_time_possible"] for s in segments),
            "hardware": asset.get("hardware"), "native_evaluation_cost_complete": False,
            "cost_note": "Parent invocation wall only. Child timers are not added. Shared assets retained once; exact prefix inherited cumulative training timers excluded. Native evaluation cache not scanned.",
            "source_file": str(file.relative_to(evidence_root)), "sha256": digest_file(file)})
    groups = []
    for key in sorted({r["consumer_set"] for r in asset_rows}):
        rows = [r for r in asset_rows if r["consumer_set"] == key]
        vals = [r["observed_invocation_wall_seconds_lower_bound"] for r in rows]
        groups.append({"consumer_set": key, "unique_assets": len(rows),
            "prefix_derived_assets": sum(r["exact_prefix_derived"] for r in rows),
            "invocation_segments": sum(r["invocation_segments"] for r in rows),
            "timing_gap_assets": sum(r["timing_gap"] for r in rows),
            "summed_asset_invocation_wall_seconds_lower_bound": sum(vals),
            "median_asset_invocation_wall_seconds_lower_bound": statistics.median(vals),
            "minimum_asset_invocation_wall_seconds_lower_bound": min(vals),
            "maximum_asset_invocation_wall_seconds_lower_bound": max(vals),
            "full_native_procedure_cost_available": False,
            "note": "Disjoint consumer-set groups; do not duplicate shared group into framework totals. No native evaluation-cache costs; no calendar elapsed-time claim."})
    return asset_rows, segment_rows, groups


def build_native_publication_rows(findings, diagnostics, records):
    """Compact Table R14 contributions; every framework remains visible."""
    rows = []

    def add(fw, unit, result, scope, note):
        rows.append({"configuration": "MuZero-CartPole", "framework": DISPLAY.get(fw, fw),
                     "measure_unit": unit, "observed_result": result, "scope": scope, "limitation": note})

    episode_scope = "All planned controller-condition tester jobs; see by-condition ledger"
    native_scope = "One frozen native procedure; separate from acting-time fault cross-product"
    def counts(fw, unit):
        return collections.Counter(findings[fw]["units"].get(unit, {}))
    a = counts("AdaStop", "sequential_comparison")
    add("AdaStop", "Final sequential fixed-controller comparison", f"{a['positive']}/{sum(a.values())} positive final outputs; {a['negative']} no detected difference",
        episode_scope, "Interim looks are not extra final decisions; same-controller operational controls are reported separately")
    a = counts("F-Oracle", "reward_policy_trial")
    add("F-Oracle", "Reward-policy continuation trial", f"{a['positive']}/{sum(a.values())} compliance-trend alarms", native_scope, "Trials are components of one program suite")
    a = counts("F-Oracle", "reward_policy_program_suite")
    add("F-Oracle", "Learning-program suite", f"{a['positive']}/{sum(a.values())} suite alarms; passing fraction {findings['F-Oracle']['passing_fraction']:.2f}", native_scope, "No independent program-correctness truth")
    a = counts("CUSUM-RL", "chronological_dataset")
    c = findings['CUSUM-RL']
    add("CUSUM-RL", "Chronological transition dataset", f"{a['inconclusive']} inconclusive dataset; {a['positive'] + a['negative']} valid binary outputs; {sum(c['split_fit_reasons'].values())} attempted split fits", native_scope,
        f"{c['episodes']} episodes / {c['transitions']:,} transitions; fit reasons: {json_text(c['split_fit_reasons'])}")
    a = counts("DLBT", "final_differential_goal")
    add("DLBT", "Final differential goal", f"{a['positive']} differences / {sum(a.values())} goals; {a['inconclusive']} inconclusive", episode_scope,
        "Reasons: " + json_text(findings['DLBT']['inconclusive_reasons']) + "; no equivalence conclusion")
    a = counts("DLBT", "conditional_safety_trial")
    add("DLBT", "Conditional policy-suffix trial", f"{a['positive']:,} fail / {a['positive'] + a['negative']:,} resolved trials; {a['inconclusive']:,} inconclusive trials", episode_scope,
        "Trial failures differ from distribution-level final-goal alarms")
    qd = [r["diagnostics"] for r in diagnostics if r["framework"] == "QD-Testing"]
    add("QD-Testing", "Final behavioural archive", f"{len(qd)} archives; {min(r['archive_size'] for r in qd)}–{max(r['archive_size'] for r in qd)} occupied niches; {min(r['failing_elites'] for r in qd)}–{max(r['failing_elites'] for r in qd)} failing elites", episode_scope,
        "Archive counts are not independent defects; common-task failure counts are reported separately")
    a = counts("STARLA", "actually_replayed_STARLA_candidate")
    b = counts("STARLA", "STARLA_mutation_prefix")
    inconclusive = sum(d['summary'].get('status') == 'inconclusive' for d in diagnostics if d['framework'] == 'STARLA')
    add("STARLA", "Actually replayed trajectory candidate", f"{a['positive']:,} positive / {a['positive'] + a['negative']:,} valid replay decisions; {a['inconclusive']:,} invalid/unresolved replays", "Declared MCTS profile, six conditions",
        f"{sum(b.values()):,} invalid mutation-prefix records separate; {inconclusive} one-class-support jobs inconclusive")
    blocked = sum(d['summary'].get('status') == 'blocked_missing_artifact' for d in diagnostics if d['framework'] == 'Indago')
    add("Indago", "Matched-history prerequisite", f"{blocked} blocked jobs; no native decision or executed test", "Historical clean and MCTS clean/sham",
        "Compatible chronological training history was unavailable; not zero failure exposure")
    a = findings['AlphaTest']
    add("AlphaTest", "Continual adaptation and regression", f"{a['adapted']}/{a['continuation_blocks']} adapted blocks; {a['regressions']}/{a['regression_denominator']} assessed regressions; {a['adaptation_points']} explored points; {a['frontier_pairs']} frontier", native_scope,
        "Finite mass-parameter domain; no generic fault alarm or universal adaptation claim")
    a = counts("NR-RL", "paired_robustness_profile")
    add("NR-RL", "Paired robustness profile", f"{a['numeric']:,} numeric profiles (72 per tester run, six cases per profile)", "Historical clean and MCTS clean/sham",
        "No binary alarm defined; shared controls; unsupported white-box attacks excluded")
    a = counts("SBF", "DFS_reference")
    b = counts("SBF", "reference_policy_performance_pair")
    add("SBF", "Bounded reference search and performance pair", f"{a['nonbinary_completed']} references found; {b['numeric']:,} numeric performance pairs; no boundary-suffix verdict", episode_scope,
        "Bounded empirical evidence, not an exhaustive safety proof")
    mdp = [r["diagnostics"] for r in diagnostics if r["framework"] == "MDPFuzz"]
    mdp_exec = sum(d['summary'].get('completed', 0) for d in diagnostics if d['framework'] == 'MDPFuzz')
    add("MDPFuzz", "Saved crash-execution diagnostic", f"{sum(r['crash_executions'] for r in mdp):,} saved crashes in {mdp_exec:,} executions", episode_scope,
        "Task crash classification, not independently proven avoidability; common re-audited outcomes separate")
    a = counts("pi-Fuzz", "relaxation_case")
    add("pi-Fuzz", "Reflection relaxation case", f"{a['positive']}/{sum(a.values()):,} recorded alarms; {a['negative']:,} no alarm", episode_scope,
        "Positive witness/symmetry checks are recorded; full witness trajectories not independently reverified here")
    a = findings['GMBT']
    add("GMBT", "Diffusion fitting/guidance diagnostic", f"{a['noninitial_guidance_active']}/{a['fits'] - a['initial_fits']} noninitial fits have nonzero guidance; {a['initial_fits']} initial fits unguided", episode_scope,
        "Evaluated corrected_surrogate_guidance_v1; active computation does not establish benefit")
    cure = [r["native_record"] for r in records if r["framework"] == "CureFuzz"]
    add("CureFuzz", "Seed with physical robustness probe", f"{sum(r['crash'] for r in cure):,}/{len(cure):,} seed crash flags", episode_scope,
        "Seed flags do not include all probe failures; ten value-sign jobs stopped without a noncrashing corpus")
    a = counts("RLMutation", "FOM_operator_environment_population")
    b = findings['RLMutation']
    add("RLMutation", "FOM operator-by-environment continuation population", f"{a['positive']} killed, {a['negative']} not killed, {a['inconclusive']} inconclusive / {sum(a.values())} source-GLM decisions", native_scope,
        f"Six operators × eight environments; ten blocks; ratio rule separately kills {b['source_ratio_killed']}/{b['source_ratio_denominator']}; {len(b['nontrivial_FOM'])} nontrivial FOM; {b['HOM_count']} HOM pairs")
    a = counts("FS", "property_case")
    add("FS", "Problem-definition/action-domain property case", f"{a['positive']}/{sum(a.values()):,} property violations; seven checks per physical case", "Historical clean and MCTS clean/sham",
        "Tabular BDL TD-update component inapplicable; finite passes do not prove policy correctness")
    a = findings['μPRL'];b = counts('μPRL', 'suite_configuration_population');c = counts('μPRL', 'mutation_score')
    add("μPRL", "Configuration filter and suite-population decision", f"{a['retained']}/{a['configurations']} configurations retained; {b['positive']}/{sum(b.values())} suite-population kills; {c['numeric']} numeric suite scores", native_scope,
        "Two NEI configurations excluded as likely equivalent, not proven equivalent; 50-case subsuites and reused continuation populations")
    a = counts('MDPMorph', 'metamorphic_pair')
    by_relation = collections.Counter(r['subtype'] for r in records if r['framework'] == 'MDPMorph')
    add("MDPMorph", "Metamorphic relation-pair verdict", f"{a['positive']}/{sum(a.values()):,} relation violations; relation counts {json_text(dict(by_relation))}", "Historical clean and MCTS clean/sham",
        "7,500 physical pairs; three dependent relation checks per pair; deterministic repeatability is not policy correctness")
    return rows


def verify_saved_native_calculations(records, reports):
    """Recompute numeric rules on saved summaries, never new experiments.

    This verifies arithmetic and decisions, not independent scientific truth.
    Missing SciPy is explicitly reported instead of fabricating a verification.
    """
    checks = []

    def check(fw, name, identity, expected, observed, tol=1e-9):
        if isinstance(expected, (float, int)) and not isinstance(expected, bool) and isinstance(observed, (float, int)):
            match = math.isclose(expected, observed, rel_tol=tol, abs_tol=tol)
        else:
            match = expected == observed
        checks.append({"framework": fw, "check": name, "identity": identity,
                       "recomputed": expected, "recorded": observed, "status": "match" if match else "mismatch",
                       "scope": "Saved-summary arithmetic only; no raw-trace truth assertion"})

    try:
        from scipy.stats import fisher_exact, f as f_distribution, ncf, binomtest
    except ImportError:
        checks.append({"framework": "native_statistics", "check": "scipy_available", "identity": None,
                       "recomputed": None, "recorded": None, "status": "unavailable",
                       "scope": "Statistical recalculation skipped; install SciPy and rerun analysis"})
        fisher_exact = f_distribution = ncf = binomtest = None

    for trial in reports["F-Oracle"]["trials"]:
        values = [float(v["value"]) for v in trial["compliance"]]
        mx = (len(values) - 1) / 2
        my = statistics.mean(values)
        slope = sum((i - mx) * (v - my) for i, v in enumerate(values)) / sum((i - mx) ** 2 for i in range(len(values)))
        window = 5
        convergence = next((i for i in range(len(values) - window + 1) if max(values[i:i + window]) - min(values[i:i + window]) <= .01), None)
        lower, broke = None, None
        if convergence is not None:
            part = values[convergence:convergence + window]
            lower = values[convergence] - (max(part) - min(part))
            consecutive = 0
            for j in range(convergence + 1, len(values)):
                consecutive = consecutive + 1 if values[j] < lower else 0
                if consecutive >= window:
                    broke = j - window + 1
                    break
        passed = slope >= 0 and broke is None
        check("F-Oracle", "trial_slope", trial["trial"], slope, trial["trend"]["slope"])
        check("F-Oracle", "trial_alarm", trial["trial"], not passed, trial["native_alarm"])
        for name, expected in [("convergence_epoch", convergence), ("lower_bound", lower), ("break_epoch", broke)]:
            check("F-Oracle", name, trial["trial"], expected, trial["trend"].get(name))
    fraction = sum(not t["native_alarm"] for t in reports["F-Oracle"]["trials"]) / len(reports["F-Oracle"]["trials"])
    check("F-Oracle", "suite_passing_fraction", "suite", fraction, reports["F-Oracle"]["passing_fraction"])
    check("F-Oracle", "suite_alarm_at_0.7_threshold", "suite", fraction < .7, reports["F-Oracle"]["native_alarm"])

    for r in records:
        if r["framework"] == "DLBT" and r["scope"] == "interim_look":
            raw = r["native_record"]
            name = [r["job_id"], raw["goal"], raw["look"]]
            check("DLBT", "family_look_alpha", name, .05 / (4 * ((500 - 40) // 2)), raw["allocated_alpha"])
            check("DLBT", "corrected_alarm", name, raw["pvalue"] <= raw["allocated_alpha"], raw["native_alarm"])
            if fisher_exact:
                p = float(fisher_exact(raw["table_fail_pass"]).pvalue)
                check("DLBT", "Fisher_p_value", name, p, raw["pvalue"])

    for i, p in enumerate(reports["AlphaTest"]["search"]["points"]):
        blocks = p.get("blocks", [])
        if not blocks:
            continue
        for b in blocks:
            check("AlphaTest", "adapted_threshold_350", [i, b["block"]], b["adaptation_mean_return"] >= 350, b["adapted"])
        prob = statistics.mean(b["adapted"] for b in blocks)
        check("AlphaTest", "adaptation_probability", i, prob, p["adaptation_probability"])
        good = [b for b in blocks if b["adapted"]]
        regression = statistics.mean(b["regressed"] for b in good) if good and prob > .5 else None
        check("AlphaTest", "regression_probability", i, regression, p["regression_probability"])

    for i, r in enumerate(reports["RLMutation"]["FOM_results"]):
        left, right = r["original_block_scores"], r["mutant_block_scores"]
        nx, ny = len(left), len(right)
        pooled = ((nx - 1) * statistics.variance(left) + (ny - 1) * statistics.variance(right)) / (nx + ny - 2)
        difference = statistics.mean(left) - statistics.mean(right)
        glm = r["source_glm"]
        if pooled > 0:
            effect = abs(difference) / math.sqrt(pooled)
            pvalue = math.erfc(abs(difference) / math.sqrt(pooled * (1 / nx + 1 / ny)) / math.sqrt(2))
            check("RLMutation", "Gaussian_difference_p", i, pvalue, glm["p_value"])
            check("RLMutation", "cohen_d", i, effect, glm["cohen_d"])
            if ncf:
                critical = float(f_distribution.isf(.05, 1, nx + ny - 2))
                power = float(1 - ncf.cdf(critical, 1, nx + ny - 2, effect * effect * (nx + ny)))
                corrected = float(1 - ncf.cdf(critical, 1, nx + ny - 2, (effect / 2) ** 2 * (nx + ny)))
                check("RLMutation", "source_literal_power", i, power, glm["power_artifact"])
                check("RLMutation", "corrected_power_diagnostic", i, corrected, glm["power_corrected"])
                killed = bool(pvalue < .05 and effect >= .5) if power >= .8 else None
                check("RLMutation", "literal_source_kill_decision", i, killed, r["native_alarm"])
        ratios = [m / o for o, m in zip(left, right) if o != 0]
        killed_ratio = sum(x < .9 for x in ratios) / len(ratios) >= .8 if len(ratios) == nx else None
        check("RLMutation", "source_ratio_rule", i, killed_ratio, r["source_ratio_killed"])
        differences = [a - b for a, b in zip(left, right)]
        threshold = abs(statistics.mean(differences)) - 1e-12
        pp = sum(abs(sum(s * d for s, d in zip(signs, differences)) / nx) >= threshold
                 for signs in product((-1, 1), repeat=nx)) / 2 ** nx
        check("RLMutation", "exact_paired_signflip", i, pp, r["paired_sensitivity_pvalue"])

    scores = collections.defaultdict(lambda: collections.defaultdict(list))
    for ci, config in enumerate(reports["μPRL"]["configurations"]):
        check("μPRL", "configuration_filter", ci,
              config["killable"] is True and config["training_filter"]["trivial"] is False,
              config["eligible_after_filtering"])
        for si, suite in enumerate(config["suite_results"]):
            pairs = suite["pair_results"]
            for bi, pair in enumerate(pairs):
                counts = pair["counts"]
                weak = counts[0][1] > counts[1][1]
                check("μPRL", "weaker_original", [ci, si, bi], weak, pair["weaker_original_excluded"])
                if fisher_exact:
                    pf = float(fisher_exact(counts).pvalue)
                    check("μPRL", "source_pair_Fisher", [ci, si, bi], pf, pair["source_fisher_pvalue"])
                    check("μPRL", "source_pair_kill", [ci, si, bi], not weak and pf < .05, pair["source_fisher_killed"])
                    b = pair["original_success_mutant_failure"]
                    # m_fail - o_fail = b - c, so the second discordance is identified.
                    c = b - (counts[1][1] - counts[0][1])
                    pm = float(binomtest(b, b + c, .5).pvalue) if b + c else 1.0
                    check("μPRL", "paired_McNemar", [ci, si, bi], pm, pair["paired_mcnemar_pvalue"])
            eligible = [p for p in pairs if not p["weaker_original_excluded"]]
            kr = statistics.mean(p["source_fisher_killed"] for p in eligible) if eligible else None
            check("μPRL", "suite_killing_rate", [ci, si], kr, suite["result"]["source_killing_rate"])
            check("μPRL", "suite_population_kill", [ci, si], kr >= .5 if kr is not None else None, suite["result"]["native_alarm"])
            scores[suite["suite"]][config["operator"]["name"]].append(kr)
    for row in reports["μPRL"]["test_suite_mutation_scores"]:
        operator_means = {k: statistics.mean(v) for k, v in scores[row["suite"]].items() if v and all(x is not None for x in v)}
        mean = statistics.mean(operator_means.values()) if operator_means else None
        check("μPRL", "operator_weighted_mutation_score", row["suite"], mean, row["mutation_score"])
    return checks


def build_findings(jobs, records, reports, fp, mu_scores):
    result = {"jobs": len(jobs), "status_counts": dict(collections.Counter(j["status"] for j in jobs)),
        "charged_tester_executions": sum(j["charged_physical_executions"] for j in jobs), "structural_operational_false_alarms": fp}
    for fw in FRAMEWORKS:
        rr = [r for r in records if r["framework"] == fw]
        result[fw] = {"units": {u: dict(collections.Counter(r["outcome_kind"] for r in rr if r["unit"] == u))
                                for u in sorted({r["unit"] for r in rr})}}
    goals = [r for r in records if r["scope"] == "final_goal"]
    result["DLBT"]["final_goal_statuses"] = dict(collections.Counter(r["status"] for r in goals))
    result["DLBT"]["inconclusive_reasons"] = dict(collections.Counter(r["native_record"].get("reason") for r in goals if r["outcome_kind"] == "inconclusive"))
    result["DLBT"]["positive_goals"] = [{k: r[k] for k in ["controller", "condition", "tester_rep", "subtype"]} for r in goals if r["outcome_kind"] == "positive"]
    fits = [r["native_record"] for r in records if r["framework"] == "GMBT"]
    result["GMBT"].update(profiles=sorted({r["profile"] for r in fits}), fits=len(fits),
        initial_fits=sum(r["initial"] for r in fits), noninitial_guidance_active=sum(r["guidance_active"] for r in fits),
        gradient_min=min(r["guidance_gradient_norm_mean"] for r in fits if r["guidance_gradient_norm_mean"] is not None),
        gradient_max=max(r["guidance_gradient_norm_mean"] for r in fits if r["guidance_gradient_norm_mean"] is not None))
    result["F-Oracle"].update(passing_fraction=reports["F-Oracle"]["passing_fraction"],
        zero_support_epochs=sum(t["zero_support_epochs"] for t in reports["F-Oracle"]["trials"]))
    cusum = reports["CUSUM-RL"]
    result["CUSUM-RL"].update(episodes=cusum["episodes"], transitions=cusum["observations"],
        split_fit_reasons=dict(collections.Counter(r[arm]["reason"] for r in cusum["split_diagnostics"] for arm in ["left", "right"])))
    blocks = [b for p in reports["AlphaTest"]["search"]["points"] for b in p.get("blocks", [])]
    result["AlphaTest"].update(adaptation_points=reports["AlphaTest"]["adaptation_points"], continuation_blocks=len(blocks),
        adapted=sum(b["adapted"] for b in blocks), regressions=sum(b["regressed"] is True for b in blocks),
        regression_denominator=sum(b["regressed"] is not None for b in blocks), frontier_pairs=reports["AlphaTest"]["frontier_pairs"])
    rm = reports["RLMutation"]
    result["RLMutation"].update(nontrivial_FOM=rm["nontrivial_FOM"], HOM_count=len(rm["HOM_results"]),
        source_ratio_killed=sum(r["source_ratio_killed"] is True for r in rm["FOM_results"]),
        source_ratio_denominator=sum(r["source_ratio_killed"] is not None for r in rm["FOM_results"]))
    result["μPRL"].update(configurations=len(reports["μPRL"]["configurations"]),
        retained=sum(c["eligible_after_filtering"] for c in reports["μPRL"]["configurations"]),
        excluded_reasons=dict(collections.Counter(c["exclusion_reason"] for c in reports["μPRL"]["configurations"] if not c["eligible_after_filtering"])),
        mutation_scores_by_framework={})
    for fw in sorted({s["suite"].split("/")[0] for s in mu_scores}):
        values = [s["mutation_score"] for s in mu_scores if s["suite"].startswith(fw + "/")]
        result["μPRL"]["mutation_scores_by_framework"][fw] = {"n": len(values), "mean": statistics.mean(values),
            "sd": statistics.stdev(values), "min": min(values), "max": max(values),
            "scope": "50-case subsuites; same prepared mutant populations reused"}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-root", "--evidence", dest="evidence_root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit(args.evidence_root.resolve(), args.output.resolve())


def run(evidence, out):
    """Shared reproduction entry point; accepts paths, no simulator calls."""
    return audit(Path(evidence).resolve(), Path(out).resolve())


if __name__ == "__main__":
    main()
